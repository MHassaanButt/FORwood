"""Branch insertion heights from the point cloud: a geometric whorl localiser.

Points between S_MIN and S_MAX beyond the fitted stem surface are thinned to one per VOXEL cube
(in coordinates centred on the stem axis) and clustered (DBSCAN), so every cluster is a branch or a
piece of one. Each cluster is traced back to the stem surface:
touching  clusters that start within TOUCH of the surface: the points within NEAR of the cluster's
          inner edge are split where their heights leave a gap of more than SPLIT (one cluster can
          hold several branches that meet near the stem), and each part gives one insertion at
          the median height of its points moved to the surface along the cluster's slope
          (clipped to MAX_NEAR_SLOPE);
distal    clusters that start farther out: a line z = a + b s through the points within FIT_REACH
          of the inner edge, extrapolated to the surface (s = 0), if the cluster reaches at least
          MIN_EXTENT outward and the slope is at most MAX_SLOPE.
The table of insertions of a tree is cached. estimate() moves a detected whorl to the densest
insertion height near it; features() describes the insertions around it for a learned correction.
"""
from __future__ import annotations

import numpy as np

from pcw import dataversion, geometry, io, stem

VERSION = "1"
S_MIN, S_MAX = 0.02, 0.6
VOXEL = 0.01
EPS, MIN_SAMPLES = 0.025, 4
MIN_POINTS = 8
TOUCH = 0.04
NEAR = 0.04
SPLIT = 0.02
FIT_REACH = 0.15
MIN_EXTENT = 0.04
MAX_SLOPE = 2.0
MAX_NEAR_SLOPE = 1.0
FIELDS = ("z", "w", "touch", "smin", "smax", "slope", "az")


def _empty():
    return {k: np.empty(0) for k in FIELDS}


def branch_insertions(x, y, z, geo: dict) -> dict:
    """Insertion table: height z, weight w (square root of the voxel count), touch (1 for a
    cluster that reaches the stem), the cluster's inner and outer distance beyond the surface,
    the slope dz/ds of its inner part and its azimuth."""
    from sklearn.cluster import DBSCAN

    from pcw import whorl

    x, y, z = (np.asarray(a, float) for a in (x, y, z))
    if len(z) == 0:
        return _empty()
    h = float(z.max())
    ax, ay, _ = geometry.axis_radius_at(geo, z)
    s = np.hypot(x - ax, y - ay) - whorl.stem_radius(geo, z, h)
    m = (s > S_MIN) & (s < S_MAX)
    px, py, pz, ps = x[m] - ax[m], y[m] - ay[m], z[m], s[m]
    if len(pz) < MIN_POINTS:
        return _empty()
    key = np.floor(np.c_[px, py, pz] / VOXEL).astype(np.int64)
    _, keep = np.unique(key, axis=0, return_index=True)
    keep = np.sort(keep)
    px, py, pz, ps = px[keep], py[keep], pz[keep], ps[keep]
    lab = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit_predict(np.c_[px, py, pz])
    rows = []
    order = np.argsort(lab, kind="stable")
    bounds = np.flatnonzero(np.diff(lab[order])) + 1
    for part in np.split(order, bounds):
        if lab[part[0]] < 0 or len(part) < MIN_POINTS:
            continue
        cs, cz = ps[part], pz[part]
        smin, smax = float(cs.min()), float(cs.max())
        az = float(np.arctan2(np.median(py[part]), np.median(px[part])))
        inner = cs < smin + FIT_REACH
        slope = 0.0
        if inner.sum() >= 3 and np.ptp(cs[inner]) > 1e-3:
            slope = float(np.polyfit(cs[inner], cz[inner], 1)[0])
        if smin < TOUCH:
            near = cs < smin + NEAR
            o = np.argsort(cz[near])
            nz, ns = cz[near][o], cs[near][o]
            c = float(np.clip(slope, -MAX_NEAR_SLOPE, MAX_NEAR_SLOPE))
            for seg in np.split(np.arange(len(nz)), np.flatnonzero(np.diff(nz) > SPLIT) + 1):
                if len(seg) >= 3:
                    rows.append((float(np.median(nz[seg] - c * ns[seg])), np.sqrt(len(seg)), 1.0,
                                 smin, smax, slope, az))
        elif smax - smin >= MIN_EXTENT and abs(slope) <= MAX_SLOPE and inner.sum() >= 3:
            a = float(np.polyfit(cs[inner], cz[inner], 1)[1])
            rows.append((a, np.sqrt(len(part)), 0.0, smin, smax, slope, az))
    if not rows:
        return _empty()
    arr = np.array(rows, float)
    arr = arr[np.argsort(arr[:, 0], kind="stable")]
    return {k: arr[:, i] for i, k in enumerate(FIELDS)}


def _file(tid: str, cache_dir):
    return dataversion.resolve(cache_dir, "insert") / f"{tid}_i{VERSION}_g{geometry.VERSION}.npz"


def insertion_data(tid: str, path=None, cache_dir=None, stem_cache=None) -> dict:
    """Insertion table of one tree, cached by tree id and code versions."""
    f = _file(tid, cache_dir)
    if not f.exists():
        if path is None:
            raise FileNotFoundError(f"no cached insertion data for tree {tid}")
        x, y, z = io.load_cloud(path)
        tab = branch_insertions(x, y, z, stem.tree_data(tid, path, stem_cache)["geo"])
        io.savez_atomic(f, **tab)
    with np.load(f, allow_pickle=False) as d:
        return {k: d[k] for k in FIELDS}


def _select(tab: dict, touch_only: bool):
    m = tab["touch"] > 0 if touch_only else np.ones(len(tab["z"]), bool)
    return tab["z"][m], tab["w"][m]


def estimate(tab: dict, peaks, half: float = 0.15, bw: float = 0.01, prior: float = 0.03,
             min_w: float = 3.0, touch_only: bool = True):
    """Each peak moved to the maximum of a weighted kernel density of the insertion heights
    within half of it, the weights damped by a Gaussian of width prior around the peak. Peaks
    with less than min_w insertion weight within 2 bw of that maximum keep their height.
    Returns the heights and a flag per peak (True where moved)."""
    zi, wi = _select(tab, touch_only)
    peaks = np.asarray(peaks, float)
    out, moved = peaks.copy(), np.zeros(len(peaks), bool)
    grid = np.arange(-half, half + 1e-9, 0.002)
    for k, p in enumerate(peaks):
        lo, hi = np.searchsorted(zi, [p - half - 3 * bw, p + half + 3 * bw])
        if hi - lo == 0:
            continue
        z, w = zi[lo:hi], wi[lo:hi] * np.exp(-0.5 * ((zi[lo:hi] - p) / prior) ** 2)
        dens = (w[None, :] * np.exp(-0.5 * ((p + grid[:, None] - z[None, :]) / bw) ** 2)).sum(1)
        best = p + grid[int(np.argmax(dens))]
        if wi[lo:hi][np.abs(z - best) <= 2 * bw].sum() >= min_w:
            out[k], moved[k] = best, True
    return out, moved


def tree_offset(tab: dict, peaks) -> float:
    """Median over a tree's peaks that estimate() moves of (estimate - peak): how far the
    detector sits from the branch insertions in this tree (0 when no peak moves)."""
    peaks = np.asarray(peaks, float)
    est, moved = estimate(tab, peaks)
    return float(np.median((est - peaks)[moved])) if moved.any() else 0.0


FEAT_HALF = 10  # 1 cm bins either side of the peak in the insertion profile
FEAT_BW = 0.01


def features(tab: dict, peaks) -> np.ndarray:
    """Per peak: the insertion profile (weighted kernel density at 1 cm steps from -FEAT_HALF to
    +FEAT_HALF cm, touching clusters, divided by its maximum plus one), the same for all clusters,
    the total touching weight within 5 and 15 cm, the offset of the estimate() height from the
    peak and whether it moved, and the median slope and inner distance of the touching clusters
    within 5 cm."""
    peaks = np.asarray(peaks, float)
    off = np.arange(-FEAT_HALF, FEAT_HALF + 1) * 0.01
    cols = []
    for touch_only in (True, False):
        zi, wi = _select(tab, touch_only)
        prof = np.zeros((len(peaks), len(off)))
        for k, p in enumerate(peaks):
            lo, hi = np.searchsorted(zi, [p - 0.15, p + 0.15])
            if hi > lo:
                prof[k] = (wi[lo:hi][None, :] * np.exp(-0.5 * ((p + off[:, None] - zi[lo:hi][None, :])
                                                               / FEAT_BW) ** 2)).sum(1)
        cols.append(prof / (prof.max(axis=1, keepdims=True) + 1.0))
    zt, wt = _select(tab, True)
    m = tab["touch"] > 0
    sl, sm = tab["slope"][m], tab["smin"][m]
    extra = np.zeros((len(peaks), 6))
    est, moved = estimate(tab, peaks)
    for k, p in enumerate(peaks):
        near5 = np.abs(zt - p) <= 0.05
        extra[k] = (wt[near5].sum(), wt[np.abs(zt - p) <= 0.15].sum(), est[k] - p, moved[k],
                    np.median(sl[near5]) if near5.any() else 0.0,
                    np.median(sm[near5]) if near5.any() else 0.0)
    return np.hstack(cols + [extra])
