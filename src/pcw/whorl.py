"""Whorl detection: per centimetre features along the stem axis, a LightGBM score on soft
targets, peak picking with non maximum suppression and sub centimetre refinement.

Thresholds and spacing are tuned inside the training trees by an inner grouped split."""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from pcw import baselines, dataversion, decode, geometry, insertion, io, scoring, stem

VERSION = "1"
DZ = 0.01
S_EDGES = np.array([-0.05, -0.02, 0.0, 0.02, 0.04, 0.06, 0.09, 0.12, 0.16, 0.2, 0.25, 0.3, 0.4,
                    0.5, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 3.0])
BANDS = {"surf": (-0.02, 0.02), "b1": (0.02, 0.06), "b2": (0.06, 0.12), "b3": (0.12, 0.25),
         "b4": (0.25, 0.5), "b5": (0.5, 1.0), "b6": (1.0, 3.0)}
SECTOR_BAND = (0.02, 0.5)
N_SECT = 12
WINDOWS = (0.05, 0.10, 0.25)
HEIGHT_FEATURES = ("z", "u", "H", "top_dist")
START_MARGIN = 0.3  # metres below the predicted lowest whorl that stay allowed


# ---------------------------------------------------------------- per tree histograms
def stem_radius(geo: dict, z, h: float):
    """Fitted stem radius at z, or a rough taper when the stem was not seen."""
    if np.isnan(geo["r"]).all():
        return 0.006 * h * np.clip(1.0 - np.asarray(z) / h, 0, 1) + 0.01
    return geometry.axis_radius_at(geo, z)[2]


def _zrows(z, h: float, zscale: float):
    """Row count and row of every point when heights are multiplied by zscale (a stretched tree)."""
    nz = int(np.ceil(h * zscale / DZ)) + 1
    return nz, np.clip((z * zscale / DZ).astype(int), 0, nz - 1)


def histograms(x, y, z, geo: dict, zscale: float = 1.0) -> dict:
    """Counts per centimetre of height: by distance beyond the stem surface and by sector. With
    zscale the heights are stretched after the stem geometry is applied."""
    h = float(z.max())
    ax, ay, _ = geometry.axis_radius_at(geo, z)
    r = stem_radius(geo, z, h)
    s = np.hypot(x - ax, y - ay) - r
    nz, zi = _zrows(z, h, zscale)
    sb = np.searchsorted(S_EDGES, s, side="right") - 1
    ok = (sb >= 0) & (sb < len(S_EDGES) - 1)
    hist_s = np.zeros((nz, len(S_EDGES) - 1), np.int32)
    np.add.at(hist_s, (zi[ok], sb[ok]), 1)
    m = (s >= SECTOR_BAND[0]) & (s < SECTOR_BAND[1])
    ang = np.arctan2(y[m] - ay[m], x[m] - ax[m])
    sec = np.clip(((ang + np.pi) / (2 * np.pi) * N_SECT).astype(int), 0, N_SECT - 1)
    hist_sec = np.zeros((nz, N_SECT), np.int32)
    np.add.at(hist_sec, (zi[m], sec), 1)
    zc = (np.arange(nz) + 0.5) * DZ / zscale
    return {"hist_s": hist_s, "hist_sec": hist_sec, "r_grid": stem_radius(geo, zc, h),
            "H": np.array(h * zscale)}


RA_EDGES = np.array([0.0, 0.03, 0.06, 0.10, 0.15, 0.25, 0.40, 0.70, 1.20])  # beyond the surface


def ra_histogram(x, y, z, geo: dict, zscale: float = 1.0):
    """Counts per centimetre by distance beyond the stem surface (8 bands) and 12 sectors."""
    h = float(z.max())
    ax, ay, _ = geometry.axis_radius_at(geo, z)
    s = np.hypot(x - ax, y - ay) - stem_radius(geo, z, h)
    nz, zi = _zrows(z, h, zscale)
    rb = np.searchsorted(RA_EDGES, s, side="right") - 1
    ok = (rb >= 0) & (rb < len(RA_EDGES) - 1)
    zi = zi[ok]
    ang = np.arctan2(y[ok] - ay[ok], x[ok] - ax[ok])
    sec = np.clip(((ang + np.pi) / (2 * np.pi) * N_SECT).astype(int), 0, N_SECT - 1)
    out = np.zeros((nz, len(RA_EDGES) - 1, N_SECT), np.int32)
    np.add.at(out, (zi, rb[ok], sec), 1)
    return out


def seq_data(tid: str, path=None, cache_dir=None, stem_cache=None) -> np.ndarray:
    """Radial by azimuth histogram of one tree, cached by tree id and code versions."""
    f = dataversion.resolve(cache_dir, "seq") / f"{tid}_q{VERSION}_g{geometry.VERSION}.npz"
    if not f.exists():
        if path is None:
            raise FileNotFoundError(f"no cached sequence data for tree {tid}")
        x, y, z = io.load_cloud(path)
        geo = stem.tree_data(tid, path, stem_cache)["geo"]
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, ra=ra_histogram(x, y, z, geo))
    with np.load(f, allow_pickle=False) as d:
        return d["ra"]


IMG_VERSION = "1"
N_AZ = 24
IMG_EDGES = np.array([-0.02, 0.02, 0.06, 0.15, 0.40, 1.20])  # radial bands beyond the surface
AXIS_SHIFTS = ((0.01, 0.0), (-0.01, 0.0), (0.0, 0.01), (0.0, -0.01))  # test time axis moves (m)


RELIEF_BAND = 0.03  # points this close to the fitted stem surface make the relief channel (m)


def img_histogram(x, y, z, geo: dict, zscale: float = 1.0) -> dict:
    """Unrolled height by azimuth image, one row per centimetre and N_AZ azimuth bins:
    img_cnt   counts per radial band of IMG_EDGES (the first band is the stem surface)
    img_smax  the largest distance beyond the surface (from IMG_EDGES[1] to IMG_EDGES[-1])
    img_ssum  the sum of those distances (mean = img_ssum / the counts of bands 1 and up)
    rel_cnt, rel_sum  count and summed radial residual of the points within RELIEF_BAND of the
              fitted surface (the stem surface relief)."""
    h = float(z.max())
    ax, ay, _ = geometry.axis_radius_at(geo, z)
    s = np.hypot(x - ax, y - ay) - stem_radius(geo, z, h)
    nz, zi = _zrows(z, h, zscale)
    rb = np.searchsorted(IMG_EDGES, s, side="right") - 1
    ok = (rb >= 0) & (rb < len(IMG_EDGES) - 1)
    ang = np.arctan2(y - ay, x - ax)
    az = np.clip(((ang + np.pi) / (2 * np.pi) * N_AZ).astype(int), 0, N_AZ - 1)
    cnt = np.zeros((nz, N_AZ, len(IMG_EDGES) - 1), np.int32)
    np.add.at(cnt, (zi[ok], az[ok], rb[ok]), 1)
    far = ok & (rb >= 1)
    smax = np.zeros((nz, N_AZ), np.float32)
    np.maximum.at(smax, (zi[far], az[far]), s[far].astype(np.float32))
    ssum = np.zeros((nz, N_AZ), np.float32)
    np.add.at(ssum, (zi[far], az[far]), s[far].astype(np.float32))
    near = np.abs(s) <= RELIEF_BAND
    rcnt = np.zeros((nz, N_AZ), np.int32)
    np.add.at(rcnt, (zi[near], az[near]), 1)
    rsum = np.zeros((nz, N_AZ), np.float32)
    np.add.at(rsum, (zi[near], az[near]), s[near].astype(np.float32))
    return {"img_cnt": cnt, "img_smax": smax, "img_ssum": ssum, "rel_cnt": rcnt, "rel_sum": rsum}


def _img_file(tid, cache_dir):
    return dataversion.resolve(cache_dir, "img") / f"{tid}_m{IMG_VERSION}_g{geometry.VERSION}.npz"


def _view_file(tid, j, cache_dir):
    return dataversion.resolve(cache_dir, "view") / \
        f"{tid}_v{j}_q{VERSION}_m{IMG_VERSION}_g{geometry.VERSION}.npz"


def _save(f, arrays):
    io.savez_atomic(f, compressed=True, **arrays)


def cache_views(tid: str, path, cache_dir=None, stem_cache=None) -> int:
    """Write the missing image file and axis shifted view files of one tree (one cloud read).
    View j (1 to len(AXIS_SHIFTS)) holds the whorl histograms, the radial by azimuth histogram
    and the image with the points moved by AXIS_SHIFTS[j - 1], as if the axis were moved the
    other way. Returns the number of files written."""
    todo = [j for j in range(len(AXIS_SHIFTS) + 1)
            if not (_img_file(tid, cache_dir) if j == 0 else _view_file(tid, j, cache_dir)).exists()]
    if not todo:
        return 0
    x, y, z = io.load_cloud(path)
    geo = stem.tree_data(tid, path, stem_cache)["geo"]
    for j in todo:
        if j == 0:
            _save(_img_file(tid, cache_dir), _no_relief(img_histogram(x, y, z, geo)))
            continue
        dx, dy = AXIS_SHIFTS[j - 1]
        xs, ys = x + dx, y + dy
        _save(_view_file(tid, j, cache_dir), {**histograms(xs, ys, z, geo),
                                              "ra": ra_histogram(xs, ys, z, geo),
                                              **_no_relief(img_histogram(xs, ys, z, geo))})
    return len(todo)


def _no_relief(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("rel_")}


# ---------------------------------------------------------------- stretched frames and relief
FRAME_VERSION = "1"
PERIOD_REF = 0.34  # m, the median estimated period of the FI training trees (clouds only)
SCALE_RANGE = (0.6, 2.5)
_PERIODS = {}  # estimated period by tree, in memory


def period(wd: dict, half: int = 3, prominence: float = 0.6, min_gap: int = 6) -> float:
    """Whorl period of a tree from its cloud alone (m): the median spacing of the prominent peaks
    of the branch signal (log counts minus their mean over 1 m, smoothed over 2 * half + 1 cm,
    in units of its spread). nan when fewer than four peaks are found."""
    from scipy.signal import find_peaks
    x = np.log1p(branch_signal(wd))
    x = x - window_sum(x, 50) / 101.0
    x = window_sum(x, half) / (2 * half + 1)
    p, _ = find_peaks(x / (x.std() + 1e-9), prominence=prominence, distance=min_gap)
    return float(np.median(np.diff(p)) * DZ) if len(p) > 3 else float("nan")


def tree_scale(tid: str, source: str, spec, cache_dir=None) -> float:
    """Height scale of one tree from a spec {source: factor or "period"} (1 when not listed).
    period: PERIOD_REF over the tree's estimated period, inside SCALE_RANGE, to two decimals."""
    v = (spec or {}).get(source, 1.0)
    if v != "period":
        return float(v)
    if tid not in _PERIODS:
        _PERIODS[tid] = period(whorl_data(tid, cache_dir=cache_dir))
    p = _PERIODS[tid]
    return 1.0 if np.isnan(p) else float(np.round(np.clip(PERIOD_REF / p, *SCALE_RANGE), 2))


def _frame_file(tid, j, scale, cache_dir):
    return dataversion.resolve(cache_dir, "frame") / \
        f"{tid}_v{j}_s{scale:.2f}_f{FRAME_VERSION}_q{VERSION}_m{IMG_VERSION}_g{geometry.VERSION}.npz"


def cache_frames(tid: str, path, scales, cache_dir=None, stem_cache=None) -> int:
    """Write the missing frame files of one tree: for every height scale and every view (0 the
    fitted axis, then AXIS_SHIFTS) the whorl histograms, the radial by azimuth histogram and the
    image with its relief arrays, all on the stretched heights. Returns the files written."""
    todo = [(s, j) for s in scales for j in range(len(AXIS_SHIFTS) + 1)
            if not _frame_file(tid, j, s, cache_dir).exists()]
    if not todo:
        return 0
    x, y, z = io.load_cloud(path)
    geo = stem.tree_data(tid, path, stem_cache)["geo"]
    for s, j in todo:
        dx, dy = (0.0, 0.0) if j == 0 else AXIS_SHIFTS[j - 1]
        xs, ys = x + dx, y + dy
        _save(_frame_file(tid, j, s, cache_dir), {**histograms(xs, ys, z, geo, s),
                                                  "ra": ra_histogram(xs, ys, z, geo, s),
                                                  **img_histogram(xs, ys, z, geo, s)})
    return len(todo)


def frame_data(tid: str, j: int, scale: float, cache_dir=None) -> dict:
    """Inputs of view j of one tree on heights multiplied by scale (see cache_frames)."""
    f = _frame_file(tid, j, scale, cache_dir)
    if not f.exists():
        raise FileNotFoundError(f"no cached frame for tree {tid}, view {j}, scale {scale:.2f}")
    with np.load(f, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def to_base_grid(v, n: int, scale: float) -> np.ndarray:
    """A per centimetre curve of a stretched tree read at the n centimetre rows of the tree."""
    v = np.asarray(v, float)
    return np.interp((np.arange(n) + 0.5) * scale, np.arange(len(v)) + 0.5, v)


def view_data(tid: str, j: int = 0, cache_dir=None, img: bool = False) -> dict:
    """Inputs of view j of one tree: the whorl histograms, ra (radial by azimuth histogram) and,
    with img, the image arrays. View 0 is the fitted axis, views 1 and up are axis shifted."""
    if j == 0:
        d = {**whorl_data(tid, cache_dir=cache_dir), "ra": seq_data(tid, cache_dir=cache_dir)}
        if img:
            f = _img_file(tid, cache_dir)
            if not f.exists():
                raise FileNotFoundError(f"no cached image for tree {tid}")
            with np.load(f, allow_pickle=False) as a:
                d.update({k: a[k] for k in a.files})
        return d
    f = _view_file(tid, j, cache_dir)
    if not f.exists():
        raise FileNotFoundError(f"no cached view {j} for tree {tid}")
    with np.load(f, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def whorl_data(tid: str, path=None, cache_dir=None, stem_cache=None) -> dict:
    """Histograms of one tree, cached by tree id and code versions."""
    f = dataversion.resolve(cache_dir, "whorl") / f"{tid}_w{VERSION}_g{geometry.VERSION}.npz"
    if not f.exists():
        if path is None:
            raise FileNotFoundError(f"no cached whorl data for tree {tid}")
        x, y, z = io.load_cloud(path)
        geo = stem.tree_data(tid, path, stem_cache)["geo"]
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **histograms(x, y, z, geo))
    with np.load(f, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


# ---------------------------------------------------------------- features
def window_sum(a, k: int):
    """Sum over rows i-k..i+k (clipped at the ends) for each row of a 1D or 2D array."""
    a = np.asarray(a, float)
    two = a.ndim == 2
    a2 = a if two else a[:, None]
    cs = np.vstack([np.zeros((1, a2.shape[1])), np.cumsum(a2, axis=0)])
    i = np.arange(len(a2))
    out = cs[np.clip(i + k + 1, 0, len(a2))] - cs[np.clip(i - k, 0, len(a2))]
    return out if two else out[:, 0]


def band_counts(hist_s) -> dict:
    out = {}
    for name, (lo, hi) in BANDS.items():
        j0, j1 = np.searchsorted(S_EDGES, lo), np.searchsorted(S_EDGES, hi)
        out[name] = hist_s[:, j0:j1].sum(axis=1).astype(float)
    return out


def branch_signal(wd: dict):
    """Points just outside the stem surface per centimetre, smoothed over 3 cm."""
    b = band_counts(wd["hist_s"])
    return window_sum(b["b1"] + b["b2"], 1)


def features(wd: dict, source: str, use_height: bool = True) -> pd.DataFrame:
    """One row per centimetre of height."""
    hs, sec = wd["hist_s"], wd["hist_sec"].astype(float)
    h = float(wd["H"])
    nz = len(hs)
    zc = (np.arange(nz) + 0.5) * DZ
    bc = band_counts(hs)
    dens = window_sum(bc["surf"], 50) / 101.0 + 1.0  # stem surface points per cm over 1 m
    j0 = int(np.searchsorted(S_EDGES, 0.02))
    f = {"r": wd["r_grid"], "log_dens": np.log(dens), "src": stem.SRC_CODE[source]}
    for w in WINDOWS:
        k = round(w / 2 / DZ)
        n = 2 * k + 1
        tag = f"{int(w * 100)}"
        for b, c in bc.items():
            cw = window_sum(c, k)
            f[f"log_{b}_{tag}"] = np.log1p(cw)
            f[f"rel_{b}_{tag}"] = cw / (n * dens)
        base = window_sum(bc["b1"] + bc["b2"], k)
        for name, c in (("base", base), ("b3", window_sum(bc["b3"], k))):
            up = np.r_[c[n:], np.full(n, np.nan)][:nz]
            dn = np.r_[np.full(n, np.nan), c[:-n]][:nz]
            f[f"contrast_{name}_{tag}"] = c / (np.nanmean(np.c_[up, dn], axis=1) + 1.0)
        sw = window_sum(sec, k)
        mean = sw.mean(axis=1, keepdims=True)
        f[f"occ_{tag}"] = (sw >= 1).mean(axis=1)
        f[f"even_{tag}"] = (sw >= 0.5 * np.maximum(mean, 1e-9)).mean(axis=1)
        cum = np.cumsum(window_sum(hs[:, j0:], k), axis=1)
        tot = cum[:, -1]
        idx = np.argmax(cum >= 0.9 * tot[:, None], axis=1)
        f[f"ext90_{tag}"] = np.where(tot > 0, S_EDGES[j0 + idx + 1], 0.0)
    f["peaky_base"] = f["rel_b1_5"] + f["rel_b2_5"] - f["rel_b1_25"] - f["rel_b2_25"]
    if use_height:
        f.update({"z": zc, "u": zc / h, "H": h, "top_dist": h - zc})
    return pd.DataFrame(f)


SPAN_SCALES = (0.5, 1.5, 3.0)  # half widths in metres


def span_features(wd: dict, crown_base: float, upper: bool = False) -> pd.DataFrame:
    """Cloud features of each centimetre for the labelled span model: branch density at large
    scales, crown extent, sector occupancy, the share of branch and stem points below the height
    and the distance to the crown base. No absolute or relative height."""
    hs, sec = wd["hist_s"].astype(float), wd["hist_sec"].astype(float)
    nz = len(hs)
    zc = (np.arange(nz) + 0.5) * DZ
    bc = band_counts(hs)
    branch = bc["b1"] + bc["b2"] + bc["b3"] + bc["b4"]
    outer = bc["b5"] + bc["b6"]
    surf = bc["surf"]
    f = {}
    for name, c in (("branch", branch), ("outer", outer), ("surf", surf)):
        tot = max(c.sum(), 1.0)
        f[f"below_{name}"] = np.cumsum(c) / tot
        mean = tot / nz
        for hw in SPAN_SCALES:
            k = round(hw / DZ)
            f[f"{name}_{hw:g}"] = window_sum(c, k) / ((2 * k + 1) * mean)
    j0 = int(np.searchsorted(S_EDGES, 0.02))
    for hw in SPAN_SCALES[1:]:
        k = round(hw / DZ)
        cum = np.cumsum(window_sum(hs[:, j0:], k), axis=1)
        tot = cum[:, -1]
        idx = np.argmax(cum >= 0.9 * tot[:, None], axis=1)
        f[f"ext90_{hw:g}"] = np.where(tot > 0, S_EDGES[j0 + idx + 1], 0.0)
        sw = window_sum(sec, k)
        f[f"occ_{hw:g}"] = (sw >= np.maximum(1.0, 0.25 * sw.mean(axis=1, keepdims=True))).mean(1)
    f["to_crown_base"] = zc - crown_base
    f["branch_to_surf_1.5"] = f["branch_1.5"] / (f["surf_1.5"] + 0.05)
    if upper:  # features for the upper edge of the labelled span
        total = hs.sum(axis=1)
        f["top_dist"] = float(wd["H"]) - zc
        f["above_all"] = 1.0 - np.cumsum(total) / max(total.sum(), 1.0)
        k = round(1.0 / DZ)
        win = window_sum(branch, k // 2) / (k * max(branch.mean(), 1e-9))
        f["grad_branch_1"] = np.r_[win[k:], np.full(k, np.nan)] - np.r_[np.full(k, np.nan), win[:-k]]
        f["outer_to_branch_1.5"] = f["outer_1.5"] / (f["branch_1.5"] + 0.05)
        kk = round(1.5 / DZ)
        f["total_1.5"] = window_sum(total, kk) / ((2 * kk + 1) * max(total.mean(), 1e-9))
    return pd.DataFrame(f)


def span_ranges(xs: dict, src: dict) -> dict:
    """Per source the lowest and highest value of every span feature over its trees' rows (nan
    ignored): {source: (low, high)}, Series indexed by feature. xs: tree -> span_features."""
    out = {}
    for source in sorted({src[t] for t in xs}):
        x = pd.concat([xs[t] for t in xs if src[t] == source])
        out[source] = (x.min(), x.max())
    return out


def clip_span(x: pd.DataFrame, span_model, source) -> pd.DataFrame:
    """Span features of a tree clipped to the training range of its source, when the span model
    carries ranges (span_guard) and has one for that source; else as given."""
    ranges = getattr(span_model, "span_range_", None)
    if not ranges or source not in ranges:
        return x
    lo, hi = ranges[source]
    return x.clip(lower=lo, upper=hi, axis=1)


def span_target(zc, labels, margin: float = 0.02, soft: float = 0.0):
    """1 inside the labelled span of a tree, 0 outside. With soft > 0 the edges are sigmoid
    ramps of that width in metres, for the uncertainty of where a span ends."""
    labels = np.asarray(labels, float)
    zc = np.asarray(zc, float)
    if len(labels) == 0:
        return np.zeros(len(zc))
    lo, hi = labels.min() - margin, labels.max() + margin
    if soft > 0:
        return 1.0 / (1.0 + np.exp(-(zc - lo) / soft)) / (1.0 + np.exp(-(hi - zc) / soft))
    return ((zc >= lo) & (zc <= hi)).astype(float)


def soft_target(zc, labels, sigma: float = 0.02):
    """Gaussian bump of height 1 around each labelled whorl."""
    labels = np.asarray(labels, float)
    if len(labels) == 0:
        return np.zeros(len(zc))
    d = np.abs(np.asarray(zc)[:, None] - labels[None, :]).min(axis=1)
    return np.exp(-0.5 * (d / sigma) ** 2)


# ---------------------------------------------------------------- peaks
def local_maxima(score):
    s = np.asarray(score, float)
    left = np.r_[-np.inf, s[:-1]]
    right = np.r_[s[1:], -np.inf]
    return np.flatnonzero((s >= left) & (s > right))


def pick_peaks(score, thr: float, gap: float, cand=None):
    """Indices of peaks above thr, greedy by score, at least gap apart."""
    score = np.asarray(score, float)
    cand = local_maxima(score) if cand is None else cand
    cand = cand[score[cand] >= thr]
    order = cand[np.argsort(-score[cand], kind="stable")]
    k = int(np.ceil(gap / DZ - 1e-9))  # a taken peak blocks indices closer than k
    blocked = np.zeros(len(score) + 2 * k + 1, bool)
    taken = []
    for i in order:
        if not blocked[i + k]:
            taken.append(i)
            blocked[i + 1: i + 2 * k] = True
    return np.sort(np.array(taken, int))


def refine(idx, curve):
    """Sub bin position of each index from a parabola through the curve at i-1, i, i+1."""
    c = np.asarray(curve, float)
    out = []
    for i in idx:
        if 0 < i < len(c) - 1:
            den = c[i - 1] - 2 * c[i] + c[i + 1]
            d = 0.5 * (c[i - 1] - c[i + 1]) / den if den < 0 else 0.0
            out.append(i + 0.5 + float(np.clip(d, -0.5, 0.5)))
        else:
            out.append(i + 0.5)
    return np.array(out) * DZ


def refine_on_signal(idx, signal, reach: int = 3):
    """Move each peak to the local maximum of the branch signal within reach bins, then
    refine that by a parabola."""
    sig = np.asarray(signal, float)
    moved = []
    for i in idx:
        lo, hi = max(0, i - reach), min(len(sig), i + reach + 1)
        moved.append(lo + int(np.argmax(sig[lo:hi])))
    return refine(np.array(moved, int), sig)


LOC_HALF = 10  # bins either side of a peak seen by the localisation model
LOC_REACH = 0.10  # peaks farther than this from every label do not train it
LOC_PARAMS = {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15,
              "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1,
              "colsample_bytree": 0.8, "reg_lambda": 5.0, "random_state": 0, "n_jobs": 4,
              "deterministic": True, "force_row_wise": True, "verbose": -1}


def loc_features(score, signal, idx, src_code: int) -> np.ndarray:
    """Per peak: the score from -LOC_HALF to +LOC_HALF bins around it divided by the peak score,
    the branch signal in the same window divided by its window maximum (plus one), the parabola
    offset in bins, the peak score and the source code."""
    s, g = np.asarray(score, float), np.asarray(signal, float)
    idx = np.asarray(idx, int)
    k = LOC_HALF
    win = idx[:, None] + np.arange(2 * k + 1)[None, :]
    sw = np.pad(s, k, mode="edge")[win] / np.maximum(s[idx], 1e-6)[:, None]
    gw = np.pad(g, k, mode="edge")[win]
    gw = gw / (gw.max(axis=1, keepdims=True) + 1.0)
    par = refine(idx, s) / DZ - (idx + 0.5)
    return np.c_[sw, gw, par, s[idx], np.full(len(idx), src_code)]


# ---------------------------------------------------------------- model
LGB_PARAMS = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31,
              "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1,
              "colsample_bytree": 0.8, "reg_lambda": 5.0, "random_state": 0, "n_jobs": 4,
              "deterministic": True, "force_row_wise": True, "verbose": -1,
              "objective": "cross_entropy"}
THR_GRID = np.round(np.arange(0.05, 0.81, 0.05), 3)
W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)  # weight of the sequence model in the score ensemble
NET_NAMES = ("cnn", "cnn1", "cnn2", "cnn3")  # component names of the net groups, in config order
ENS_NAME = "jk"  # component of the independent ensemble member (pcw.ensemble)
POW_GRID = (0.5, 1.0, 2.0)  # exponent on the span probability
C_GRID = tuple(np.round(np.arange(0.6, 1.61, 0.1), 2))  # count factor for per tree calibration
GAP_GRID = (0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30)
PICK_FLOOR = 0.02  # lowest score a picked peak can have (below every threshold of THR_GRID)


class WhorlModel:
    """Whorl detector plus the trivial stem profile (or a stem model passed in).

    use_height: include z, z/H, H and distance to the top as features.
    train_range: labelled (only rows near the labelled span of each training tree) or full.
    tune_scope: in_range (score only predictions inside the labelled span when tuning) or full.
    no_model: pooled (one model with a source feature) or own (separate model for NO).
    refine: none, score (parabola on the score) or signal (branch signal, then parabola).
    tune_tols: tolerances whose mean per tree F1 the threshold and spacing maximise.
    span: multiply the whorl score by the probability that the height is inside the labelled
          span, from a second model on cloud features (span_features).
    cnn: settings for 1D U-Nets (seqmodel.NetSet: seeds, train_sources, finetune, tta,
         pred_cache, and SeqNet settings) whose heatmap is averaged with the LightGBM score; the
         weight is tuned with the threshold. refine cnn_offset uses its offset head. A list of
         such settings gives several net groups (components cnn, cnn1, ...), each with its own
         weight; an item may carry sources: the sources allowed a non zero weight for it.
    cnn_sources: sources allowed a non zero U-Net weight (all when None), for every group.
    w_step: step of the weight grid: one group W_GRID when None; several groups every weight
            vector on the simplex (lgb weight 1 minus their sum) with this step, 0.25 when None.
    span_power: tune an exponent on the span probability (POW_GRID) instead of using 1.
    span_upper: add the upper edge features to the span model.
    span_soft: width in metres of sigmoid edges on the span target (0 for a hard span).
    span_mode: full (the span model can cut at both ends) or lower (running maximum from the
               base up, so it can only cut below the span; predictions reach the tree top).
    span_sources: sources whose score the span probability multiplies (all when None).
    tune_scope official: tune on the official rule, ignoring predictions more than tol above the
               top label and counting those below the lowest label.
    decode: per source decoder instead of peak picking, for example {NO: comb}, {NO: smart_comb},
            {NO: comb_cm} (whole centimetre teeth) or {NO: dp}
            (see pcw.decode). Fitted on that source's training trees only.
    start_cut: sources whose predictions below the learned start height (a line in tree height,
               minus START_MARGIN) are dropped.
    calib: None (one threshold per source) or count (keep the top c * n peaks per tree, with n
           predicted from the cloud by a linear model per source and c tuned per source).
    loc: {"sources": [...], "train_sources": [...]}: a LightGBM model moves each peak of the
         listed sources by a learned offset (at most LOC_REACH), from the score and branch
         signal around it (loc_features). Trained on the inner out of fold peaks of the
         training trees of train_sources (default: sources) toward their nearest label.
         tree_shift: true (the loc sources) or a list of sources whose peaks first move by
         a + b m, m = the tree median of (branch insertion estimate - peak)
         (pcw.insertion.tree_offset), a and b per source (trained on it in any case) by
         least squares on the inner peaks (target: the tree mean of nearest label minus peak);
         the localisation model then trains on the shifted peaks and moves those of its sources.
    inner_se: site (SE trees grouped by site in the inner split, the default) or tree.
    tune_final: tune a second time on the positions predict gives (sub bin refinement, tree
         shift, localisation, inside 0 to the tree height) instead of the bin centres of the
         peaks. The shift and localisation that move a training tree's peaks in that pass are
         fitted on the inner peaks of the trees outside its inner fold, picked with the first
         pass settings; the final shift and localisation are then fitted with the new settings.
    fixed_w: {source: w}: the net weight of these sources is w instead of tuned (one net group);
         threshold, spacing and span exponent are tuned with it as usual.
    tune_weights (attribute, set after construction): {tree: weight} of the training trees in the
         tuning objective (the weighted mean per tree F1; a tree without an entry weighs 1), and
         power_sources: sources that tune the span exponent although span_power is off, and
         fixed_thr: {source: threshold} used instead of tuning it (spacing and weight still tuned).
         keep_inner (attribute): keep the models of every inner split in inner_models, a list of
         (validation trees, models), so other trees can be scored by them (Task 39: the heat of
         models of the inner training size on held out trees).
    gap_rule: list of sources whose picked peaks pass the gap aware clean up (pcw.gaprule). Its
         setting and the threshold are tuned per source on the inner components (bin centres,
         the spacing kept at the tuned one; the off setting first, so it wins ties).
    span_guard: clip every span feature of a tree to the range of that feature over the training
         trees of the same source (the trees that trained the span model), as the stem guard does;
         a tree of a source without training trees is not clipped.
    """

    def __init__(self, use_height=False, train_range="labelled", tune_scope="in_range",
                 no_model="pooled", refine="signal", neg_share=0.25, inner_folds=3,
                 sigma=0.02, tol=0.05, cache_dir=None, params=None, stem_model=None,
                 tune_tols=None, span=False, span_params=None, stem_cache=None,
                 cnn=None, cnn_sources=None, span_power=False, span_upper=False, span_soft=0.0,
                 calib=None, span_mode="full", decode=None, start_cut=None, loc=None,
                 inner_se="site", w_step=None, tune_final=False, span_sources=None,
                 fixed_w=None, gap_rule=None, span_guard=False):
        self.use_height, self.train_range, self.tune_scope = use_height, train_range, tune_scope
        self.no_model, self.refine_mode, self.neg_share = no_model, refine, neg_share
        self.inner_folds, self.sigma, self.tol = inner_folds, sigma, tol
        self.cache_dir, self.params, self.stem_model = cache_dir, params, stem_model
        self.tune_tols = list(tune_tols) if tune_tols else [tol]
        self.span, self.span_params, self.stem_cache = span, span_params, stem_cache
        groups = [] if cnn is None else ([cnn] if isinstance(cnn, dict) else list(cnn))
        if len(groups) > len(NET_NAMES):
            raise ValueError(f"at most {len(NET_NAMES)} net groups")
        self.nets = [(NET_NAMES[i], {k: v for k, v in g.items() if k != "sources"},
                      set(g["sources"]) if g.get("sources") else None)
                     for i, g in enumerate(groups)]
        self.cnn_sources = set(cnn_sources) if cnn_sources else None
        self.w_step = w_step
        self.span_power, self.span_upper, self.span_soft = span_power, span_upper, span_soft
        self.calib = calib
        self.span_mode = span_mode
        self.decode = dict(decode or {})
        self.start_cut = list(start_cut or [])
        self.decoders, self.start_ab = {}, {}
        self.loc = dict(loc) if loc else None
        self.loc_model, self.shift_ab, self.insert_cache = None, {}, None
        if inner_se not in ("site", "tree"):
            raise ValueError(f"unknown inner_se {inner_se}")
        self.inner_se = inner_se
        self.tune_final = tune_final
        self.span_sources = set(span_sources) if span_sources else None
        self.fixed_w = {k: float(v) for k, v in (fixed_w or {}).items()}
        if self.fixed_w and len(self.nets) > 1:
            raise ValueError("fixed_w is for one net group")
        self.gap_rule = list(gap_rule or [])
        self.span_guard = bool(span_guard)
        self.rule_by_source = {}
        self.tune_weights, self.power_sources, self.fixed_thr = {}, set(), {}
        self.keep_inner, self.inner_models = False, []
        self._feat, self._span_feat = {}, {}

    # data helpers
    def _wd(self, tid):
        return whorl_data(tid, cache_dir=self.cache_dir)

    def _x(self, tid, source):
        if tid not in self._feat:
            self._feat[tid] = features(self._wd(tid), source, self.use_height)
        return self._feat[tid]

    def _rows(self, tids, src, branch, seed):
        xs, ys = [], []
        rng = np.random.default_rng(seed)
        for t in tids:
            x = self._x(t, src[t])
            zc = (np.arange(len(x)) + 0.5) * DZ
            lab = branch.loc[branch.TreeID == t, "Z"].to_numpy()
            y = soft_target(zc, lab, self.sigma)
            keep = np.ones(len(x), bool)
            if self.train_range == "labelled" and len(lab):
                keep &= (zc >= lab.min() - 0.3) & (zc <= lab.max() + 0.3)
            keep &= (y > 0.01) | (rng.random(len(x)) < self.neg_share)
            xs.append(x[keep])
            ys.append(y[keep])
        return pd.concat(xs), np.concatenate(ys)

    def _fit_lgb(self, tids, src, branch, seed=0):
        x, y = self._rows(tids, src, branch, seed)
        return lgb.LGBMRegressor(**{**LGB_PARAMS, **(self.params or {})}).fit(x, y)

    def _xs(self, tid):
        if tid not in self._span_feat:
            cb = stem.tree_data(tid, cache_dir=self.stem_cache)["feat"]["crown_base"]
            self._span_feat[tid] = span_features(self._wd(tid), cb, self.span_upper)
        return self._span_feat[tid]

    def _fit_span(self, tids, branch, src=None):
        xs, ys = [], []
        ranges = span_ranges({t: self._xs(t) for t in tids}, src) if self.span_guard else None
        for t in tids:
            x = self._xs(t)
            zc = (np.arange(len(x)) + 0.5) * DZ
            y = span_target(zc, branch.loc[branch.TreeID == t, "Z"].to_numpy(),
                            soft=self.span_soft)
            xs.append(x.iloc[::5])
            ys.append(y[::5])
        if self.span_soft > 0:
            p = {**LGB_PARAMS, "objective": "cross_entropy", "min_child_samples": 200,
                 **(self.span_params or {})}
            model = lgb.LGBMRegressor(**p).fit(pd.concat(xs), np.concatenate(ys))
        else:
            p = {**LGB_PARAMS, "objective": "binary", "min_child_samples": 200,
                 **(self.span_params or {})}
            model = lgb.LGBMClassifier(**p).fit(pd.concat(xs), np.concatenate(ys))
        if ranges is not None:
            model.span_range_ = ranges  # {source: (low, high)} of the trees it was fitted on
        return model

    def _span_prob(self, span_model, tid, source=None):
        x = clip_span(self._xs(tid), span_model, source)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            if isinstance(span_model, lgb.LGBMRegressor):
                return np.clip(span_model.predict(x), 0.0, 1.0)
            return span_model.predict_proba(x)[:, 1]

    def _models_for(self, tids, src, branch):
        """One model, or a pooled model and a NO model when no_model is own."""
        tids = list(tids)
        out = self._detectors(tids, src, branch)
        if self.span:
            out["span"] = self._fit_span(tids, branch, src)
        out.update(self.fit_nets(tids, src, branch))
        return out

    def fit_nets(self, tids, src, branch) -> dict:
        """The net groups fitted on these trees, by component name."""
        if not self.nets:
            return {}
        from pcw import seqmodel
        return {name: seqmodel.NetSet(**cfg).fit(list(tids), src, branch)
                for name, cfg, _ in self.nets}

    def inner_splits(self, trees, src) -> list:
        """The inner grouped split of a set of training trees: (train, validation) positions."""
        groups = np.array([t if self.inner_se == "tree" and src[t] == "SE" else io.group_of(t)
                           for t in trees.TreeID])
        from sklearn.model_selection import StratifiedGroupKFold
        skf = StratifiedGroupKFold(n_splits=self.inner_folds, shuffle=True, random_state=0)
        return list(skf.split(trees, trees.source, groups))

    def _detectors(self, tids, src, branch):
        if self.no_model == "own":
            other = [t for t in tids if src[t] != "NO"]
            no = [t for t in tids if src[t] == "NO"]
            return {"other": self._fit_lgb(other, src, branch),
                    "NO": self._fit_lgb(no, src, branch) if len(no) >= 3 else None}
        return {"other": self._fit_lgb(tids, src, branch)}

    def _components(self, models, tid, source):
        m = models.get("NO") if source == "NO" and models.get("NO") is not None \
            else models["other"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            comp = {"lgb": m.predict(self._x(tid, source))}
        if self.span and models.get("span") is not None and (
                self.span_sources is None or source in self.span_sources):
            p = self._span_prob(models["span"], tid, source)
            comp["span"] = np.maximum.accumulate(p) if self.span_mode == "lower" else p
        for name, _, _ in self.nets:
            if models.get(name) is not None:
                h, o = models[name].predict(tid, source)
                comp[name] = h
                if name == "cnn":
                    comp["off"] = o
        return comp

    @staticmethod
    def _combine(comp, w=0.0, a: float = 1.0, wj: float = 0.0):
        """(1 - sum w) lgb + sum w_i net_i, times the span probability to the power a. w is one
        weight (the first net group) or one weight per group. wj > 0 blends the heat of the
        independent member (component jk, pcw.ensemble) in before the span: (1 - wj) s + wj jk."""
        nets = [k for k in NET_NAMES if k in comp]
        s = comp["lgb"]
        if nets:
            wv = [float(v) for v in w] if np.ndim(w) else [float(w)] + [0.0] * (len(nets) - 1)
            s = (1 - sum(wv)) * s + sum(wi * comp[k] for wi, k in zip(wv, nets))
        if wj:
            s = (1 - wj) * s + wj * comp[ENS_NAME]
        return s * comp["span"] ** a if "span" in comp else s

    def scored(self, comp, p: dict):
        """The combined score of a component dict with the settings p of its source."""
        return self._combine(comp, p.get("w", 0.0), p.get("a", 1.0), p.get("wj", 0.0))

    def weight_grid(self, allowed, k: int) -> list:
        """Candidate weights for k net groups given the positions of those allowed for a source:
        floats for one group, tuples (one weight per group, sum at most 1) for several."""
        if k <= 1:
            if not allowed:
                return [0.0]
            if self.w_step is None:
                return list(W_GRID)
            return [float(v) for v in np.round(np.arange(0, 1 + 1e-9, self.w_step), 6)]
        step = self.w_step or 0.25
        n = round(1 / step)
        out = [()]
        for i in range(k):
            out = [c + (j,) for c in out for j in (range(n + 1) if i in allowed else (0,))
                   if sum(c) + j <= n]
        return [tuple(round(j * step, 6) for j in c) for c in out]

    def _score(self, models, tid, source, w: float = 0.0):
        return self._combine(self._components(models, tid, source), w)

    @staticmethod
    def count_features(comp) -> np.ndarray:
        """Tree level numbers for the whorl count model, from the model outputs only."""
        span = comp.get("span", np.ones(len(comp["lgb"])))
        s = comp["lgb"] * span
        cand = local_maxima(s)
        return np.array([span.sum() * DZ, s.sum() * DZ, float((s[cand] > 0.3).sum())])

    def _fit_counts(self, comps, src, branch):
        """Linear model per source (pooled fallback) from count_features to the label count."""
        from sklearn.linear_model import LinearRegression
        x = {t: self.count_features(c) for t, c in comps.items()}
        y = {t: float((branch.TreeID == t).sum()) for t in comps}
        out = {}
        for source in sorted({src[t] for t in comps}) + ["all"]:
            ts = [t for t in comps if source == "all" or src[t] == source]
            if len(ts) >= 8:
                out[source] = LinearRegression().fit(np.array([x[t] for t in ts]),
                                                     np.array([y[t] for t in ts]))
        return out

    def _n_hat(self, comp, source):
        m = self.count_models.get(source, self.count_models["all"])
        return max(1.0, float(m.predict(self.count_features(comp)[None])[0]))

    @staticmethod
    def pick_top(score, k: int, gap: float, cand=None):
        """The k highest peaks at least gap apart."""
        idx = pick_peaks(score, PICK_FLOOR, gap, cand)
        if len(idx) > k:
            idx = np.sort(idx[np.argsort(-score[idx], kind="stable")[:k]])
        return idx

    def _positions(self, idx, score, tid, comp=None):
        if self.refine_mode == "cnn_offset" and comp is not None and "off" in comp:
            return (idx + 0.5 + np.clip(comp["off"][idx], -3, 3)) * DZ
        if self.refine_mode == "none":
            return (idx + 0.5) * DZ
        if self.refine_mode == "score":
            return refine(idx, score)
        return refine_on_signal(idx, branch_signal(self._wd(tid)))

    def fit(self, trees, stem_df, branch):
        src = dict(zip(trees.TreeID, trees.source))
        self.heights = dict(zip(trees.TreeID, trees.height))
        self.trivial = baselines.TrivialBaseline().fit(trees, stem_df, branch)
        if self.stem_model is not None:
            self.stem_model.fit(trees, stem_df, branch)
        # inner grouped split for out of sample scores on the training trees
        scores = {}
        self.inner_models = []
        for tr, va in self.inner_splits(trees, src):
            models = self._models_for(trees.TreeID.iloc[tr], src, branch)
            for t in trees.TreeID.iloc[va]:
                scores[t] = self._components(models, t, src[t])
            if self.keep_inner:
                self.inner_models.append((list(trees.TreeID.iloc[va]), models))
        if self.calib == "count":
            self.count_models = self._fit_counts(scores, src, branch)
        self.inner_comps = scores  # out of sample components of the training trees
        self.params_by_source = self._tune(scores, src, branch)
        if self.tune_final:
            self.params_by_source = self._tune(scores, src, branch,
                                               final=self._cross_loc(trees, src, branch))
        self._fit_decoders(trees, src, branch)
        self.loc_model = self._fit_loc(src, branch)
        self.rule_by_source = self._tune_rule(src, branch)
        self.models = self._models_for(trees.TreeID, src, branch)
        return self

    def _signal(self, tid):
        return branch_signal(self._wd(tid))

    def _pick(self, comp, s, p, source):
        if self.calib == "count":
            return self.pick_top(s, round(p["thr"] * self._n_hat(comp, source)), p["gap"])
        return pick_peaks(s, p["thr"], p["gap"])

    def _tree_offset(self, tid, z):
        return insertion.tree_offset(insertion.insertion_data(tid, cache_dir=self.insert_cache), z)

    def _shifted(self, tid, source, z, shift_ab=None):
        """Peaks moved by the tree shift a + b m of their source (unchanged without one)."""
        ab = (self.shift_ab if shift_ab is None else shift_ab).get(source)
        if ab is None or len(z) == 0:
            return z
        return z + ab[0] + ab[1] * self._tree_offset(tid, z)

    def _fit_loc(self, src, branch):
        """Tree shift and localisation model on the inner out of fold peaks (None when loc is
        off). Each peak trains toward its nearest label within LOC_REACH."""
        self.shift_ab = {}
        if not self.loc:
            return None
        self.shift_ab, model = self._fit_shift_loc(self._inner_peaks(src, branch), src)
        return model

    def _cross_loc(self, trees, src, branch) -> dict:
        """Per training tree the (tree shift, localisation model) fitted on the inner peaks of the
        trees outside its inner fold, so that the tree's own labels did not train what moves its
        peaks. ({}, None) for every tree when loc is off."""
        if not self.loc:
            return {t: ({}, None) for t in trees.TreeID}
        peaks = self._inner_peaks(src, branch)
        out = {}
        for _, va in self.inner_splits(trees, src):
            held = set(trees.TreeID.iloc[va])
            fitted = self._fit_shift_loc({t: v for t, v in peaks.items() if t not in held}, src)
            out.update({t: fitted for t in held})
        return out

    def _inner_peaks(self, src, branch) -> dict:
        """Peaks of the inner out of fold scores of the trees that train the shift and the
        localisation, picked with the tuned settings: tree -> (score, indices, positions, offset
        to the nearest label, within LOC_REACH)."""
        train = set(self.loc.get("train_sources") or self.loc["sources"]) | self._shift_sources()
        peaks = {}
        for t, comp in self.inner_comps.items():
            lab = branch.loc[branch.TreeID == t, "Z"].to_numpy()
            if src[t] not in train or len(lab) == 0:
                continue
            p = self.params_by_source.get(src[t], self.params_by_source["all"])
            s = self.scored(comp, p)
            idx = self._pick(comp, s, p, src[t])
            if len(idx) == 0:
                continue
            z = self._positions(idx, s, t, comp)
            d = lab[np.argmin(np.abs(z[:, None] - lab[None, :]), axis=1)] - z
            peaks[t] = (s, idx, z, d, np.abs(d) <= LOC_REACH)
        return peaks

    def _fit_shift_loc(self, peaks, src):
        """(tree shift per source, localisation model or None) from the peaks of some trees."""
        shift_ab = {}
        for source in sorted({src[t] for t in peaks} & self._shift_sources()):
            rows = [(self._tree_offset(t, z), d[ok].mean(), ok.sum())
                    for t, (_, _, z, d, ok) in peaks.items() if src[t] == source and ok.any()]
            if len(rows) >= 3:
                x, y, n = (np.array(c, float) for c in zip(*rows))
                w = np.sqrt(n)
                shift_ab[source] = np.linalg.lstsq(np.c_[w, w * x], w * y, rcond=None)[0]
        xs, ys = [], []
        for t, (s, idx, z, d, ok) in peaks.items():
            base = self._shifted(t, src[t], z, shift_ab)
            xs.append(loc_features(s, self._signal(t), idx[ok], stem.SRC_CODE[src[t]]))
            ys.append((z + d - base)[ok])
        if not xs or sum(len(y) for y in ys) < 50:
            return shift_ab, None
        return shift_ab, lgb.LGBMRegressor(**LOC_PARAMS).fit(np.vstack(xs), np.concatenate(ys))

    def _shift_sources(self) -> set:
        ts = (self.loc or {}).get("tree_shift")
        if not ts:
            return set()
        return set(self.loc["sources"]) if ts is True else set(ts)

    def _localise(self, idx, s, z, tid, source, fitted=None):
        """Peak positions moved by the tree shift and the localisation model, for the sources
        they cover. fitted: a (tree shift, model) pair to use instead of the model's own."""
        if not self.loc or len(idx) == 0:
            return z
        shift_ab, model = (self.shift_ab, self.loc_model) if fitted is None else fitted
        z = self._shifted(tid, source, z, shift_ab)
        if model is None or source not in self.loc["sources"]:
            return z
        x = loc_features(s, self._signal(tid), idx, stem.SRC_CODE[source])
        return z + np.clip(model.predict(x), -LOC_REACH, LOC_REACH)

    def _final_positions(self, s, cand, comp, tid, source, fitted):
        """A function from picked peaks (indices among cand) to where predict puts them with the
        (tree shift, model) pair fitted: refined, shifted, localised, inside the tree (the start
        cut, fitted after tuning, is not applied). What is per peak is computed once for cand."""
        zr = self._positions(cand, s, tid, comp)
        shift_ab, model = fitted
        ab = shift_ab.get(source) if self.loc else None
        if ab is not None:
            est, moved = insertion.estimate(
                insertion.insertion_data(tid, cache_dir=self.insert_cache), zr)
        off = np.zeros(len(cand))
        if self.loc and model is not None and source in self.loc["sources"] and len(cand):
            x = loc_features(s, self._signal(tid), cand, stem.SRC_CODE[source])
            off = np.clip(model.predict(x), -LOC_REACH, LOC_REACH)
        h = self.heights[tid]

        def at(idx):
            j = np.searchsorted(cand, idx)
            z = zr[j]
            if ab is not None and len(j):
                m = moved[j]
                z = z + ab[0] + ab[1] * (float(np.median((est - zr)[j][m])) if m.any() else 0.0)
            z = z + off[j]
            return z[(z >= 0) & (z <= h)]
        return at

    def _tune(self, scores, src, branch, final=None):
        """Threshold (or count factor), spacing, ensemble weight and span exponent per source
        that maximise the mean per tree F1 over tune_tols. scores maps a tree to its score array
        or to its component dict. final: None scores the bin centres of the peaks; a dict tree ->
        (tree shift, localisation model) scores the positions predict would give with them."""
        comps = {t: v if isinstance(v, dict) else {"lgb": v} for t, v in scores.items()}
        names = [n for n in NET_NAMES if any(n in c for c in comps.values())]
        group_src = {name: srcs for name, _, srcs in self.nets}
        labels = {t: branch.loc[branch.TreeID == t, "Z"].to_numpy() for t in comps}
        n_hat = {t: self._n_hat(c, src[t]) for t, c in comps.items()} \
            if self.calib == "count" else {}
        cache = {}
        best = {}
        for source in sorted({src[t] for t in comps}) + ["all"]:
            ts = [t for t in comps if source == "all" or src[t] == source]
            if source != "all" and len(ts) < 3:
                continue
            allowed = [i for i, name in enumerate(names)
                       if (self.cnn_sources is None or source in self.cnn_sources)
                       and (group_src.get(name) is None or source in group_src[name])]
            grid = self.weight_grid(allowed, len(names))
            if source in self.fixed_w and allowed:
                grid = [self.fixed_w[source]]
            ens = tuple(getattr(self, "ens_grid", None) or (0.0,))
            if any(ENS_NAME not in comps[t] for t in ts):
                ens = (0.0,)
            top = (-1.0, 0.5, 0.15, grid[0], 1.0, ens[0])
            powers = POW_GRID if (self.span_power or source in self.power_sources) else (1.0,)
            tw = np.array([self.tune_weights.get(t, 1.0) for t in ts]) if self.tune_weights else None
            for w, wj, a in [(w, wj, a) for w in grid for wj in ens for a in powers]:
                for t in ts:
                    if (w, a, wj, t) not in cache:
                        s = self._combine(comps[t], w, a, wj)
                        cand = local_maxima(s)
                        at = None
                        if final is not None:
                            cand = cand[s[cand] >= PICK_FLOOR]  # no pick goes below it
                            at = self._final_positions(s, cand, comps[t], t, src[t], final[t])
                        cache[(w, a, wj, t)] = (s, cand, at)
                levels = C_GRID if self.calib == "count" else THR_GRID
                if source in self.fixed_thr:
                    levels = [self.fixed_thr[source]]
                for lev in levels:
                    for gap in GAP_GRID:
                        f1s = []
                        for t in ts:
                            s, cand, at = cache[(w, a, wj, t)]
                            lab = labels[t]
                            if self.calib == "count":
                                idx = self.pick_top(s, round(lev * n_hat[t]), gap, cand)
                            else:
                                idx = pick_peaks(s, lev, gap, cand)
                            z = (idx + 0.5) * DZ if at is None else at(idx)
                            if tw is None:
                                f1s += self._tune_f1s(z, lab)
                            else:
                                f1s.append(float(np.mean(self._tune_f1s(z, lab))))
                        f = float(np.mean(f1s)) if tw is None else float(np.average(f1s, weights=tw))
                        if f > top[0]:
                            top = (f, float(lev), float(gap), w, float(a), float(wj))
            w = list(top[3]) if isinstance(top[3], tuple) else float(top[3])
            best[source] = {"f1_inner": top[0], "thr": top[1], "gap": top[2], "w": w,
                            "a": top[4]}
            if ens != (0.0,):
                best[source]["wj"] = top[5]
        return best

    def _tune_f1s(self, z, lab) -> list:
        """F1 of predictions z against labels at each of tune_tols, scored as tuning scores."""
        if self.tune_scope == "in_range" and len(lab):
            z = z[(z >= lab.min() - self.tol) & (z <= lab.max() + self.tol)]
        elif self.tune_scope == "official" and len(lab):
            z = scoring.scored_predictions(z, lab, self.tol)
        out = []
        for tol in self.tune_tols:
            c = scoring.whorl_counts(z, lab, tol)
            out.append(2 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"]) if c["tp"] else 0.0)
        return out

    def _tune_rule(self, src, branch) -> dict:
        """Gap rule setting and threshold per source of gap_rule, on the inner components with the
        tuned spacing, net weight and span exponent: {source: {thr, rule, f1_inner, f1_off}}."""
        from pcw import gaprule
        out = {}
        for source in self.gap_rule:
            ts = [t for t in self.inner_comps if src[t] == source]
            if len(ts) < 3:
                continue
            p = self.params_by_source.get(source, self.params_by_source["all"])
            labels = {t: branch.loc[branch.TreeID == t, "Z"].to_numpy() for t in ts}
            curves = {}
            for t in ts:
                s = self.scored(self.inner_comps[t], p)
                curves[t] = (s, local_maxima(s))
            thrs = [p["thr"]] + [float(v) for v in THR_GRID if not np.isclose(v, p["thr"])]
            top, f_off = None, None
            for rule in [gaprule.OFF] + [r for r in gaprule.RULE_GRID if r != gaprule.OFF]:
                for thr in thrs:
                    f1s = []
                    for t in ts:
                        s, cand = curves[t]
                        idx = gaprule.apply(s, pick_peaks(s, thr, p["gap"], cand), *rule)
                        f1s += self._tune_f1s((idx + 0.5) * DZ, labels[t])
                    f = float(np.mean(f1s))
                    if f_off is None:
                        f_off = f
                    if top is None or f > top[0]:
                        top = (f, thr, rule)
            out[source] = {"thr": top[1], "rule": top[2], "f1_inner": top[0], "f1_off": f_off}
        return out

    def _fit_decoders(self, trees, src, branch):
        """Start height lines and decoder settings for the sources that ask for them."""
        hh = dict(zip(trees.TreeID, trees.height))
        self.decoders, self.start_ab = {}, {}
        for s in set(self.decode) | set(self.start_cut):
            ts = [t for t in trees.TreeID if src[t] == s]
            if len(ts) < 3:
                continue
            labs = [np.sort(branch.loc[branch.TreeID == t, "Z"].to_numpy()) for t in ts]
            hs = [hh[t] for t in ts]
            ab = decode.fit_start(hs, [z[0] for z in labs])
            self.start_ab[s] = ab
            mode = self.decode.get(s)
            if mode == "smart_comb":
                self.decoders[s] = {"mode": mode, **decode.tune_smart_comb(hs, labs, ab)}
            elif mode == "comb":
                self.decoders[s] = {"mode": mode, **decode.tune_comb_offset(hs, labs, ab)}
            elif mode == "comb_cm":
                self.decoders[s] = {"mode": mode, **decode.tune_comb_cm(hs, labs, ab)}
            elif mode == "dp":
                p = self.params_by_source.get(s, self.params_by_source["all"])
                sc = [self.scored(self.inner_comps[t], p)
                      for t in ts]
                logp = decode.gap_log_prior(labs)
                self.decoders[s] = {"mode": mode, "logp": logp,
                                    **decode.tune_dp(sc, hs, labs, ab, logp)}

    def predict_whorls(self, source, height, tree_id):
        d = self.decoders.get(source)
        if d and d["mode"] == "smart_comb":
            st = max(0.0, decode.start_height(self.start_ab[source], height) + d["offset"])
            return decode.smart_comb(height, st, d["g0"], d["g1"])
        if d and d["mode"] == "comb":
            st = decode.start_height(self.start_ab[source], height) + d["offset"]
            return decode.comb_at(height, st, d["spacing"])
        if d and d["mode"] == "comb_cm":
            st = decode.start_height(self.start_ab[source], height) + d["offset"]
            return decode.comb_cm(height, st, d["spacing"])
        p = self.params_by_source.get(source, self.params_by_source["all"])
        comp = self._components(self.models, tree_id, source)
        s = self.scored(comp, p)
        idx = self._pick(comp, s, p, source)
        rule = self.rule_by_source.get(source)
        if rule is not None and not d:
            from pcw import gaprule
            idx = gaprule.apply(s, pick_peaks(s, rule["thr"], p["gap"]), *rule["rule"])
        if d and d["mode"] == "dp":
            st = decode.start_height(self.start_ab[source], height) - START_MARGIN
            idx = decode.dp_decode(s, round(max(0.0, st) / DZ), d["logp"], d["w"], d["theta"],
                                   d["beta"])
        z = self._positions(idx, s, tree_id, comp)
        if not d:
            z = self._localise(idx, s, z, tree_id, source)
        if source in self.start_cut and source in self.start_ab:
            z = z[z >= decode.start_height(self.start_ab[source], height) - START_MARGIN]
        return np.sort(z[(z >= 0) & (z <= height)])

    def predict(self, source, height, tree_id=None):
        wz = self.predict_whorls(source, height, tree_id)
        if self.stem_model is not None:
            _, sz, sd = self.stem_model.predict(source, height, tree_id=tree_id)
        else:
            _, sz, sd = self.trivial.predict(source, height)
        return wz, sz, sd
