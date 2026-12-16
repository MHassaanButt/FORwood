"""Stem geometry: robust circle fit per slice, stem axis tracker, stem and branch split."""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from pcw import dataversion

VERSION = "6"  # part of the cache key, bump when the output changes
STEP = 0.25  # distance between slice centres in metres
HALF = 0.10  # slice half thickness
WINDOW = 0.45  # radius of the point window around a centre used for the circle fit
MIN_R, MAX_R = 0.03, 0.60
MIN_CONTRAST = 2.5
START_HEIGHTS = (1.4, 2.4, 3.4, 5.0)  # metres, heights where start candidates are collected
BOX_SEARCH = 1.5  # metres, extra start candidates are searched this close to the box centre
CENTRE_SCALE = 1.5  # metres, weak prior that the stem is near the cloud's box centre


def _circle_from_3(p):
    """Circles through point triples p of shape (m, 3, 2). Returns cx, cy, r (NaN if collinear)."""
    ax, ay, bx, by, cx, cy = (p[:, 0, 0], p[:, 0, 1], p[:, 1, 0], p[:, 1, 1], p[:, 2, 0],
                              p[:, 2, 1])
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    with np.errstate(divide="ignore", invalid="ignore"):
        ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay)
              + (cx**2 + cy**2) * (ay - by)) / d
        uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx)
              + (cx**2 + cy**2) * (bx - ax)) / d
    return ux, uy, np.hypot(ax - ux, ay - uy)


def fit_circle(x, y, centre=None, max_shift: float = 0.2, tol: float = 0.01, n_hyp: int = 500):
    """Robust circle fit: RANSAC, then least squares on the inliers.

    Hypotheses need a radius in [MIN_R, MAX_R] and, when centre is given, a centre within
    max_shift of it. Returns (cx, cy, r, n_inliers, coverage, rms, contrast) or None. Coverage is the
    share of 12 angular sectors that hold inliers. Contrast is the inlier count over the
    larger point count of the bands just inside and outside the ring. Deterministic: the sampling seed is fixed.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 10:
        return None
    rng = np.random.default_rng(0)
    sub = rng.choice(len(x), size=min(len(x), 2000), replace=False)
    sx, sy = x[sub], y[sub]
    idx = rng.integers(0, len(sx), size=(n_hyp, 3))
    ux, uy, ur = _circle_from_3(np.stack([sx[idx], sy[idx]], axis=-1))
    good = np.isfinite(ur) & (ur >= MIN_R) & (ur <= MAX_R)
    if centre is not None:
        good &= np.hypot(ux - centre[0], uy - centre[1]) <= max_shift
    if not good.any():
        return None
    ux, uy, ur = ux[good], uy[good], ur[good]
    dist = np.hypot(sx[:, None] - ux[None, :], sy[:, None] - uy[None, :])
    n_in = (np.abs(dist - ur[None, :]) <= tol).sum(axis=0)
    k = int(np.argmax(n_in))
    cx, cy, r = float(ux[k]), float(uy[k]), float(ur[k])
    for _ in range(3):  # least squares on the points near the current circle
        keep = np.abs(np.hypot(x - cx, y - cy) - r) <= 2 * tol
        if keep.sum() < 8:
            return None
        a = np.column_stack([2 * x[keep], 2 * y[keep], np.ones(keep.sum())])
        sol, *_ = np.linalg.lstsq(a, x[keep] ** 2 + y[keep] ** 2, rcond=None)
        r2 = sol[2] + sol[0] ** 2 + sol[1] ** 2
        if r2 <= 0:
            return None
        cx, cy, r = float(sol[0]), float(sol[1]), float(np.sqrt(r2))
    res = np.abs(np.hypot(x - cx, y - cy) - r)
    keep = res <= 2 * tol
    xs, ys = x[keep], y[keep]
    ang = np.arctan2(ys - cy, xs - cx)
    cover = len(np.unique(np.floor((ang + np.pi) / (2 * np.pi) * 12).astype(int).clip(0, 11))) / 12
    rms = float(np.sqrt(np.mean(res[keep] ** 2)))
    signed = np.hypot(x - cx, y - cy) - r
    out_band = np.sum((signed > 0.03) & (signed <= 0.07))
    in_band = np.sum((signed < -0.03) & (signed >= -0.07))
    contrast = float(keep.sum() / (max(out_band, in_band) + 1))
    return cx, cy, r, int(keep.sum()), cover, rms, contrast


def is_stem_fit(fit) -> bool:
    """A fit counts as a stem when it is round, supported over enough of the circle and sized."""
    if fit is None:
        return False
    _, _, r, n, cover, rms, contrast = fit
    return (n >= 25 and cover >= 0.25 and MIN_R <= r <= MAX_R and rms < 0.03
            and contrast >= MIN_CONTRAST)


def density_peaks(x, y, centre=None, radius=None, cell=0.05, k=3):
    """Up to k peaks (x, y, value) of the smoothed point density in xy."""
    if len(x) == 0:
        return []
    if centre is None:
        x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
    else:
        x0, x1, y0, y1 = centre[0] - radius, centre[0] + radius, centre[1] - radius, \
            centre[1] + radius
    nx, ny = max(int(np.ceil((x1 - x0) / cell)), 1), max(int(np.ceil((y1 - y0) / cell)), 1)
    h, _, _ = np.histogram2d(x, y, bins=[nx, ny], range=[[x0, x0 + nx * cell], [y0, y0 + ny * cell]])
    h = gaussian_filter(h, 3)
    peak = (h == maximum_filter(h, size=7)) & (h > 0.2 * h.max())
    ix, iy = np.nonzero(peak)
    order = np.argsort(-h[ix, iy])[:k]
    return [(x0 + (ix[i] + 0.5) * cell, y0 + (iy[i] + 0.5) * cell, float(h[ix[i], iy[i]]))
            for i in order]


class _Slices:
    """Points sorted by height with fast slice access."""

    def __init__(self, x, y, z):
        o = np.argsort(z, kind="stable")
        self.x, self.y, self.z = x[o], y[o], z[o]
        top = float(self.z[-1])
        self.zc = np.arange(STEP / 2 + 0.0, top, STEP)

    def pts(self, i):
        i0 = np.searchsorted(self.z, self.zc[i] - HALF)
        i1 = np.searchsorted(self.z, self.zc[i] + HALF)
        return self.x[i0:i1], self.y[i0:i1]


def radius_ok(r: float, past, direction: int) -> bool:
    """Gate on a new radius given the radii already accepted on this track (oldest first).

    Short term: within 0.03 m + 15 percent of the median of the last 3.
    Long term: going up the radius may not exceed the median of the last 12 by more than
    5 percent + 0.005 m, going down it may not fall below it by as much. This stops a slow
    creep onto a thicker neighbour while normal taper and base flare pass.
    """
    if len(past) == 0:
        return True
    short = float(np.median(past[-3:]))
    if abs(r - short) > 0.03 + 0.15 * short:
        return False
    if len(past) >= 6:
        long = float(np.median(past[-12:]))
        if direction > 0 and r > 1.05 * long + 0.005:
            return False
        if direction < 0 and r < 0.95 * long - 0.005:
            return False
    return True


def _fit_at(px, py, c, max_shift=0.2, r_past=None, direction=1):
    """Circle fit around a predicted centre, with a density peak retry. Returns (fit, ok).

    With r_past (radii accepted so far) the new radius must pass radius_ok, so the track does not
    jump to a neighbouring stem.
    """
    for attempt in range(2):
        m = np.hypot(px - c[0], py - c[1]) < WINDOW
        fit = fit_circle(px[m], py[m], centre=c, max_shift=max_shift)
        if is_stem_fit(fit) and (r_past is None or radius_ok(fit[2], r_past, direction)):
            return fit, True
        if attempt == 0:
            pk = density_peaks(px[m], py[m], centre=c, radius=0.3, k=1)
            if not pk:
                break
            c = (pk[0][0], pk[0][1])
    return None, False


def _track(sl: _Slices, start: int, c0):
    """Follow one stem from slice start, up and down. Returns centres, radii, ok flags."""
    ns = len(sl.zc)
    cen = np.full((ns, 2), np.nan)
    rad = np.full(ns, np.nan)
    qual = np.full((ns, 4), np.nan)  # inliers, coverage, rms, contrast of each good fit
    ok = np.zeros(ns, bool)
    fit, good = _fit_at(*sl.pts(start), tuple(c0))
    first = np.array(fit[:2]) if good else np.array(c0, float)
    r_start = fit[2] if good else np.nan
    cen[start] = first
    if good:
        rad[start], ok[start], qual[start] = fit[2], True, fit[3:7]
    for direction in (1, -1):
        hist = [(sl.zc[start], first[0], first[1], r_start)] if good else []
        pred = first
        for i in range(start + direction, ns if direction == 1 else -1, direction):
            if len(hist) >= 2:
                h = hist[-4:]
                zz = [q[0] for q in h]
                slope = np.clip([np.polyfit(zz, [q[1] for q in h], 1)[0],
                                 np.polyfit(zz, [q[2] for q in h], 1)[0]], -0.3, 0.3)
                pred = np.array([hist[-1][1], hist[-1][2]]) + slope * (sl.zc[i] - hist[-1][0])
            r_past = [q[3] for q in hist] if hist else None
            fit, good_i = _fit_at(*sl.pts(i), tuple(pred), max_shift=0.08 if hist else 0.2,
                                  r_past=r_past, direction=direction)
            if good_i:
                cen[i], rad[i], ok[i], qual[i] = fit[:2], fit[2], True, fit[3:7]
                hist.append((sl.zc[i], fit[0], fit[1], fit[2]))
                pred = np.array(fit[:2])
            else:
                cen[i] = pred
    return cen, rad, ok, qual


def _smooth(vals, ok, win=9):
    """Running median over good slices, then linear fill to every slice."""
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return np.full(len(vals), np.nan)
    v = vals[idx]
    h = win // 2
    med = np.array([np.median(v[max(0, j - h): j + h + 1], axis=0) for j in range(len(v))])
    grid = np.arange(len(vals))
    if med.ndim == 1:
        return np.interp(grid, idx, med)
    return np.column_stack([np.interp(grid, idx, med[:, k]) for k in range(med.shape[1])])


def stem_geometry(x, y, z, n_starts: int = 4) -> dict:
    """Slice heights, smoothed axis (cx, cy), radius r, raw ok flags and a reliability flag.

    Z must be height above ground. The stem is tracked from a start slice near 1.3 m up and
    down. Several start candidates are tracked and the one with most stem fits wins, so a
    neighbouring stem is not followed. r is NaN where no stem was fitted.
    """
    sl = _Slices(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    ns = len(sl.zc)
    # the clouds are crops around the labelled tree, so the stem lies near the box centre
    box = np.array([(sl.x.min() + sl.x.max()) / 2, (sl.y.min() + sl.y.max()) / 2])
    # candidates come from several start heights, because some clouds have a hole at the
    # base and a stem can be missing at one height and clear at the next
    cands = []
    for k, zq in enumerate(START_HEIGHTS):
        i = int(min(np.searchsorted(sl.zc, zq), ns - 1))
        px, py = sl.pts(i)
        if len(px) < 50:
            continue
        found = density_peaks(px, py, k=n_starts if k == 0 else 0)
        found += density_peaks(px, py, centre=tuple(box), radius=BOX_SEARCH, k=2)
        for pk in found:
            if all(np.hypot(pk[0] - c[1][0], pk[1] - c[1][1]) > 0.3 for c in cands):
                cands.append((i, (pk[0], pk[1]), pk[2]))
    if not cands:
        i = int(np.argmax([len(sl.pts(j)[0]) for j in range(ns)]))
        px, py = sl.pts(i)
        cands = [(i, (float(np.mean(px)), float(np.mean(py))), 0.0)]
    best = None
    for i, c0, dens in cands:
        cen, rad, ok, qual = _track(sl, i, c0)
        d_box = np.hypot(*(np.median(cen[ok], axis=0) - box)) if ok.any() else 99.0
        score = (ok.sum() * np.exp(-((d_box / CENTRE_SCALE) ** 2)), dens)
        if best is None or score > best[0]:
            best = (score, cen, rad, ok, qual)
    _, cen, rad, ok, qual = best
    reliable = ok.mean() >= 0.2
    if reliable:
        c = _smooth(cen, ok)
        r = _smooth(rad, ok)
    else:
        # stem not visible (airborne): use the crown apex and a straight axis
        top = sl.z > sl.z[-1] - 1.0
        apex = np.array([np.median(sl.x[top]), np.median(sl.y[top])])
        c = np.tile(apex, (ns, 1))
        r = np.full(ns, np.nan)
    n_slice = np.array([len(sl.pts(i)[0]) for i in range(ns)])
    return {"z": sl.zc, "cx": c[:, 0], "cy": c[:, 1], "r": r, "ok": ok,
            "reliable": np.array(reliable), "r_raw": rad, "n_in": qual[:, 0],
            "cover": qual[:, 1], "rms": qual[:, 2], "contrast": qual[:, 3], "n_slice": n_slice}


def axis_radius_at(geo: dict, z):
    """Axis centre and radius at heights z by linear interpolation of the slice values."""
    r = geo["r"]
    if np.isnan(r).all():
        rr = np.full(len(np.atleast_1d(z)), np.nan)
    else:
        rr = np.interp(z, geo["z"], np.where(np.isnan(r), np.nanmedian(r), r))
    return np.interp(z, geo["z"], geo["cx"]), np.interp(z, geo["z"], geo["cy"]), rr


def split_branch(x, y, z, geo: dict, margin: float = 0.05, factor: float = 1.2, fallback_r=0.15):
    """True for branch points: farther from the axis than factor * radius + margin."""
    ax, ay, r = axis_radius_at(geo, z)
    r = np.where(np.isnan(r), fallback_r, r)
    return np.hypot(x - ax, y - ay) > factor * r + margin


def cached_geometry(path, tree_id: str, cache_dir=None, loader=None) -> dict:
    """Geometry for one tree, cached by tree id and code version."""
    cdir = dataversion.resolve(cache_dir, "geometry")
    cdir.mkdir(parents=True, exist_ok=True)
    f = cdir / f"{tree_id}_v{VERSION}.npz"
    if f.exists():
        with np.load(f, allow_pickle=False) as d:
            return {k: d[k] for k in d.files}
    from pcw.io import load_cloud
    x, y, z = (loader or load_cloud)(path)
    geo = stem_geometry(x, y, z)
    np.savez(f, **geo)
    return geo
