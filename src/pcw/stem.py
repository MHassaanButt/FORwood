"""Stem profile model: geometric profile, taper carried above the visible part, a model for
hidden stems and a learned correction. Everything learned is fitted on training trees only."""
from __future__ import annotations

import warnings
from pathlib import Path

import laspy
import lightgbm as lgb
import numpy as np
import pandas as pd

from pcw import baselines, dataversion, geometry, io, scoring

VERSION = "1"
CROWN_U = (0.3, 0.5, 0.7, 0.9)
MIN_FITS = 3  # reliable fits needed to trust a geometric profile
D_FLOOR = 0.005
MAX_D_OVER_H = 0.03  # plausibility bound, train labels reach 0.0185
SRC_CODE = {"FI": 0, "SE": 1, "NO": 2}
JOINT = ("joint", "joint_raw")  # pcw.jointstem radii for FI trees (q30 for SE)


# ---------------------------------------------------------------- per tree data and cache
def cloud_features(x, y, z, geo: dict) -> dict:
    """Tree level numbers from the cloud: height, density, crown widths and crown base."""
    h = float(z.max())
    ax, ay, _ = geometry.axis_radius_at(geo, z)
    d = np.hypot(x - ax, y - ay)
    f = {"H": h, "n_points": float(len(z)), "dens_per_m": len(z) / h,
         "top_share": float(np.mean(z > 0.7 * h))}
    for u in CROWN_U:
        m = np.abs(z / h - u) < 0.05
        f[f"w95_{int(u * 100)}"] = float(np.percentile(d[m], 95)) if m.sum() > 20 else np.nan
    base = h
    for lo in np.arange(2.0, h - 1.0, 1.0):
        m = (z >= lo) & (z < lo + 1.0)
        if m.sum() > 20 and np.percentile(d[m], 90) > 1.0:
            base = float(lo)
            break
    f["crown_base"] = base
    return f


CROWN_LO = 0.3  # crown points for the centroid: at or above this share of the tree height
CROWN_VERSION = "3"
STEM_CLASS = 4  # FOR-instance stem class (NO clouds only)
W4_TOP, W4_SLICE, W4_MIN = 6.0, 0.5, 10  # lower stem width: slices below W4_TOP m


def stem_class_width(x, y, z, c) -> float:
    """Width of the stem class points on the lower stem: in each W4_SLICE m slice below W4_TOP m
    with at least W4_MIN points of class STEM_CLASS, twice the median distance to the slice
    centroid; the median over slices (NaN without such slices or without classes)."""
    if c is None:
        return float("nan")
    m = np.asarray(c) == STEM_CLASS
    x, y, z = x[m], y[m], z[m]
    out = []
    for lo in np.arange(0.0, W4_TOP, W4_SLICE):
        s = (z >= lo) & (z < lo + W4_SLICE)
        if s.sum() >= W4_MIN:
            out.append(2 * float(np.median(np.hypot(x[s] - x[s].mean(), y[s] - y[s].mean()))))
    return float(np.median(out)) if out else float("nan")


def stem_class_count(z, c) -> float:
    """Number of stem class points below W4_TOP m (0 without classes): what stem_class_width has to
    work with."""
    if c is None:
        return 0.0
    return float(np.sum((np.asarray(c) == STEM_CLASS) & (np.asarray(z) < W4_TOP)))


def centroid_crown_features(x, y, z, c=None) -> dict:
    """Crown widths w95_<u> as in cloud_features, but measured from the xy centroid of the crown
    points (z at least CROWN_LO of the height) instead of the stem axis, the distance from that
    centroid to the nearest box edge, w4_low (stem_class_width, when classes c are given) and
    n4_low (stem_class_count)."""
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    h = float(z.max())
    crown = z >= CROWN_LO * h
    cx, cy = float(x[crown].mean()), float(y[crown].mean())
    d = np.hypot(x - cx, y - cy)
    f = {}
    for u in CROWN_U:
        m = np.abs(z / h - u) < 0.05
        f[f"w95_{int(u * 100)}"] = float(np.percentile(d[m], 95)) if m.sum() > 20 else np.nan
    f["cx"], f["cy"] = cx, cy
    f["edge"] = float(min(cx - x.min(), x.max() - cx, cy - y.min(), y.max() - cy))
    f["w4_low"] = stem_class_width(x, y, z, c)
    f["n4_low"] = stem_class_count(z, c)
    return f


def crown_data(tid: str, path=None, cache_dir=None) -> dict:
    """centroid_crown_features of one tree, cached next to tree_data."""
    f = Path(dataversion.resolve(cache_dir, "stem")) / f"{tid}_crown{CROWN_VERSION}.npz"
    if not f.exists():
        if path is None:
            raise FileNotFoundError(f"no cached crown data for tree {tid}")
        las = laspy.read(path)
        c = np.asarray(las.classification, int)
        feat = centroid_crown_features(np.asarray(las.x, float), np.asarray(las.y, float),
                                       np.asarray(las.z, float), c if (c > 0).any() else None)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **feat)
    with np.load(f, allow_pickle=False) as d:
        return {k: float(d[k]) for k in d.files}


def _cache_file(tid: str, cache_dir) -> Path:
    return Path(cache_dir) / f"{tid}_s{VERSION}_g{geometry.VERSION}.npz"


def tree_data(tid: str, path=None, cache_dir=None) -> dict:
    """Geometry and cloud features of one tree, cached by tree id and code versions.

    Without a path the cache must already hold the tree.
    """
    f = _cache_file(tid, dataversion.resolve(cache_dir, "stem"))
    if not f.exists():
        if path is None:
            raise FileNotFoundError(f"no cached data for tree {tid}")
        x, y, z = io.load_cloud(path)
        geo = geometry.stem_geometry(x, y, z)
        feat = cloud_features(x, y, z, geo)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **geo, **{"f_" + k: v for k, v in feat.items()})
    with np.load(f, allow_pickle=False) as d:
        geo = {k: d[k] for k in d.files if not k.startswith("f_")}
        feat = {k[2:]: float(d[k]) for k in d.files if k.startswith("f_")}
    return {"geo": geo, "feat": feat}


# ---------------------------------------------------------------- geometric profile
def reliable_fits(geo: dict, h: float | None = None):
    """Heights, diameters and weights of stem fits that agree with their neighbours.

    With the tree height h, fits wider than MAX_D_OVER_H * h are dropped as not a stem.
    """
    ok = geo["ok"].copy()
    if h is not None:
        ok &= 2 * np.nan_to_num(geo["r_raw"], nan=0.0) <= MAX_D_OVER_H * h
    z, d = geo["z"][ok], 2 * geo["r_raw"][ok]
    if len(z) < 3:
        return z, d, np.ones(len(z))
    w = geo["cover"][ok] * np.minimum(geo["n_in"][ok], 300.0) / 300.0
    keep = np.ones(len(z), bool)
    for i in range(len(z)):
        med = np.median(d[np.abs(z - z[i]) <= 1.5])
        if abs(d[i] - med) > 0.03 + 0.15 * med:
            keep[i] = False
    return z[keep], d[keep], np.maximum(w[keep], 1e-3)


def smooth_fits(z, d, w, bw: float = 0.6):
    """Local linear Gaussian smoothing of the fits, evaluated at the fit heights."""
    out = np.empty(len(z))
    for i in range(len(z)):
        k = np.sqrt(w * np.exp(-0.5 * ((z - z[i]) / bw) ** 2))
        a = np.column_stack([np.ones(len(z)), z - z[i]]) * k[:, None]
        sol, *_ = np.linalg.lstsq(a, d * k, rcond=None)
        out[i] = sol[0]
    return out


def fit_taper(z, s, w, h: float, b0: float, lam: float = 0.5, top_frac: float = 0.97):
    """Fit D = a (1 - z/H)^b through smoothed fits, with a ridge pull of b toward b0."""
    m = z < top_frac * h
    if m.sum() == 0:
        return float(np.median(s)), b0
    u, y = 1.0 - z[m] / h, np.log(np.maximum(s[m], 1e-3))
    ww = np.sqrt(w[m] / w[m].mean())
    a = np.vstack([np.column_stack([np.ones(m.sum()), np.log(u)]) * ww[:, None],
                   [0.0, np.sqrt(lam)]])
    rhs = np.r_[y * ww, np.sqrt(lam) * b0]
    sol, *_ = np.linalg.lstsq(a, rhs, rcond=None)
    return float(np.exp(sol[0])), float(np.clip(sol[1], 0.2, 3.0))


def taper_curve(zz, a: float, b: float, h: float):
    return a * np.maximum(1.0 - np.asarray(zz, float) / h, 1e-3) ** b


def build_profile(geo: dict, h: float, grid, b0: float, mode: str = "gt",
                  anchor: float | None = None):
    """Profile on grid from the reliable fits, or None when there are too few.

    mode g: smoothed fits, held constant beyond the first and last fit.
    mode gt: plus the fitted taper curve, scaled to meet the fits, above and below them.
    anchor (metres, mode gt): above the last fit the taper is scaled to the weighted mean of
    smoothed fit over taper curve on the last reliable segment (fits within anchor metres of the
    last one) instead of the last smoothed fit alone.
    Returns (diameters, info). info holds the fits and the taper for the feature builder.
    """
    z, d, w = reliable_fits(geo, h)
    if len(z) < MIN_FITS:
        return None
    s = smooth_fits(z, d, w)
    a, b = fit_taper(z, s, w, h, b0)
    out = np.interp(grid, z, s)
    lo, hi = z[0], z[-1]
    if mode == "gt":
        below, above = grid < lo, grid > hi
        out[below] = s[0] * taper_curve(grid[below], a, b, h) / taper_curve(lo, a, b, h)
        scale = s[-1] / taper_curve(hi, a, b, h)
        if anchor:
            seg = z >= hi - anchor
            scale = float(np.average(s[seg] / taper_curve(z[seg], a, b, h), weights=w[seg]))
        out[above] = scale * taper_curve(grid[above], a, b, h)
    return np.maximum(out, D_FLOOR), {"z": z, "d": d, "s": s, "w": w, "a": a, "b": b,
                                      "lo": lo, "hi": hi}


# ---------------------------------------------------------------- features for the models
def point_features(info: dict, td: dict, grid, d_geo, source: str) -> pd.DataFrame:
    """Features of each height for the learned correction."""
    h = td["feat"]["H"]
    z = info["z"]
    near = np.abs(grid[:, None] - z[None, :])
    resid = info["d"] - info["s"]
    loc_rms = np.array([np.std(resid[np.abs(z - g) <= 1.5]) if np.sum(np.abs(z - g) <= 1.5) >= 3
                        else np.nan for g in grid])
    d13 = max(float(np.interp(1.3, grid, d_geo)), 0.03)
    n_slice = np.interp(grid, td["geo"]["z"], td["geo"]["n_slice"].astype(float))
    return pd.DataFrame({
        "d_geo": d_geo, "d_taper": taper_curve(grid, info["a"], info["b"], h),
        "dist_fit": near.min(axis=1), "n_fit_1m": (near <= 1.0).sum(axis=1),
        "loc_rms": loc_rms, "in_visible": ((grid >= info["lo"]) & (grid <= info["hi"])).astype(int),
        "vis_top_rel": info["hi"] / h, "vis_lo": info["lo"], "taper_b": info["b"],
        "u": grid / h, "z": grid, "H": h, "d13": d13, "src": SRC_CODE[source],
        "dens_per_m": td["feat"]["dens_per_m"], "n_slice": n_slice,
        "d_over_d13": d_geo / d13,
    })


def hidden_features(td: dict, grid, d_triv) -> pd.DataFrame:
    """Features for a stem that cannot be seen: height, relative height and crown numbers."""
    f = td["feat"]
    h = f["H"]
    cols = {"u": grid / h, "z": grid, "H": h, "d_triv": d_triv, "crown_base": f["crown_base"],
            "crown_base_rel": f["crown_base"] / h, "top_share": f["top_share"]}
    for u in CROWN_U:
        cols[f"w95_{int(u * 100)}"] = f[f"w95_{int(u * 100)}"]
    if "w4_low" in f:
        cols["w4_low"] = f["w4_low"]
    return pd.DataFrame(cols)


LGB_PARAMS = {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 8, "min_child_samples": 30,
              "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 5.0,
              "random_state": 0, "n_jobs": 2, "deterministic": True, "force_row_wise": True,
              "verbose": -1}


def _lgb(params=None):
    return lgb.LGBMRegressor(**{**LGB_PARAMS, **(params or {})})


DISAGREE = 0.08  # median relative gap between correction and fits at 0.3 to 0.7 H (train 0.03)


# ---------------------------------------------------------------- hidden stems: shape times scale
U_SHAPE = np.linspace(0.0, 1.0, 101)
D13_FEATURES = ("H", "w95_50", "w95_70", "w95_90")


def d13_of(ref: pd.DataFrame) -> float:
    """Reference diameter at 1.3 m (the lowest reference when the stem starts higher)."""
    r = ref.sort_values("Z")
    return float(np.interp(1.3, r["Z"].to_numpy(), r["D"].to_numpy()))


def shape_curve(tree_ids, heights: dict, stem_ref: pd.DataFrame, min_trees: int = 5,
                top_ratio: float = 0.0) -> np.ndarray:
    """Median of D(u * H) / D13 over trees, on U_SHAPE. Beyond the relative height that at least
    min_trees trees reach, the curve runs linearly to top_ratio at the tree top; below the lowest
    covered height it holds its first value."""
    rows = []
    for t in tree_ids:
        r = stem_ref[stem_ref.TreeID == t].sort_values("Z")
        if len(r) < 3:
            continue
        u = r["Z"].to_numpy() / heights[t]
        rows.append(np.interp(U_SHAPE, u, r["D"].to_numpy() / d13_of(r), left=np.nan,
                              right=np.nan))
    m = np.array(rows)
    n = (~np.isnan(m)).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(m, axis=0)
    ok = n >= min(min_trees, len(rows))
    first, last = np.flatnonzero(ok)[0], np.flatnonzero(ok)[-1]
    out = np.interp(U_SHAPE, U_SHAPE[ok], med[ok])
    out[:first] = med[first]
    if last < len(U_SHAPE) - 1:
        out[last:] = np.linspace(med[last], top_ratio, len(U_SHAPE) - last)
    return out


class D13Model:
    """Scale of a hidden stem. kind ratio: median D13 / H times H. linear: least squares on H.
    ridge: ridge regression on H and crown widths. Predictions are clipped to the clip quantiles of
    D13 / H seen in training, times the tree height."""

    def __init__(self, kind: str = "linear", clip=(0.05, 0.95), alpha: float = 1.0,
                 features=D13_FEATURES):
        self.kind, self.clip, self.alpha, self.features = kind, clip, alpha, tuple(features)

    def _x(self, feats):
        x = np.array([[f[k] for k in self.features] for f in feats], float)
        return x[:, :1] if self.kind == "linear" else x

    def fit(self, feats, d13):
        d13 = np.asarray(d13, float)
        h = np.array([f["H"] for f in feats], float)
        ratio = d13 / h
        self.r_med = float(np.median(ratio))
        self.r_lo, self.r_hi = (float(np.quantile(ratio, q)) for q in self.clip)
        if self.kind != "ratio":
            x = self._x(feats)
            self.mu, self.sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0) + 1e-9
            xs = np.nan_to_num((x - self.mu) / self.sd)
            a = np.c_[xs, np.ones(len(xs))]
            pen = (self.alpha if self.kind == "ridge" else 0.0) * np.eye(a.shape[1])
            pen[-1, -1] = 0.0
            self.coef = np.linalg.solve(a.T @ a + pen, a.T @ d13)
        return self

    def predict(self, feat: dict) -> float:
        h = feat["H"]
        if self.kind == "ratio":
            d = self.r_med * h
        else:
            xs = np.nan_to_num((self._x([feat]) - self.mu) / self.sd)
            d = float((np.c_[xs, np.ones(1)] @ self.coef)[0])
        return float(np.clip(d, self.r_lo * h, self.r_hi * h))


def shape_profile(grid, height: float, d13: float, curve) -> np.ndarray:
    """Profile of a hidden stem: scale times the relative shape, never below the floor."""
    return np.maximum(d13 * np.interp(np.asarray(grid) / height, U_SHAPE, curve), D_FLOOR)


def guard_profile(d_geo, d_corr, grid, info: dict, height: float, rng: dict):
    """Keep the learned correction only where it is safe. Returns (profile, flags, use_geometry).

    use_geometry is False when the geometric diameter itself is implausible (D/H above 1.2 times
    the training maximum); the caller then uses the height based profile. Otherwise the tree falls
    back to geometry plus taper when it is outside the training range (height, geometric D at
    1.3 m) or when the correction departs from the fits at 0.3 to 0.7 H by more than DISAGREE (median
    relative gap). Else the ratio of corrected to geometric profile is clipped to the training
    range (ratio_lo, ratio_hi), up to the highest relative height that training labels reach.
    """
    flags = []
    d13 = float(np.interp(1.3, grid, d_geo))
    if d13 / height > 1.2 * rng["dh_max"]:
        return np.maximum(d_geo, D_FLOOR), ["geometric D/H above the training range"], False
    if not rng["h_min"] * 0.9 <= height <= rng["h_max"] * 1.1:
        flags.append("height outside training range")
    if not rng["d13_min"] * 0.8 <= d13 <= rng["d13_max"] * 1.2:
        flags.append("geometric D at 1.3 m outside training range")
    low = (info["z"] >= 0.3 * height) & (info["z"] < 0.7 * height)
    if low.sum() >= 3:
        rel = np.abs(np.interp(info["z"][low], grid, d_corr) - info["s"][low]) / info["s"][low]
        if np.median(rel) > DISAGREE:
            flags.append("correction departs from the fits")
    if flags:
        return np.maximum(d_geo, D_FLOOR), flags, True
    ratio = d_corr / np.maximum(d_geo, D_FLOOR)
    inside = grid / height <= rng["u_max"]
    ratio[inside] = np.clip(ratio[inside], rng["ratio_lo"], rng["ratio_hi"])
    return np.maximum(d_geo * ratio, D_FLOOR), flags, True


class StemModel:
    """Stem profile from geometry plus the trivial whorls.

    stage: g, gt or gtc (gtc adds the learned correction).
    correction: resid (predict D minus the geometric estimate) or ratio (predict D / D at 1.3 m).
    hidden: trivial, lgbm (a small model for trees whose stem cannot be seen) or shape (a relative
            taper shape times a D at 1.3 m predicted from height and crown widths, see hidden_cfg:
            shape_from fise, no or all; d13 ratio, linear or ridge; clip quantiles).
    guard: fall back to geometry plus taper outside the training range (see guard_profile).
    clip: training range for the correction ratio, q01 (1 to 99 percent), minmax or none.
    guard_sources: sources the guard applies to (all when None).
    crown: axis (crown widths from the stem axis, as cached in tree_data) or centroid (for NO
           trees the widths of crown_data, from the xy centroid of the crown points).
    stem_width: for NO trees add w4_low of crown_data (the width of the stem class points on the
           lower stem) to the hidden stem features and to the D13 features of the shape model.
    radius: track (the circle fit radius of the tracker) or a variant of pcw.inner (fit, q10 to
           q50, dw) in its place for FI and SE trees; ramp (a quantile that falls with height) or
           blend (tracked radius and q30 weighted by slice coverage and relative height), both
           fitted on the training trees (pcw.stemcand); switch (q30 below a relative height, the
           tracked radius above, radius_cfg {"s": height}); joint or joint_raw (pcw.jointstem: the
           joint stack fit radius shrunk toward the taper, or not shrunk) for FI trees and q30 for SE
           trees.
    radius_cfg: keyword arguments of the pcw.stemcand radius class.
    anchor: metres of the last reliable segment that sets the scale of the taper above the last fit
           (None: the last smoothed fit alone).
    """

    def __init__(self, stage="gtc", correction="resid", hidden="trivial", cache_dir=None,
                 params=None, hidden_params=None, guard=False, clip="q01", guard_sources=None,
                 hidden_cfg=None, crown="axis", stem_width=False, radius="track", anchor=None,
                 radius_cfg=None):
        self.stage, self.correction, self.hidden = stage, correction, hidden
        self.cache_dir, self.params, self.hidden_params = cache_dir, params, hidden_params
        self.guard, self.clip = guard, clip
        self.guard_sources = set(guard_sources) if guard_sources else None
        self.hidden_cfg = {"shape_from": "fise", "d13": "linear", "clip": (0.05, 0.95),
                           **(hidden_cfg or {})}
        if crown not in ("axis", "centroid"):
            raise ValueError(f"unknown crown {crown}")
        self.crown, self.stem_width = crown, stem_width
        from pcw import inner, stemcand
        if radius not in ("track", *inner.VARIANTS, *stemcand.RADIUS, *JOINT):
            raise ValueError(f"unknown radius {radius}")
        self.radius, self.anchor, self.radius_fit = radius, anchor, None
        self.radius_cfg = dict(radius_cfg or {})
        self.fallbacks = 0
        self.flags = {}

    def _td_dir(self):
        return dataversion.resolve(self.cache_dir, "stem")

    def _td(self, tid):
        td = tree_data(tid, cache_dir=self.cache_dir)
        if self.radius != "track" and io.source_from_name(tid) != "NO":
            from pcw import inner, jointstem, stemcand
            data = inner.inner_data(tid, cache_dir=self.cache_dir)
            if self.radius in JOINT:
                if io.source_from_name(tid) == "FI":
                    td["geo"] = inner.use(td["geo"], jointstem.joint_data(tid, cache_dir=self.cache_dir),
                                          self.radius)
                else:
                    td["geo"] = inner.use(td["geo"], data, "q30")
            elif self.radius in stemcand.RADIUS:
                td["inner"] = data
                if self.radius_fit is not None:
                    td["geo"] = self.radius_fit.geo(td["geo"], data, td["feat"]["H"])
            else:
                td["geo"] = inner.use(td["geo"], data, self.radius)
        if (self.crown == "centroid" or self.stem_width) and io.source_from_name(tid) == "NO":
            c = crown_data(tid, cache_dir=self.cache_dir)
            keep = [k for k in c if k.startswith("w95_")] if self.crown == "centroid" else []
            td["feat"] = {**td["feat"], **{k: c[k] for k in keep}}
            if self.stem_width:
                td["feat"]["w4_low"] = c["w4_low"]
        return td

    def fit(self, trees, stem, branch):
        self.trivial = baselines.TrivialBaseline().fit(trees, stem, branch)
        h = dict(zip(trees.TreeID, trees.height))
        src = dict(zip(trees.TreeID, trees.source))
        self.data = {t: self._td(t) for t in trees.TreeID}
        from pcw import stemcand
        if self.radius in stemcand.RADIUS:  # fitted on the training trees, then applied to them
            fi_se = [t for t in trees.TreeID if src[t] != "NO"]
            self.radius_fit = stemcand.RADIUS[self.radius](**self.radius_cfg).fit(
                [(self.data[t]["geo"], self.data[t]["inner"], h[t], stem[stem.TreeID == t])
                 for t in fi_se])
            for t in fi_se:
                self.data[t]["geo"] = self.radius_fit.geo(self.data[t]["geo"],
                                                          self.data[t]["inner"], h[t])
        # taper exponent prior from long visible stems of the training trees
        bs = []
        for t in trees.TreeID:
            if src[t] == "NO":
                continue
            z, d, w = reliable_fits(self.data[t]["geo"], h[t])
            if len(z) >= MIN_FITS and z[-1] - z[0] >= 8.0:
                s = smooth_fits(z, d, w)
                bs.append(fit_taper(z, s, w, h[t], 1.0, lam=0.0)[1])
        self.b0 = float(np.median(bs)) if bs else 1.0
        mode = "g" if self.stage == "g" else "gt"
        rows, hid = [], []
        span = {}  # training ranges per source for the guard
        for t in trees.TreeID:
            ref = stem[stem.TreeID == t]
            z = ref["Z"].to_numpy()
            if src[t] == "NO":
                if self.hidden == "lgbm":
                    d_triv = np.interp(z, *self.trivial.predict("NO", h[t])[1:])
                    x = hidden_features(self.data[t], z, d_triv)
                    hid.append((x, ref["D"].to_numpy() - d_triv))
                continue
            prof = build_profile(self.data[t]["geo"], h[t], z, self.b0, mode, self.anchor)
            if prof is None or self.stage != "gtc":
                continue
            d_geo, info = prof
            x = point_features(info, self.data[t], z, d_geo, src[t])
            r = span.setdefault(src[t], {"h": [], "d13": [], "ratio": [], "dh": [], "u": []})
            r["h"].append(h[t])
            r["dh"].append(float(x["d13"].iloc[0]) / h[t])
            r["u"].append(float(z.max() / h[t]))
            r["d13"].append(float(x["d13"].iloc[0]))
            r["ratio"].extend(ref["D"].to_numpy() / np.maximum(d_geo, D_FLOOR))
            y = ref["D"].to_numpy() - d_geo if self.correction == "resid" \
                else ref["D"].to_numpy() / x["d13"].to_numpy()
            rows.append((x, y))
        q = {"q01": (0.01, 0.99), "minmax": (0.0, 1.0)}.get(self.clip)
        self.ranges = {s: {"h_min": min(r["h"]), "h_max": max(r["h"]), "d13_min": min(r["d13"]),
                           "d13_max": max(r["d13"]),
                           "ratio_lo": float(np.quantile(r["ratio"], q[0])) if q else -np.inf,
                           "ratio_hi": float(np.quantile(r["ratio"], q[1])) if q else np.inf,
                           "dh_max": max(max(v["dh"]) for v in span.values()),
                           "u_max": max(r["u"])}
                       for s, r in span.items()}  # D/H bound pooled over FI and SE (both TLS)
        self.shape = None
        if self.hidden == "shape":
            hc = self.hidden_cfg
            pick = {"fise": lambda s: s != "NO", "no": lambda s: s == "NO",
                    "all": lambda s: True}[hc["shape_from"]]
            ids = [t for t in trees.TreeID if pick(src[t])]
            self.shape = shape_curve(ids or list(trees.TreeID), h, stem)
            no = [t for t in trees.TreeID if src[t] == "NO"]
            feats = D13_FEATURES + (("w4_low",) if self.stem_width else ())
            self.d13 = D13Model(hc["d13"], tuple(hc["clip"]), hc.get("alpha", 1.0), feats).fit(
                [self.data[t]["feat"] for t in no], [d13_of(stem[stem.TreeID == t]) for t in no])
        self.corr = self.hid = None
        if rows:
            self.corr = _lgb(self.params).fit(pd.concat([r[0] for r in rows]),
                                              np.concatenate([r[1] for r in rows]))
        if hid:
            self.hid = _lgb(self.hidden_params).fit(pd.concat([r[0] for r in hid]),
                                                    np.concatenate([r[1] for r in hid]))
        return self

    def no_shape(self, grid, height: float, d13: float) -> np.ndarray:
        """Hidden stem profile from the scale d13: the learned relative shape (hidden_cfg taper
        learned), the taperNOR spruce taper (nor; bark True for over bark, anchor to pass through
        d13 at 1.3 m) or blend_w times the learned plus the rest times taperNOR (blend)."""
        hc = self.hidden_cfg
        mode = hc.get("taper", "learned")
        learned = shape_profile(grid, height, d13, self.shape)
        if mode == "learned":
            return learned
        from pcw import taper
        nor = np.maximum(taper.nor_profile(grid, height, d13, hc.get("bark", True),
                                           hc.get("anchor", False)), D_FLOOR)
        if mode == "nor":
            return nor
        if mode == "blend":
            w = float(hc.get("blend_w", 0.5))
            return np.maximum(w * learned + (1 - w) * nor, D_FLOOR)
        raise ValueError(f"unknown taper {mode}")

    def predict(self, source, height, tree_id=None):
        wz, grid, d_triv = self.trivial.predict(source, height)
        td = self._td(tree_id)
        if source == "NO" and self.shape is not None:
            return wz, grid, self.no_shape(grid, height, self.d13.predict(td["feat"]))
        if source == "NO":
            if self.hid is None:
                return wz, grid, d_triv
            x = hidden_features(td, grid, d_triv)
            return wz, grid, np.maximum(d_triv + self.hid.predict(x), D_FLOOR)
        prof = build_profile(td["geo"], height, grid, self.b0, "g" if self.stage == "g" else "gt",
                             self.anchor)
        if prof is None:
            self.fallbacks += 1
            return wz, grid, d_triv
        d_geo, info = prof
        if self.stage != "gtc" or self.corr is None:
            return wz, grid, d_geo
        x = point_features(info, td, grid, d_geo, source)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            yhat = self.corr.predict(x)
        d = d_geo + yhat if self.correction == "resid" else yhat * x["d13"].to_numpy()
        d = np.maximum(d, D_FLOOR)
        guarded = self.guard_sources is None or source in self.guard_sources
        if self.guard and guarded and source in self.ranges:
            out, flags, use_geo = guard_profile(d_geo, d, grid, info, height,
                                                self.ranges[source])
            if not use_geo:
                out = d_triv
            self.flags[tree_id] = {"source": source, "height": height,
                                   "d13_geo": float(np.interp(1.3, grid, d_geo)),
                                   "d13_corr": float(np.interp(1.3, grid, d)),
                                   "ratio_min": float(np.min(d / np.maximum(d_geo, D_FLOOR))),
                                   "ratio_max": float(np.max(d / np.maximum(d_geo, D_FLOOR))),
                                   "reasons": "; ".join(flags)}
            return wz, grid, out
        return wz, grid, d


def official_profile(grid, d, height):
    """Resample a dense profile to the official grid."""
    og = scoring.official_grid(height)
    return og, np.interp(og, grid, d)
