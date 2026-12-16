"""Tooth level model for the airborne source (NO): which comb teeth sit on a whorl.

The whole centimetre comb (pcw.decode.comb_cm) puts a tooth every 10 to 12 cm; labels are about 30
cm apart, so most teeth are false positives. A tooth classifier keeps the likely ones.

Profiles. Per tree, the points around the crown axis (the median of the class 4 points within half
a metre of height, the centroid of all points there when class 4 has none; interpolated over
height) are binned per centimetre of height into radial bins RADIAL beyond the axis and three
groups (all points, class 5, class 6), plus azimuth sectors in three radial bands, the first
returns and the intensity of the crown points. Cached per tree.

Tooth features, at a tooth on centimetre row c: the counts of every group and radial bin in 5 cm
bands at height lags -1.2 m to +0.3 m (LAGS, a branch droops, so the lower side matters), each
divided by the local point density at that height (all points within 3 m, over one metre); the
sorted azimuth sector shares in the three radial bands over the window from 25 cm below to 5 cm
above the tooth; the first return share and the mean intensity of the crown points in that window;
the relative height, the height below the top and the log of the window point count.

Decoding. A calibrated probability of hitting a label (isotonic, on out of sample scores of the
training trees) and the rule that adding a prediction with hit probability p raises the expected F1
exactly when p > F / 2, F the F1 reached: F* is found by iterating F -> the F1 of the training trees
when every tooth with p > F / 2 is kept.
"""
from __future__ import annotations

import laspy
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from pcw import dataversion, io, scoring
from pcw.scoring import within

VERSION = "2"  # 2: axis knots at their window centres (1 put them 12.5 cm high), lean stored
VERSIONS = ("1", "2")
RADIAL = (0.0, 0.15, 0.45, 1.2, 3.0)  # m beyond the crown axis
N_R = len(RADIAL) - 1
GROUPS = ("all", "c5", "c6")
SECTORS = 12
SEC_BANDS = (0.0, 0.15, 0.45, 1.5)
LAG_STEP = 5  # cm
LAGS = np.arange(-24, 7) * LAG_STEP  # -120 cm to +30 cm
WIN = (-25, 5)  # cm, window of the sector shares and scalars
DENS_HALF = 50  # cm, half width of the local density window
AXIS_HALF = 0.5  # m
HEAT_HALF = 5.5  # cm, a tooth reads the heat within this distance
PARAMS = {"n_estimators": 250, "learning_rate": 0.04, "num_leaves": 15, "min_child_samples": 40,
          "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.3, "reg_lambda": 5.0,
          "random_state": 0, "n_jobs": 4, "deterministic": True, "force_row_wise": True,
          "verbose": -1}


# ---------------------------------------------------------------- profiles
AXIS_STEP = 25  # cm between axis fits


def _knots(x, y, z, cls, rows: int) -> tuple:
    """Rows (cm) of the axis fits that have points, their x and y."""
    cs = np.arange(0, rows, AXIS_STEP)
    ax, ay, ok = np.full(len(cs), np.nan), np.full(len(cs), np.nan), np.zeros(len(cs), bool)
    stem = cls == 4
    for i, c in enumerate(cs):
        lo, hi = (c * 0.01 - AXIS_HALF, c * 0.01 + AXIS_HALF)
        m = stem & (z >= lo) & (z < hi)
        if m.sum() < 20:
            m = (z >= lo) & (z < hi)
        if m.sum() >= 5:
            ax[i], ay[i], ok[i] = np.median(x[m]), np.median(y[m]), True
    return cs[ok], ax[ok], ay[ok]


def axis_knots(x, y, z, cls, rows: int) -> tuple:
    """Axis fits every AXIS_STEP cm: heights (m) of the knots, their x and y. A knot at row c is
    the median of the class 4 points within AXIS_HALF of the height c cm (all points when there
    are fewer than 20 class 4 points), so it belongs at c cm: the centre of its window."""
    cs, ax, ay = _knots(x, y, z, cls, rows)
    return cs * 0.01, ax, ay


def crown_axis(x, y, z, cls, rows: int, version: str = VERSION) -> tuple:
    """Axis position per centimetre row, (rows,) x and y: the knots of axis_knots, linear in
    between (constant beyond the end knots); the cloud median when no knot has points.
    version "1" places each knot AXIS_STEP / 2 above its window centre, as the profiles of
    version 1 did (the NO rows of the entry are decoded from those)."""
    zc = (np.arange(rows) + 0.5) * 0.01
    cs, ax, ay = _knots(x, y, z, cls, rows)
    if not len(cs):
        return np.full(rows, float(np.median(x))), np.full(rows, float(np.median(y)))
    kz = (cs + AXIS_STEP / 2) * 0.01 if version == "1" else cs * 0.01
    return np.interp(zc, kz, ax), np.interp(zc, kz, ay)


def lean(x, y, z, cls, rows: int) -> float:
    """Lean of the crown axis, metres of horizontal shift per metre of height: the slope of a
    straight line through the axis knots (least squares in x and in y). nan under 3 knots."""
    kz, ax, ay = axis_knots(x, y, z, cls, rows)
    if len(kz) < 3:
        return float("nan")
    return float(np.hypot(np.polyfit(kz, ax, 1)[0], np.polyfit(kz, ay, 1)[0]))


def profiles(x, y, z, cls, rn, inten, version: str = VERSION) -> dict:
    """Per centimetre profiles of one cloud (arrays over its points); version "1" as cached for
    the entry (axis knots 12.5 cm high, no lean)."""
    rows = int(np.ceil(z.max() * 100)) + 1
    ci = np.clip((z * 100).astype(int), 0, rows - 1)
    ax, ay = crown_axis(x, y, z, cls, rows, version)
    dx, dy = x - ax[ci], y - ay[ci]
    r = np.hypot(dx, dy)
    rb = np.searchsorted(RADIAL, r, side="right") - 1
    ok = (rb >= 0) & (rb < N_R)
    cnt = np.zeros((rows, len(GROUPS), N_R), np.int32)
    for g, sel in enumerate((np.ones(len(z), bool), cls == 5, cls == 6)):
        m = ok & sel
        np.add.at(cnt, (ci[m], g, rb[m]), 1)
    sb = np.searchsorted(SEC_BANDS, r, side="right") - 1
    ok2 = (sb >= 0) & (sb < len(SEC_BANDS) - 1)
    sec = np.clip(((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * SECTORS).astype(int), 0,
                  SECTORS - 1)
    sh = np.zeros((rows, len(SEC_BANDS) - 1, SECTORS), np.int32)
    np.add.at(sh, (ci[ok2], sb[ok2], sec[ok2]), 1)
    crown = ok & (r >= RADIAL[1])
    first = np.zeros(rows, np.int32)
    np.add.at(first, ci[crown & (rn == 1)], 1)
    ncrown = np.zeros(rows, np.int32)
    np.add.at(ncrown, ci[crown], 1)
    isum = np.zeros(rows)
    np.add.at(isum, ci[crown], inten[crown].astype(float))
    out = {"cnt": cnt, "sec": sh, "first": first, "ncrown": ncrown, "isum": isum,
           "height": np.float64(z.max())}
    if version != "1":
        out["lean"] = np.float64(lean(x, y, z, cls, rows))
    return out


def _file(tid: str, cache_dir=None, version: str = VERSION):
    return dataversion.resolve(cache_dir, "notooth") / f"{tid}_t{version}.npz"


def cache_profiles(tid: str, path, cache_dir=None, version: str = VERSION) -> bool:
    """Write the profiles (of version) of one cloud when missing. True when written."""
    if version not in VERSIONS:
        raise ValueError(f"unknown profile version {version}")
    f = _file(tid, cache_dir, version)
    if f.exists():
        return False
    las = laspy.read(path)
    p = profiles(np.asarray(las.x, float), np.asarray(las.y, float), np.asarray(las.z, float),
                 np.asarray(las.classification), np.asarray(las.return_number),
                 np.asarray(las.intensity), version)
    io.savez_atomic(f, compressed=True, **p)
    return True


def load_profiles(tid: str, cache_dir=None, version: str = VERSION) -> dict:
    """The cached profiles of a tree; version: an older profile version still on disk (the
    comparison of profile versions reads version 1)."""
    f = _file(tid, cache_dir, version)
    if not f.exists():
        raise FileNotFoundError(f"no cached tooth profiles for tree {tid}")
    with np.load(f, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


# ---------------------------------------------------------------- features
def _cum(a):
    """Cumulative sums along rows with a leading zero row."""
    return np.concatenate([np.zeros((1,) + a.shape[1:], a.dtype), np.cumsum(a, axis=0)])


def _window(cs, lo, hi):
    """Sum over rows lo..hi (inclusive, clipped to the tree) from cumulative sums cs; lo, hi arrays."""
    n = len(cs) - 1
    return cs[np.clip(hi + 1, 0, n)] - cs[np.clip(lo, 0, n)]


def column_names() -> list:
    names = [f"cnt_{g}_r{b}_lag{lag}" for g in GROUPS for b in range(N_R) for lag in LAGS]
    names += [f"sec_b{b}_s{k}" for b in range(len(SEC_BANDS) - 1) for k in range(SECTORS)]
    return names + ["first_share", "intensity", "u", "to_top", "log_win"]


def tooth_features(prof: dict, teeth) -> pd.DataFrame:
    """Features of teeth (heights, whole centimetres) of one tree, one row per tooth."""
    c = np.rint(np.asarray(teeth, float) * 100).astype(int)
    cnt = prof["cnt"].astype(float)
    rows = len(cnt)
    h = float(prof["height"])
    tot = cnt[:, 0, :].sum(axis=1)  # all groups, all radial bins within 3 m
    dens = _window(_cum(tot), np.arange(rows) - DENS_HALF, np.arange(rows) + DENS_HALF) \
        / (2 * DENS_HALF + 1) + 1.0
    cs, cd = _cum(cnt.reshape(rows, -1)), _cum(dens)
    cols = []
    for lag in LAGS:
        i = c + lag
        w = _window(cs, i - 2, i + 2)  # a 5 cm band centred on the lag height
        d = _window(cd, i - 2, i + 2) / 5.0
        with np.errstate(invalid="ignore", divide="ignore"):
            v = w / d[:, None]
        v[(i < 0) | (i >= rows)] = np.nan
        cols.append(v.reshape(len(c), len(GROUPS), N_R))
    arr = np.stack(cols, axis=-1)  # tooth, group, radial bin, lag
    feats = arr.reshape(len(c), -1)
    sh = _window(_cum(prof["sec"].astype(float).reshape(rows, -1)), c + WIN[0], c + WIN[1])
    sh = sh.reshape(len(c), len(SEC_BANDS) - 1, SECTORS)
    tot_b = sh.sum(axis=2, keepdims=True)
    shares = -np.sort(-(sh / np.maximum(tot_b, 1.0)), axis=2)
    shares[tot_b[:, :, 0] < 5] = np.nan
    nc = _window(_cum(prof["ncrown"].astype(float)), c + WIN[0], c + WIN[1])
    fr = _window(_cum(prof["first"].astype(float)), c + WIN[0], c + WIN[1])
    isum = _window(_cum(prof["isum"]), c + WIN[0], c + WIN[1])
    scal = np.column_stack([np.where(nc >= 5, fr / np.maximum(nc, 1.0), np.nan),
                            np.where(nc >= 5, isum / np.maximum(nc, 1.0), np.nan),
                            c * 0.01 / h, h - c * 0.01, np.log1p(sh.sum(axis=(1, 2)))])
    return pd.DataFrame(np.hstack([feats, shares.reshape(len(c), -1), scal]),
                        columns=column_names())


# ---------------------------------------------------------------- labels, scores, decoding
def hits(teeth, labels) -> tuple:
    """Per tooth: 1 when the official one to one matching pairs it with a label, 0 when not, and
    a flag for the teeth the scorer ignores (above the top label by more than the tolerance)."""
    z = np.asarray(teeth, float)
    lab = np.sort(np.asarray(labels, float))
    scored = within(z - lab.max(), scoring.TOL) if len(lab) else np.ones(len(z), bool)
    y = np.zeros(len(z))
    zi = np.flatnonzero(scored)
    if len(zi) and len(lab):
        d = np.abs(z[zi, None] - lab[None, :])
        i, j = linear_sum_assignment(np.where(within(d, scoring.TOL), d, 1e9))
        y[zi[i[within(d[i, j], scoring.TOL)]]] = 1.0
    return y, scored


def heat_score(heat, teeth, half: float = HEAT_HALF) -> np.ndarray:
    """Per tooth the largest heat within half cm: rows whose centre lies that close."""
    heat = np.asarray(heat, float)
    c = np.rint(np.asarray(teeth, float) * 100).astype(int)
    below, above = int(np.floor(half + 0.5 + 1e-9)), int(np.floor(half - 0.5 + 1e-9))
    # rows i with |i + 0.5 - c| <= half: c - below .. c + above, clipped to the array; a window
    # wholly outside it scores 0
    if len(c) == 0:
        return np.empty(0)
    k = below + above
    pad = np.r_[np.full(k, -np.inf), heat, np.full(k, -np.inf)]
    win = np.lib.stride_tricks.sliding_window_view(pad, k + 1).max(axis=1)  # win[c + above]
    j = np.clip(c + above, 0, len(win) - 1)
    inside = (c + above >= 0) & (c - below < len(heat))
    return np.where(inside, win[j], 0.0)


def auc(y, score) -> float:
    """Share of (hit, miss) tooth pairs where the hit scores higher (ties count half)."""
    from scipy.stats import rankdata
    y, score = np.asarray(y, bool), np.asarray(score, float)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def calibrate(raw, y):
    """Isotonic map from a raw tooth score to the probability of hitting a label."""
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    return iso.fit(np.asarray(raw, float), np.asarray(y, float))


def f_star_info(trees: list, f0: float, iters: int = 20) -> dict:
    """Fixed point of F -> mean F1 of the trees keeping every tooth with probability above F / 2.
    trees: list of (teeth, calibrated probability, labels). Returns fstar, thr (F* / 2 at a fixed
    point), converged, cycled and the number of steps. Guard: the map is a step function
    and can cycle (F_a -> F_b -> F_a) or run out of steps; then the visited threshold whose mean F1
    is highest is returned (thr = F_in / 2 of that step, fstar = the F1 it reached), the lowest
    such threshold on ties, so the result does not depend on where the iteration stopped."""
    f = float(f0)
    seen = []  # (F in, F out)
    for _ in range(iters):
        new = float(np.mean([scoring.tree_f1(z[p > f / 2], lab) for z, p, lab in trees]))
        seen.append((f, new))
        if abs(new - f) < 1e-6:
            return {"fstar": new, "thr": new / 2, "converged": True, "cycled": False,
                    "steps": len(seen)}
        cycled = any(abs(new - a) < 1e-12 for a, _ in seen)
        f = new
        if cycled:
            break
    else:
        cycled = False
    best = max(seen, key=lambda r: (r[1], -r[0]))
    return {"fstar": best[1], "thr": best[0] / 2, "converged": False, "cycled": bool(cycled),
            "steps": len(seen)}


def f_star(trees: list, f0: float, iters: int = 20) -> tuple:
    """(F*, keep threshold) of f_star_info."""
    r = f_star_info(trees, f0, iters)
    return r["fstar"], r["thr"]


THR_GRID = np.round(np.arange(0.02, 0.60, 0.02), 3)


def tune_threshold(trees: list, grid=THR_GRID) -> float:
    """Probability threshold with the best mean F1 on the trees (a tuned alternative to F* / 2)."""
    best, top = float(grid[0]), -1.0
    for t in grid:
        f = float(np.mean([scoring.tree_f1(z[p > t], lab) for z, p, lab in trees]))
        if f > top:
            best, top = float(t), f
    return best


def fit_classifier(x: pd.DataFrame, y) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(**PARAMS).fit(x, y)
