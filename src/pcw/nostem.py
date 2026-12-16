"""Complete stem models for NO trees (hidden stems) and stem only submissions.

Candidates (fit_candidates, profile):
current  LightGBM on crown features trained on the v1 labels (stem_v4 as in full_safe)
a        the same model trained on the v2 labels (stem_v5)
b        NO taper shape times D at 1.3 m from a ridge on height and crown widths (stem_v6)
c        mean profile of a and b
d        b plus a top quarter taper correction (TopCorrection) fitted on inner out of fold residuals
         of b, the inner folds grouped by plot
current_centroid  current with the NO crown widths measured from the xy centroid of the crown points
         (pcw.stem.crown_data) instead of the stem axis (task 18b part B)
c4       b with centroid crown widths and the width of the stem class points on the lower stem
         (c4_model, task 19); a tree with fewer stem class points below 6 m than any training tree
         (or no measurable width) takes current_centroid instead
c4_offset  c4 plus one additive offset to D (fit_offset, task 21 part B and task 22): minus the test
         weighted mean error of c4 on the NO training trees, out of fold (3 inner folds grouped by
         plot)
replace_no_rows keeps every FI and SE row of a stem file and swaps in new NO rows.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from pcw import io, scoring
from pcw import stem as stem_mod

HIDDEN = {
    "current": ({"hidden": "lgbm"}, "v1"),
    "a": ({"hidden": "lgbm"}, "v2"),
    "b": ({"hidden": "shape", "hidden_cfg": {"shape_from": "no", "d13": "ridge", "alpha": 10.0}},
          "v2"),
    "current_centroid": ({"hidden": "lgbm", "crown": "centroid"}, "v1"),
    "c4_model": ({"hidden": "shape", "hidden_cfg": {"shape_from": "no", "d13": "ridge",
                                                    "alpha": 10.0},
                  "crown": "centroid", "stem_width": True}, "v2"),
}
CANDIDATES = ("current", "a", "b", "c", "d", "current_centroid", "c4", "c4_offset")
TOP_U0 = 0.75
TOP_KNOTS = np.array([0.75, 0.8125, 0.875, 0.9375, 1.0])
TOP_SHRINK = 5.0  # trees: a knot seen on n trees keeps n / (n + TOP_SHRINK) of its mean


class TopCorrection:
    """Additive correction of D above TOP_U0 of the tree height, piecewise linear in relative height
    with zero at TOP_U0. Each knot value is the mean over trees of the tree's mean residual
    (reference minus prediction) near the knot, shrunk toward zero by the number of trees."""

    def fit(self, rows: pd.DataFrame):
        """rows: TreeID, u (relative height), res (reference minus prediction)."""
        half = (TOP_KNOTS[1] - TOP_KNOTS[0]) / 2
        vals = [0.0]
        for k in TOP_KNOTS[1:]:
            near = rows[(rows.u >= k - half) & (rows.u < k + half)]
            per_tree = near.groupby("TreeID").res.mean()
            n = len(per_tree)
            vals.append(float(per_tree.mean() * n / (n + TOP_SHRINK)) if n else 0.0)
        self.values = np.array(vals)
        return self

    def delta(self, u) -> np.ndarray:
        u = np.asarray(u, float)
        return np.where(u < TOP_U0, 0.0, np.interp(u, TOP_KNOTS, self.values))

    def apply(self, z, d, height: float) -> np.ndarray:
        return np.maximum(np.asarray(d, float) + self.delta(np.asarray(z, float) / height),
                          stem_mod.D_FLOOR)


def _fit_hidden(name, trees, labels):
    kw, ver = HIDDEN[name]
    st, br = labels[ver]
    ids = set(trees.TreeID)
    return stem_mod.StemModel(stage="gt", **kw).fit(trees, st[st.TreeID.isin(ids)],
                                                    br[br.TreeID.isin(ids)])


def residual_rows(model, trees, stem_ref) -> pd.DataFrame:
    """Reference minus prediction of a fitted model at the evaluation heights of NO trees."""
    rows = []
    for t, h in zip(trees.TreeID, trees.height):
        ref = stem_ref[stem_ref.TreeID == t].sort_values("Z")
        _, z, d = model.predict("NO", h, tree_id=t)
        z, d = scoring.extend_above_top(z, d, h)
        e = scoring.stem_errors(z, d, ref.Z, ref.D)
        hz = scoring.eval_heights(ref.Z.iloc[0], ref.Z.iloc[-1])
        rows.append(pd.DataFrame({"TreeID": t, "u": hz / h, "res": -e}))
    return pd.concat(rows, ignore_index=True)


def fit_top_correction(trees, labels, n_inner: int = 3) -> TopCorrection:
    """TopCorrection for b from inner out of fold residuals of b on the NO trees given."""
    no = trees[trees.source == "NO"].reset_index(drop=True)
    groups = no.TreeID.map(io.group_of)
    k = min(n_inner, groups.nunique())
    parts = []
    for tr, te in GroupKFold(k).split(no, groups=groups):
        m = _fit_hidden("b", no.iloc[tr], labels)
        parts.append(residual_rows(m, no.iloc[te], labels["v2"][0]))
    return TopCorrection().fit(pd.concat(parts, ignore_index=True))


def n4_low(tree_id: str) -> float:
    """Stem class points below 6 m of a NO tree (from the cached crown data)."""
    return stem_mod.crown_data(tree_id)["n4_low"]


def c4_fallback(fitted: dict, tree_id: str) -> bool:
    """True when the c4 candidate cannot measure this tree: fewer stem class points below 6 m than
    the minimum of the training trees, or no width. A rule from the training trees only."""
    c = stem_mod.crown_data(tree_id)
    return bool(c["n4_low"] < fitted["c4_min_n4"] or not np.isfinite(c["w4_low"]))


def c4_fit(trees, labels) -> dict:
    """The c4 models (with the current_centroid fallback model) and the fallback threshold."""
    no = trees[trees.source == "NO"]
    return {"c4_model": _fit_hidden("c4_model", trees, labels),
            "current_centroid": _fit_hidden("current_centroid", trees, labels),
            "c4_min_n4": min(n4_low(t) for t in no.TreeID)}


def fit_offset(trees, labels, weights, n_inner: int = 3, serialized: bool = True) -> float:
    """One additive offset (m) for the c4 candidate: minus the weighted mean error of c4 at every
    evaluation height of the NO training trees, c4 refitted without the held out trees (inner folds
    grouped by plot) so the offset is out of sample. weights: tree weight by TreeID (test weights,
    pcw.scoring.test_weights); a tree's weight applies to all its evaluation heights. serialized
    False takes the errors of the unrounded profiles, as when stem_c6 (the entry's NO stems) was
    built; the offsets differ by about 1e-8 m."""
    no = trees[trees.source == "NO"].reset_index(drop=True)
    groups = no.TreeID.map(io.group_of)
    ref = labels["v2"][0]
    num = den = 0.0
    for _, va in GroupKFold(min(n_inner, groups.nunique())).split(no, groups=groups):
        held = set(no.TreeID.iloc[va])
        f = c4_fit(trees[~trees.TreeID.isin(held)], labels)
        for t, h in zip(no.TreeID.iloc[va], no.height.iloc[va]):
            z, d = profile(f, "c4", t, h)
            z, d = scoring.extend_above_top(z, d, h)
            e = scoring.tree_errors(z, d, ref[ref.TreeID == t], serialized)
            num += float(weights[t]) * float(e.e.sum())
            den += float(weights[t]) * len(e)
    return -num / den


def fit_candidates(trees, labels, weights=None, offset_folds: int = 3,
                   offset_serialized: bool = True) -> dict:
    """Fitted hidden stem models, the top correction, the c4 fallback threshold (the minimum count of
    stem class points below 6 m over the NO training trees) and, when tree weights are given, the
    c4 offset (offset_folds inner folds; offset_serialized: see fit_offset). labels maps v1 and v2
    to (stem, branch)."""
    out = {n: _fit_hidden(n, trees, labels) for n in HIDDEN}
    out["top"] = fit_top_correction(trees, labels)
    out["c4_min_n4"] = c4_fit(trees, labels)["c4_min_n4"]
    if weights is not None:
        out["c4_offset_b"] = fit_offset(trees, labels, weights, offset_folds, offset_serialized)
    return out


def profile(fitted: dict, name: str, tree_id: str, height: float):
    """Dense NO profile (z, d) of one candidate, before the extension above the top."""
    if name == "c4_offset":
        if "c4_offset_b" not in fitted:
            raise ValueError("c4_offset needs fit_candidates(..., weights)")
        z, d = profile(fitted, "c4", tree_id, height)
        return z, np.maximum(d + fitted["c4_offset_b"], stem_mod.D_FLOOR)
    if name == "c4":
        name = "current_centroid" if c4_fallback(fitted, tree_id) else "c4_model"
    if name in HIDDEN:
        _, z, d = fitted[name].predict("NO", height, tree_id=tree_id)
        return z, d
    _, z, db = fitted["b"].predict("NO", height, tree_id=tree_id)
    if name == "c":
        _, za, da = fitted["a"].predict("NO", height, tree_id=tree_id)
        return z, (np.interp(z, za, da) + db) / 2
    if name == "d":
        return z, fitted["top"].apply(z, db, height)
    raise ValueError(f"unknown candidate {name}")


def replace_no_rows(stem_file: pd.DataFrame, new_no: pd.DataFrame) -> pd.DataFrame:
    """The stem file with the rows of every NO tree replaced by new_no, in the original tree order.
    FI and SE rows are passed through untouched."""
    src = stem_file.TreeID.map(io.source_from_name)
    have = set(stem_file.TreeID[src == "NO"])
    if set(new_no.TreeID) != have:
        raise ValueError("new NO rows must cover exactly the NO trees of the stem file")
    parts = []
    for t in pd.unique(stem_file.TreeID):
        parts.append(new_no[new_no.TreeID == t] if t in have else stem_file[stem_file.TreeID == t])
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- Task 42 part D: two mode oracle
def mode_basis(z, d_pred, h: float) -> np.ndarray:
    """Two per tree modes of a stem profile error at heights z (columns): scale (the predicted D)
    and lower against mid taper (the predicted D times +1 at the base, 0 at a quarter of the height
    and -1 from half the height up, linear in between)."""
    u = np.asarray(z, float) / h
    tilt = (0.25 - np.minimum(u, 0.5)) / 0.25
    d = np.asarray(d_pred, float)
    return np.column_stack([d, d * tilt])


def mode_oracle(rows: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Per tree and repeat: the SSE of the errors e (prediction minus reference, rows: repeat,
    TreeID, z, e, H) and the SSE left after the least squares projection on the two modes
    (mode_basis), with the fitted coefficients. ref: TreeID, Z, D (the reference profile)."""
    out = []
    refs = {t: g.sort_values("Z") for t, g in ref.groupby("TreeID")}
    for (r, t), g in rows.groupby(["repeat", "TreeID"]):
        z, e = g.z.to_numpy(float), g.e.to_numpy(float)
        rz = refs[t]
        d_pred = np.interp(z, rz.Z, rz.D) + e
        x = mode_basis(z, d_pred, float(g.H.iloc[0]))
        coef, *_ = np.linalg.lstsq(x, e, rcond=None)
        left = e - x @ coef
        out.append({"repeat": r, "TreeID": t, "n": len(e), "sse": float(e @ e),
                    "sse_left": float(left @ left), "scale": coef[0], "tilt": coef[1]})
    return pd.DataFrame(out)


MODE_SECTORS = 12
MODE_SLICES = np.arange(2.0, 10.0, 0.5)  # m, lower edges of the class 4 slices
MODE_Q = 0.9


def mode_features(x, y, z, cls) -> dict:
    """Tree features for the mode coefficients (one cloud):
    w4      class 4 width over 2 to 10 m: per 0.5 m slice and pair of opposing sectors (12 sectors
            about the slice's class 4 median) the sum of the two sectors' radial MODE_Q quantiles;
            the median over slices and pairs (m)
    w4_sd   its spread: the interquartile range over slices and pairs (m)
    lcb     live crown base over the tree height: the lowest 0.5 m slice whose crown point count
            (classes 5 and 6) reaches 20 percent of the busiest slice
    env     envelope slope: least squares slope of the crown radius (MODE_Q quantile of the crown
            points about the class 4 axis, 1 m slices from the crown base to the top) against the
            depth below the top (m of radius per m)"""
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    cls = np.asarray(cls)
    h = float(z.max())
    stem = cls == 4
    widths = []
    for lo in MODE_SLICES:
        m = stem & (z >= lo) & (z < lo + 0.5)
        if m.sum() < 12:
            continue
        cx, cy = np.median(x[m]), np.median(y[m])
        dx, dy = x[m] - cx, y[m] - cy
        r = np.hypot(dx, dy)
        sec = np.clip(((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * MODE_SECTORS).astype(int), 0,
                      MODE_SECTORS - 1)
        q = np.array([np.quantile(r[sec == s], MODE_Q) if np.sum(sec == s) >= 2 else np.nan
                      for s in range(MODE_SECTORS)])
        half = MODE_SECTORS // 2
        widths += [q[s] + q[s + half] for s in range(half) if np.isfinite(q[s] + q[s + half])]
    widths = np.array(widths)
    crown = (cls == 5) | (cls == 6)
    edges = np.arange(0.0, h + 0.5, 0.5)
    cnt = np.histogram(z[crown], bins=edges)[0]
    lcb = float(edges[np.argmax(cnt >= 0.2 * cnt.max())]) if cnt.max() > 0 else np.nan
    env = np.nan
    if np.isfinite(lcb):
        kz, ax, ay = _axis(x, y, z, stem)
        depth, rad = [], []
        for lo in np.arange(lcb, h - 0.5, 1.0):
            m = crown & (z >= lo) & (z < lo + 1.0)
            if m.sum() >= 20:
                cx, cy = np.interp(lo + 0.5, kz, ax), np.interp(lo + 0.5, kz, ay)
                rad.append(np.quantile(np.hypot(x[m] - cx, y[m] - cy), MODE_Q))
                depth.append(h - (lo + 0.5))
        if len(depth) >= 3:
            env = float(np.polyfit(depth, rad, 1)[0])
    return {"w4": float(np.median(widths)) if len(widths) else np.nan,
            "w4_sd": float(np.subtract(*np.quantile(widths, [0.75, 0.25]))) if len(widths) else np.nan,
            "lcb": lcb / h, "env": env}


def _axis(x, y, z, stem):
    """Class 4 medians per metre (all points where class 4 is thin): heights, x, y."""
    kz, ax, ay = [], [], []
    for lo in np.arange(0.0, z.max(), 1.0):
        m = stem & (z >= lo) & (z < lo + 1.0)
        if m.sum() < 5:
            m = (z >= lo) & (z < lo + 1.0)
        if m.sum() >= 5:
            kz.append(lo + 0.5)
            ax.append(np.median(x[m]))
            ay.append(np.median(y[m]))
    return np.array(kz), np.array(ax), np.array(ay)


def apply_modes(z, d, h: float, coef) -> np.ndarray:
    """D with the two mode error removed: d - mode_basis(z, d, h) @ coef."""
    return np.asarray(d, float) - mode_basis(z, d, h) @ np.asarray(coef, float)
