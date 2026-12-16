"""Scoring: the local scorers, the official v2 rule, the test weighted stem score and the paired
decision rules.

Local scorers. Whorls: optimal one to one matching. Stem: pooled RMSE, MAE, bias.

Official rule. The official v2 scorer as written in the evaluation rules, and the comb baseline for Skill.

Whorls: one to one matching within 5 cm, maximum pairs then minimum total error. Predictions more than
5 cm above a tree's highest reference whorl are ignored; predictions below the lowest reference whorl
count (as false positives). Per tree F1, mean per source. A missing tree scores F1 = 0.
Skill per source = (mean F1 - comb F1) / (1 - comb F1); overall Skill = mean over FI, NO and SE.
The comb: evenly spaced whorls from a fixed start height to the tree top, start and spacing per source.
Stem: RMSE pooled over the evaluation heights 0.6, 1.3, 2, 3 m and every whole metre after, within each
tree's reference range. The prediction is interpolated linearly inside its own range and not extended:
a height it does not cover counts as D = 0. A missing tree counts as D = 0 everywhere.

Readings of the rule summary (to confirm against the full text): the tree top is the cloud height; the
reference D at an evaluation height is interpolated linearly from the reference rows.

The 5 cm boundary. The organisers count a prediction exactly 5 cm from a reference as a match. "Within 5 cm"
is therefore within(abs(prediction - reference), 0.05) = distance <= 0.05 + 1e-9 (within), so a pair
whose decimal distance is exactly 5 cm (whole centimetre labels, as for NO, against whole centimetre teeth)
counts whichever way the last float bit falls. A prediction is above the top label when prediction - top
label is not within the tolerance. Every comparison of a distance with a tolerance (the scorer, the tuners,
the top cut, the comb tuner) uses that function. TOL itself stays 0.05 (COMB_SPACING and START_GRID).
Before 2026-11-20 the comparison was the plain float one (about 40 percent of such pairs counted).

Stem score. Local stem score that copies the official rule, weighted to the test set.

Errors per tree come from stem_errors: evaluation heights 0.6, 1.3, 2, 3 m and every
whole metre within the tree's reference range, the reference interpolated linearly, the prediction
interpolated linearly inside its own range and not extended (a height it does not cover counts as
D = 0). The score is the RMSE pooled over all evaluation heights of all trees.

Test weighting: the training trees of each source are weighted so that they stand for that source's
test trees, in number and in height. A tree's weight is the ratio of the test to the train density
of tree height in its source (Gaussian kernels of width BW), scaled so the weights of a source sum to
its number of test trees (FI 45, NO 7, SE 12). The test heights come from the cloud headers. Each
evaluation height of a tree carries the tree's weight, so a tall tree counts with all its heights,
as on the test.

Paired rules. paired_group_test: a candidate against the base on the same held out trees, the mean
per tree gain (optionally weighted), the share of resamples that favour the candidate and the gain
left after removing the most favourable group. SE trees carry the test site mix (SITE_MIX).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

_BIG = 1e3
SLACK = 1e-9


def within(d, tol):
    """Distances d (floats) that count as within tol: d <= tol + SLACK. A pair exactly tol apart in
    decimal (a whole centimetre prediction 5 cm from a whole centimetre label) counts whichever way
    the last bit of the float difference falls. Every comparison of a distance with a matching
    tolerance (the scorer, the tuners, the top cut) goes through this one function."""
    return np.asarray(d) <= tol + SLACK


def match_whorls(pred, true, tol: float, method: str = "optimal"):
    """One to one matching within tol. Returns signed errors (pred minus true).

    optimal: most matches, then least total error. greedy_distance: closest pairs first.
    greedy_order: predictions in the given order each take the nearest free label.
    """
    pred, true = np.asarray(pred, float), np.sort(np.asarray(true, float))
    if method not in ("optimal", "greedy_distance", "greedy_order"):
        raise ValueError(f"unknown matching method {method}")
    if len(pred) == 0 or len(true) == 0:
        return np.empty(0)
    diff = pred[:, None] - true[None, :]
    if method == "optimal":
        cost = np.where(within(np.abs(diff), tol), np.abs(diff), _BIG)
        i, j = linear_sum_assignment(cost)
        ok = cost[i, j] < _BIG
        return diff[i[ok], j[ok]]
    used_p, used_t, out = set(), set(), []
    if method == "greedy_distance":
        ii, jj = np.nonzero(within(np.abs(diff), tol))
        for k in np.argsort(np.abs(diff[ii, jj]), kind="stable"):
            if ii[k] not in used_p and jj[k] not in used_t:
                used_p.add(ii[k])
                used_t.add(jj[k])
                out.append(diff[ii[k], jj[k]])
    else:
        for i in range(len(pred)):
            free = [j for j in range(len(true)) if j not in used_t and within(abs(diff[i, j]), tol)]
            if free:
                j = min(free, key=lambda j: abs(diff[i, j]))
                used_t.add(j)
                out.append(diff[i, j])
    return np.array(out)


def whorl_counts(pred, true, tol: float, method: str = "optimal") -> dict:
    err = match_whorls(pred, true, tol, method)
    tp = len(err)
    return {
        "tp": tp, "fp": len(pred) - tp, "fn": len(true) - tp,
        "sum_abs": float(np.abs(err).sum()), "sum_sq": float((err**2).sum()),
        "sum_err": float(err.sum()),
    }


def whorl_scores(counts: pd.DataFrame, w=None) -> dict:
    """Pooled precision, recall, F1 and matched errors from per tree counts.

    w gives an optional weight per row (for the test mix).
    """
    w = np.ones(len(counts)) if w is None else np.asarray(w, float)
    s = {k: float((counts[k].to_numpy() * w).sum())
         for k in ("tp", "fp", "fn", "sum_abs", "sum_sq", "sum_err")}
    p = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 0.0
    r = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    n = s["tp"]
    return {
        "precision": p, "recall": r, "f1": f1,
        "match_mae": s["sum_abs"] / n if n else np.nan,
        "match_rmse": float(np.sqrt(s["sum_sq"] / n)) if n else np.nan,
        "match_bias": s["sum_err"] / n if n else np.nan,
    }


def whorl_scores_per_tree(counts: pd.DataFrame, w=None) -> dict:
    """Mean over trees of per tree precision, recall and F1 (the official whorl metric).

    A tree with no true positive scores 0. Matched errors are the mean over trees that have at
    least one match of the per tree mean absolute error and RMSE. w weights the trees.
    """
    w = np.ones(len(counts)) if w is None else np.asarray(w, float)
    tp, fp, fn = (counts[k].to_numpy(float) for k in ("tp", "fp", "fn"))
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tp > 0, tp / (tp + fp), 0.0)
        r = np.where(tp > 0, tp / (tp + fn), 0.0)
        f1 = np.where(tp > 0, 2 * p * r / (p + r), 0.0)
        mae = counts["sum_abs"].to_numpy(float) / tp
        rmse = np.sqrt(counts["sum_sq"].to_numpy(float) / tp)
    has = tp > 0

    def wmean(v, m=None):
        m = np.ones(len(v), bool) if m is None else m
        return float(np.sum(v[m] * w[m]) / np.sum(w[m])) if np.sum(w[m]) > 0 else np.nan

    return {"precision": wmean(p), "recall": wmean(r), "f1": wmean(f1),
            "match_mae": wmean(mae, has), "match_rmse": wmean(rmse, has)}


def stem_counts(z, d, ref_z, ref_d) -> dict:
    """Interpolate the profile linearly at the reference heights and sum the errors."""
    err = np.interp(np.asarray(ref_z, float), np.asarray(z, float), np.asarray(d, float)) \
        - np.asarray(ref_d, float)
    return {"n": len(err), "sum_sq": float((err**2).sum()),
            "sum_abs": float(np.abs(err).sum()), "sum_err": float(err.sum())}


def stem_scores(counts: pd.DataFrame, w=None) -> dict:
    """Pooled RMSE, MAE and bias over all reference points, and the mean of per tree RMSE."""
    w = np.ones(len(counts)) if w is None else np.asarray(w, float)
    n = float((counts["n"].to_numpy() * w).sum())
    if n == 0:
        return {"rmse": np.nan, "mae": np.nan, "bias": np.nan, "rmse_tree": np.nan}
    g = {k: float((counts[k].to_numpy() * w).sum()) for k in ("sum_sq", "sum_abs", "sum_err")}
    has = counts["n"].to_numpy() > 0
    tree_rmse = np.sqrt(counts["sum_sq"].to_numpy(float)[has] / counts["n"].to_numpy(float)[has])
    return {"rmse": float(np.sqrt(g["sum_sq"] / n)), "mae": g["sum_abs"] / n,
            "bias": g["sum_err"] / n,
            "rmse_tree": float(np.sum(tree_rmse * w[has]) / np.sum(w[has]))}


def dense_grid(top: float, step: float = 0.1) -> np.ndarray:
    """0.0 up to top in steps; contains exactly 0.6, 1.3, 2.0 and every whole metre."""
    k = int(np.floor(top / step + 1e-9))
    return np.round(np.arange(k + 1) * step, 10)


def official_grid(top: float) -> np.ndarray:
    """0.0, then 0.6, 1.3, 2.0 and every whole metre up to the last whole metre below top."""
    g = [0.0, 0.6, 1.3, 2.0] + [float(m) for m in range(3, int(np.floor(top + 1e-9)) + 1)]
    return np.array([v for v in g if v <= top + 1e-9])


def classify_errors(pred, lab, tol: float = 0.05, outer: float = 0.10):
    """Type of every prediction and label.

    tp: matched within tol. near_miss: an unmatched prediction and label within outer of each
    other, paired one to one. duplicate: an unmatched prediction within outer of a matched label.
    far_fp: an unmatched prediction farther than outer from every label. crowded: an unmatched
    label whose nearby prediction is matched elsewhere. missed: no prediction within outer.
    """
    pred, lab = np.asarray(pred, float), np.asarray(lab, float)

    def pairs(a, b, r):
        if len(a) == 0 or len(b) == 0:
            return np.empty(0, int), np.empty(0, int)
        d = np.abs(a[:, None] - b[None, :])
        cost = np.where(within(d, r), d, _BIG)
        i, j = linear_sum_assignment(cost)
        ok = cost[i, j] < _BIG
        return i[ok], j[ok]

    kp = np.full(len(pred), "", object)
    kl = np.full(len(lab), "", object)
    i, j = pairs(pred, lab, tol)
    kp[i], kl[j] = "tp", "tp"
    up, ul = np.flatnonzero(kp == ""), np.flatnonzero(kl == "")
    i, j = pairs(pred[up], lab[ul], outer)
    kp[up[i]], kl[ul[j]] = "near_miss", "near_miss"
    for k in np.flatnonzero(kp == ""):
        kp[k] = "duplicate" if len(lab) and within(np.abs(lab - pred[k]).min(), outer) else "far_fp"
    for k in np.flatnonzero(kl == ""):
        kl[k] = "crowded" if len(pred) and within(np.abs(pred - lab[k]).min(), outer) else "missed"
    return kp, kl


def extend_above_top(z, d, height: float, extra: float = 0.5, step: float = 0.1,
                     floor: float = 0.005):
    """Carry a stem profile extra metres above the tree top with D tapering linearly to floor, so
    that every evaluation height the references can reach is covered."""
    z, d = np.asarray(z, float), np.asarray(d, float)
    add = np.round(np.arange(np.floor(height / step + 1e-9) + 1,
                             np.floor((height + extra) / step + 1e-9) + 1) * step, 10)
    add = add[add > z.max() + 1e-9]
    if len(add) == 0:
        return z, d
    d_top = float(d[np.argmax(z)])
    frac = (add - z.max()) / (add.max() - z.max())
    return np.r_[z, add], np.r_[d, np.maximum(d_top + (floor - d_top) * frac, floor)]


# ---------------------------------------------------------------- official v2 rule
TOL = 0.05
SOURCES = ("FI", "NO", "SE")
START_GRID = np.round(np.arange(0.0, 15.0001, 0.05), 4)
SPACING_GRID = np.round(np.arange(0.10, 1.0001, 0.01), 4)


# ---------------------------------------------------------------- whorls
def scored_predictions(pred, labels, tol: float = TOL):
    """Predictions that the scorer looks at: those not more than tol above the top label."""
    pred = np.asarray(pred, float)
    labels = np.asarray(labels, float)
    if len(labels) == 0:
        return pred
    return pred[within(pred - labels.max(), tol)]


def tree_f1(pred, labels, tol: float = TOL) -> float:
    """Official per tree F1. Missing predictions (None) score 0."""
    if pred is None:
        return 0.0
    labels = np.asarray(labels, float)
    c = whorl_counts(scored_predictions(pred, labels, tol), labels, tol)
    return 2 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"]) if c["tp"] else 0.0


def tree_f1_strict_below(pred, labels, tol: float = TOL) -> float:
    """Per tree F1 under the other reading of the bottom rule ("predictions below the lowest
    reference whorl count as false positives", even within tol of it): a prediction below the
    lowest label cannot match. Not the reading of tree_f1 (Task 42 part A); for reports only."""
    if pred is None:
        return 0.0
    pred, labels = np.asarray(pred, float), np.asarray(labels, float)
    if len(labels) == 0:
        return 0.0
    pred = scored_predictions(pred, labels, tol)
    below = pred < labels.min()
    c = whorl_counts(pred[~below], labels, tol)
    fp = c["fp"] + int(below.sum())
    return 2 * c["tp"] / (2 * c["tp"] + fp + c["fn"]) if c["tp"] else 0.0


def classify(pred, labels, tol: float = TOL, outer: float = 0.10):
    """Error type of every prediction and label under the official rule.

    Predictions more than tol above the top label are ignored. The rest are typed as in
    classify_errors, except that a far false positive below the lowest label is below.
    """
    pred, lab = np.asarray(pred, float), np.asarray(labels, float)
    keep = within(pred - lab.max(), tol) if len(lab) else np.ones(len(pred), bool)
    kp = np.full(len(pred), "ignored", object)
    kk, kl = classify_errors(pred[keep], lab, tol, outer)
    if len(lab):
        kk[(kk == "far_fp") & (pred[keep] < lab.min())] = "below"
    kp[keep] = kk
    return kp, kl


def pairs(pred, labels, tol: float = TOL, outer: float = 0.10):
    """Matched and near miss pairs under the official rule: indices into pred and labels and the
    kind (tp or near_miss) of each pair, as typed by classify."""
    pred, lab = np.asarray(pred, float), np.asarray(labels, float)
    kp, kl = classify(pred, lab, tol, outer)
    out = []
    for kind, r in (("tp", tol), ("near_miss", outer)):
        ip, il = np.flatnonzero(kp == kind), np.flatnonzero(kl == kind)
        if len(ip) and len(il):
            d = np.abs(pred[ip, None] - lab[None, il])
            i, j = linear_sum_assignment(np.where(within(d, r), d, 1e9))
            out += [(ip[a], il[b], kind) for a, b in zip(i, j) if within(d[a, b], r)]
    if not out:
        return np.empty(0, int), np.empty(0, int), np.empty(0, object)
    i, j, k = zip(*out)
    return np.array(i), np.array(j), np.array(k, object)


def comb(height: float, start: float, spacing: float) -> np.ndarray:
    """Evenly spaced whorls from start up to the tree top."""
    if start > height:
        return np.empty(0)
    return np.arange(start, height + 1e-9, spacing)


def comb_f1_grid(height: float, labels, starts=START_GRID, spacing: float = 0.3,
                 tol: float = TOL) -> np.ndarray:
    """F1 of the comb on one tree for every start, at one spacing: the same numbers as
    tree_f1(comb(height, start, spacing), labels, tol), vectorised over the starts.

    The teeth are the floats comb() makes (numpy fills a range as start + i * delta with delta =
    (start + spacing) - start) and a tooth matches a label by the same comparison as the scorer, so
    pairs at exactly tol fall the same way. Needs spacing >= 2 tol (up to rounding): a label then
    has at most the two teeth around it to match, and taking the labels in ascending order, each
    the lowest free tooth it can, gives the largest number of pairs.
    """
    lab = np.sort(np.asarray(labels, float))
    starts = np.asarray(starts, float)
    if spacing < 2 * tol - 1e-6:
        return np.array([tree_f1(comb(height, s, spacing), lab, tol) for s in starts])
    if len(lab) == 0:
        return np.zeros(len(starts))
    delta = (starts + spacing) - starts
    n_all = np.where(starts > height, 0,
                     np.maximum(np.ceil((height + 1e-9 - starts) / spacing), 0)).astype(int)
    # scored teeth: those not above the top label by more than tol (a count from the floats)
    n = np.clip(np.floor((lab[-1] + tol - starts) / spacing).astype(int) + 1, 0, n_all)
    for _ in range(2):
        n = np.where((n < n_all) & within(starts + n * delta - lab[-1], tol), n + 1, n)
        n = np.where((n > 0) & ~within(starts + (n - 1) * delta - lab[-1], tol), n - 1, n)
    k0 = np.floor((lab[None, :] - starts[:, None]) / spacing).astype(int)

    def valid(k):
        tooth = starts[:, None] + k * delta[:, None]
        return (k >= 0) & (k < n[:, None]) & within(np.abs(tooth - lab[None, :]), tol)

    v0, v1 = valid(k0), valid(k0 + 1)
    if spacing > 2 * tol + 1e-6:  # one tooth at most per label: count the teeth that have a label
        k = np.where(v0, k0, np.where(v1, k0 + 1, -1))
        before = np.maximum.accumulate(np.c_[np.full(len(starts), -1), k[:, :-1]], axis=1)
        tp = (k > before).sum(axis=1)
    else:
        last = np.full(len(starts), -1)
        tp = np.zeros(len(starts), int)
        for j in range(len(lab)):
            low = v0[:, j] & (k0[:, j] > last)
            high = ~low & v1[:, j] & (k0[:, j] + 1 > last)
            last = np.where(low, k0[:, j], np.where(high, k0[:, j] + 1, last))
            tp += low | high
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tp > 0, 2 * tp / (n + len(lab)), 0.0)


def tune_comb(heights, labels_list, starts=START_GRID, spacings=SPACING_GRID, tol=TOL):
    """Start and spacing that maximise the mean comb F1 over the given trees."""
    best = (-1.0, float(starts[0]), float(spacings[0]))
    for s in spacings:
        tot = np.zeros(len(starts))
        for h, lab in zip(heights, labels_list):
            tot += comb_f1_grid(h, lab, starts, s, tol)
        i = int(np.argmax(tot))
        if tot[i] / len(heights) > best[0]:
            best = (float(tot[i] / len(heights)), float(starts[i]), float(s))
    return {"f1": best[0], "start": best[1], "spacing": best[2]}


def skill(f1_model: float, f1_comb: float) -> float:
    """(model - comb) / (1 - comb). Undefined (NaN) when the comb is already perfect."""
    if 1.0 - f1_comb <= 1e-12:
        return float("nan")
    return (f1_model - f1_comb) / (1.0 - f1_comb)


# ---------------------------------------------------------------- stem
def eval_heights(z_lo: float, z_hi: float) -> np.ndarray:
    """0.6, 1.3, 2, 3 m and every whole metre after, inside [z_lo, z_hi]."""
    top = int(np.floor(z_hi + 1e-9))
    h = np.array([0.6, 1.3, 2.0] + [float(m) for m in range(3, max(top, 2) + 1)])
    return h[(h >= z_lo - 1e-9) & (h <= z_hi + 1e-9)]


def stem_errors(pred_z, pred_d, ref_z, ref_d) -> np.ndarray:
    """Prediction minus reference at the evaluation heights of one tree. pred_z None: missing."""
    ref_z, ref_d = np.asarray(ref_z, float), np.asarray(ref_d, float)
    o = np.argsort(ref_z)
    ref_z, ref_d = ref_z[o], ref_d[o]
    h = eval_heights(ref_z[0], ref_z[-1])
    r = np.interp(h, ref_z, ref_d)
    if pred_z is None or len(pred_z) == 0:
        return -r
    pz, pd_ = np.asarray(pred_z, float), np.asarray(pred_d, float)
    o = np.argsort(pz)
    pz, pd_ = pz[o], pd_[o]
    p = np.interp(h, pz, pd_)
    p[(h < pz[0] - 1e-9) | (h > pz[-1] + 1e-9)] = 0.0  # not extended
    return p - r


def stem_rmse(pred: dict, stem_ref: pd.DataFrame, tree_ids) -> float:
    """Pooled RMSE over all evaluation heights of all trees. pred maps TreeID to (z, d)."""
    errs = []
    for t in tree_ids:
        ref = stem_ref[stem_ref.TreeID == t]
        z, d = pred.get(t, (None, None))
        errs.append(stem_errors(z, d, ref["Z"], ref["D"]))
    e = np.concatenate(errs)
    return float(np.sqrt(np.mean(e**2)))


# ---------------------------------------------------------------- test weighted stem score
BW = 2.5  # metres, kernel width for the height densities
CLIP = (0.2, 5.0)  # bounds of the density ratio before scaling


def _density(h, at, bw=BW):
    h, at = np.asarray(h, float), np.asarray(at, float)
    return np.exp(-0.5 * ((at[:, None] - h[None, :]) / bw) ** 2).mean(axis=1)


def test_weights(trees: pd.DataFrame, test: pd.DataFrame, bw: float = BW) -> pd.Series:
    """Weight per training tree (TreeID index). trees and test: TreeID, source, height."""
    out = {}
    for s, g in trees.groupby("source"):
        th = test.height[test.source == s].to_numpy()
        if not len(th):
            out.update(dict.fromkeys(g.TreeID, 0.0))
            continue
        r = _density(th, g.height, bw) / np.maximum(_density(g.height, g.height, bw), 1e-12)
        r = np.clip(r, CLIP[0] * np.median(r), CLIP[1] * np.median(r))
        out.update(zip(g.TreeID, r * len(th) / r.sum()))
    return pd.Series(out, name="weight")


def tree_errors(pred_z, pred_d, ref: pd.DataFrame, serialized: bool = True) -> pd.DataFrame:
    """Evaluation heights and errors (prediction minus reference) of one tree. The profile is first
    passed through the stem file as the zip holds it (submit.serialized_stem: Z to 4 decimals, D to
    5); serialized False scores the profile as given (the rule before Task 39)."""
    from pcw import submit

    if serialized and pred_z is not None and len(pred_z):
        pred_z, pred_d = submit.serialized_stem({"t": (pred_z, pred_d)})["t"]
    ref = ref.sort_values("Z")
    z = eval_heights(ref.Z.iloc[0], ref.Z.iloc[-1])
    return pd.DataFrame({"z": z, "e": stem_errors(pred_z, pred_d, ref.Z, ref.D)})


def score(err: pd.DataFrame, weights: pd.Series | None = None) -> float:
    """Pooled RMSE of rows TreeID, e; each row weighted by its tree's weight (1 without weights)."""
    w = np.ones(len(err)) if weights is None else err.TreeID.map(weights).to_numpy(float)
    if np.isnan(w).any():
        raise ValueError("a tree has no weight")
    return float(np.sqrt(np.sum(w * err.e.to_numpy() ** 2) / np.sum(w)))


def score_by(err: pd.DataFrame, weights: pd.Series | None, by) -> pd.Series:
    """score per group of err (for example per repeat)."""
    return err.groupby(by).apply(lambda g: score(g, weights), include_groups=False)


class UpperBias:
    """Additive correction of D on the upper stem: piecewise linear in relative height z / H with
    zero at the first knot and nothing below it. Each knot value is the mean over trees of the
    tree's mean residual (reference minus prediction) near the knot, shrunk toward zero by the
    number of trees (n / (n + shrink))."""

    def __init__(self, knots=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0), shrink: float = 5.0):
        self.knots, self.shrink = np.asarray(knots, float), shrink
        self.values = np.zeros(len(self.knots))
        self.n = np.zeros(len(self.knots), int)

    def fit(self, rows: pd.DataFrame):
        """rows: TreeID, u (relative height), res (reference minus prediction)."""
        half = np.diff(self.knots).min() / 2
        for i, k in enumerate(self.knots[1:], 1):
            per_tree = rows[(rows.u >= k - half) & (rows.u < k + half)].groupby("TreeID").res.mean()
            n = len(per_tree)
            self.n[i] = n
            self.values[i] = float(per_tree.mean() * n / (n + self.shrink)) if n else 0.0
        return self

    def delta(self, u) -> np.ndarray:
        u = np.asarray(u, float)
        return np.where(u < self.knots[0], 0.0, np.interp(u, self.knots, self.values))

    def apply(self, z, d, height: float, floor: float = 0.005) -> np.ndarray:
        return np.maximum(np.asarray(d, float) + self.delta(np.asarray(z, float) / height), floor)


class BandBias:
    """Additive correction of D per source by height band: for each band of edges (in metres of z,
    or in z / H with by="u") the mean over trees of the tree's mean residual (reference minus
    prediction) in the band, shrunk toward zero by the number of trees (n / (n + shrink)). The
    correction runs linearly between band centres and is held beyond the outer centres."""

    def __init__(self, edges=tuple(range(0, 34, 2)), by: str = "z", shrink: float = 5.0):
        self.edges, self.by, self.shrink = np.asarray(edges, float), by, shrink
        self.centres = (self.edges[:-1] + self.edges[1:]) / 2
        self.values = {}

    def fit(self, rows: pd.DataFrame):
        """rows: TreeID, source, z, u, res (reference minus prediction)."""
        for s, g in rows.groupby("source"):
            band = pd.cut(g[self.by], self.edges, right=False, labels=False)
            v = np.zeros(len(self.centres))
            for b, gb in g.groupby(band):
                per_tree = gb.groupby("TreeID").res.mean()
                n = len(per_tree)
                v[int(b)] = float(per_tree.mean() * n / (n + self.shrink))
            self.values[s] = v
        return self

    def delta(self, source: str, z, height: float) -> np.ndarray:
        x = np.asarray(z, float) / (height if self.by == "u" else 1.0)
        v = self.values.get(source)
        return np.zeros(len(x)) if v is None else np.interp(x, self.centres, v)

    def apply(self, source: str, z, d, height: float, floor: float = 0.005) -> np.ndarray:
        return np.maximum(np.asarray(d, float) + self.delta(source, z, height), floor)


# ---------------------------------------------------------------- paired rules
SITE_MIX = {"edge": 4, "west": 4, "center": 2, "north": 2, "road": 0}  # SE test trees by site
N_BOOT = 4000
MIN_SHARE = 0.80


def site_of(tid: str) -> str:
    return str(tid).split("_")[0]


def mix_weights(tids, mix: dict = SITE_MIX) -> pd.Series:
    """Weight per tree so that each site carries its test count: mix[site] / trees of the site
    among tids. Sites outside the mix get 0. Returns weights summing to the mix total."""
    tids = list(dict.fromkeys(tids))
    n = pd.Series([site_of(t) for t in tids]).value_counts()
    return pd.Series([mix.get(site_of(t), 0) / n[site_of(t)] for t in tids], index=tids)


def paired_group_test(per_tree: pd.DataFrame, min_gain: float, n_boot: int = N_BOOT,
                      seed: int = 0, min_share: float = MIN_SHARE,
                      strata: bool = False) -> dict:
    """per_tree: one row per tree with group, base and cand (the tree's score averaged over
    repeats) and optionally weight. Gain = (weighted) mean over trees of cand - base. Resamples:
    the groups with replacement (strata false: the cluster bootstrap) or the trees with replacement
    inside each group (strata true: every group keeps its trees' weight); share = resamples with
    gain > 0. The drop test removes the group whose removal lowers the gain most. Rule: gain at
    least min_gain, share at least min_share and the gain after the drop at least min_gain."""
    d = per_tree.assign(diff=per_tree.cand - per_tree.base)
    w = d["weight"].to_numpy(float) if "weight" in d else np.ones(len(d))
    d = d.assign(wd=w * d["diff"].to_numpy(), w=w)
    g = d.groupby("group")[["wd", "w"]].sum()
    gain = float(d.wd.sum() / d.w.sum())
    rng = np.random.default_rng(seed)
    if not strata:
        idx = rng.integers(0, len(g), size=(n_boot, len(g)))
        boot = g["wd"].to_numpy()[idx].sum(axis=1) / g["w"].to_numpy()[idx].sum(axis=1)
    else:
        s, c = np.zeros(n_boot), np.zeros(n_boot)
        for _, x in d.groupby("group"):
            i = rng.integers(0, len(x), size=(n_boot, len(x)))
            s += x.wd.to_numpy()[i].sum(axis=1)
            c += x.w.to_numpy()[i].sum(axis=1)
        boot = s / np.where(c > 0, c, np.nan)
    drops = {p: float((d.wd.sum() - g.loc[p, "wd"]) / (d.w.sum() - g.loc[p, "w"]))
             for p in g.index if d.w.sum() - g.loc[p, "w"] > 0}
    worst = min(drops, key=drops.get)
    out = {"gain": gain, "boot_mean": float(np.nanmean(boot)), "boot_sd": float(np.nanstd(boot)),
           "share": float(np.mean(boot > 0)), "drop_gain": drops[worst], "drop_group": worst,
           "n_trees": len(d), "n_groups": len(g)}
    out["pass_gain"] = gain >= min_gain - 1e-12
    out["pass_share"] = out["share"] >= min_share
    out["pass_drop"] = drops[worst] >= min_gain - 1e-12
    out["pass"] = bool(out["pass_gain"] and out["pass_share"] and out["pass_drop"])
    return out
