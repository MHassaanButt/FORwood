"""NO decoders on the cached context_matched tooth probabilities (Task 42 part B).

The shipped decoder keeps the comb_cm teeth whose context probability p is above F* / 2. Two
alternatives, both fitted on the training trees of a fold only:

B1, locally varying centres. A tooth at c (whole cm) matches a whole centimetre label at c - 5 to
c + 5. Its probability is spread over those 11 positions, uniformly or in proportion to the matched
1 cm heat there (tooth_mass); a prediction at x then carries the mass in its own 11 cm (window_mass).
K centres at least GAP cm apart that carry the most mass are chosen by dynamic programming
(schedule: cardinality constrained interval scheduling), K the shipped count of the tree, so the
comparison is at equal prediction counts.

B2, endpoint rules. From the training trees of the fold: the first label relative to the start line
of the comb (r1 = L1 - start(h)) and the distance from the apex to the last label (dtop = h - Ln).
A tooth at z gets pb = P(L1 <= z + 5 cm) and pt = P(Ln >= z - 5 cm), the share of training trees
(leave the tree out for training teeth). A logistic map of (logit p, log pb, log pt) fitted on the
scored training teeth gives q = P(hit | scored). Adding a tooth that is scored raises the expected
F1 exactly when q > F / 2; a top tooth above the last label + 5 cm is ignored (free), a bottom tooth
always counts, so on both ends the expected incremental F1 has the sign of q - F / 2. At each end
(the teeth below the second lowest kept tooth, the teeth above the second highest) every comb tooth
is kept when q > F* / 2 (additions and deletions); then the end tooth is moved by up to 5 cm to the
position with the highest q of the heat mass (shifts), at least GAP cm from its neighbour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HALF = 5  # cm: a whole centimetre prediction at c matches labels c - 5 .. c + 5
GAP = 11  # cm between chosen centres: their 11 cm windows do not overlap
EPS = 1e-3


def heat_at(heat, pos) -> np.ndarray:
    """Heat at whole centimetre positions: row i covers [i, i + 1) cm, so a label at c cm sits on
    the edge of rows c - 1 and c; their mean (clipped to the array, 0 outside)."""
    heat = np.clip(np.asarray(heat, float), 0.0, None)
    pos = np.asarray(pos, int)
    n = len(heat)

    def g(i):
        return np.where((i >= 0) & (i < n), heat[np.clip(i, 0, max(n - 1, 0))], 0.0) if n else \
            np.zeros(len(i))

    return 0.5 * (g(pos - 1) + g(pos))


def tooth_mass(z, p, rows: int, heat=None, half: int = HALF) -> np.ndarray:
    """Hit mass on the whole centimetre positions 0 .. rows - 1: each tooth's p spread over its
    2 half + 1 positions, uniformly (heat None) or in proportion to the heat there (uniformly when
    the heat is 0 over the whole window). Positions outside the tree are dropped with their share."""
    m = np.zeros(rows)
    c = np.rint(np.asarray(z, float) * 100).astype(int)
    off = np.arange(-half, half + 1)
    for ci, pi in zip(c, np.asarray(p, float)):
        pos = ci + off
        w = np.ones(len(pos)) if heat is None else heat_at(heat, pos)
        if w.sum() <= 0:
            w = np.ones(len(pos))
        w = w / w.sum()
        ok = (pos >= 0) & (pos < rows)
        np.add.at(m, pos[ok], pi * w[ok])
    return m


def window_mass(m, half: int = HALF) -> np.ndarray:
    """Mass a prediction at each position collects: the sum over its own 2 half + 1 positions."""
    cs = np.r_[0.0, np.cumsum(m)]
    n = len(m)
    i = np.arange(n)
    return cs[np.clip(i + half + 1, 0, n)] - cs[np.clip(i - half, 0, n)]


def schedule(w, k: int, gap: int = GAP) -> np.ndarray:
    """Positions of k centres, pairwise at least gap apart, with the largest total w (dynamic
    programming over positions; ties take the higher position). k is cut to the most that fit."""
    w = np.asarray(w, float)
    n = len(w)
    if n == 0 or k <= 0:
        return np.empty(0, int)
    k = min(k, (n - 1) // gap + 1)
    idx = np.arange(n)
    f_prev = np.zeros(n)  # best with j - 1 centres, all at or below x
    args = []
    for j in range(1, k + 1):
        if j == 1:
            prev = np.zeros(n)
        else:
            prev = np.r_[np.full(min(gap, n), -np.inf), f_prev[:max(n - gap, 0)]]
        cand = prev + w
        f = np.maximum.accumulate(cand)
        args.append(np.maximum.accumulate(np.where(cand == f, idx, 0)))
        f_prev = f
    out = []
    x = n - 1
    for j in range(k, 0, -1):
        c = int(args[j - 1][x])
        out.append(c)
        x = c - gap
    return np.array(sorted(out), int)


def b1_centres(z, p, keep, h: float, heat=None, gap: int = GAP) -> np.ndarray:
    """B1 predictions of one tree (metres): as many centres as the shipped decoder keeps."""
    rows = int(np.floor(h * 100 + 1e-6)) + 1
    w = window_mass(tooth_mass(z, p, rows, heat))
    return schedule(w, int(np.sum(keep)), gap) / 100.0


# ---------------------------------------------------------------- B2 endpoint rules
def end_samples(trees: list, start) -> dict:
    """trees: (TreeID, height, labels). Per tree r1 = lowest label - start(height) and dtop =
    height - top label (trees without labels are left out)."""
    out = {}
    for t, h, lab in trees:
        if len(lab):
            out[t] = (float(np.min(lab) - start(h)), float(h - np.max(lab)))
    return out


def end_probs(z, h: float, start_h: float, samples: dict, leave=None, tol: float = 0.05) -> tuple:
    """pb = share of trees with L1 <= z + tol, pt = share with Ln >= z - tol (heights h of the tree
    and its start line start_h; leave: a TreeID to leave out)."""
    s = [v for t, v in samples.items() if t != leave]
    r1 = np.array([a for a, _ in s])
    dt = np.array([b for _, b in s])
    z = np.asarray(z, float)
    pb = (r1[None, :] <= (z - start_h + tol + 1e-9)[:, None]).mean(axis=1)
    pt = (dt[None, :] <= (h - z + tol + 1e-9)[:, None]).mean(axis=1)
    return pb, pt


def _x(p, pb, pt) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.column_stack([np.log(p / (1 - p)), np.log(np.asarray(pb, float) + EPS),
                            np.log(np.asarray(pt, float) + EPS)])


def fit_end_map(p, pb, pt, y):
    """Logistic map (logit p, log pb, log pt) -> P(hit | scored), on scored training teeth."""
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1.0, max_iter=1000).fit(_x(p, pb, pt), np.asarray(y, int))


def end_q(model, p, pb, pt) -> np.ndarray:
    return model.predict_proba(_x(p, pb, pt))[:, 1]


def end_zones(z, keep) -> tuple:
    """Masks of the bottom zone (teeth below the second lowest kept tooth) and the top zone (above
    the second highest kept tooth). With fewer than two kept teeth every tooth is in both."""
    z = np.asarray(z, float)
    k = np.flatnonzero(keep)
    if len(k) < 2:
        return np.ones(len(z), bool), np.ones(len(z), bool)
    return z < z[k[1]], z > z[k[-2]]


def b2_decode(z, p, keep, thr: float, q, qshift=None, gap: int = GAP) -> np.ndarray:
    """B2 predictions of one tree (metres). q: endpoint probability of every comb tooth; qshift:
    function(position cm) -> endpoint probability at any whole centimetre (None: no shifts)."""
    z = np.asarray(z, float)
    keep = np.asarray(keep, bool).copy()
    bot, top = end_zones(z, keep)
    zone = bot | top
    keep[zone] = np.asarray(q)[zone] > thr
    c = np.sort(np.rint(z[keep] * 100).astype(int))
    if qshift is None or len(c) == 0:
        return c / 100.0
    for end in (0, len(c) - 1):
        lo = c[end - 1] + gap if end > 0 else -10**9
        hi = c[end + 1] - gap if end < len(c) - 1 else 10**9
        cand = np.arange(c[end] - HALF, c[end] + HALF + 1)
        cand = cand[(cand >= max(lo, 0)) & (cand <= hi)]
        if len(cand):
            v = qshift(cand)
            best = cand[np.argmax(v)]
            if v.max() > qshift(np.array([c[end]]))[0] + 1e-12:
                c[end] = best
        if len(c) == 1:
            break
    return np.sort(c) / 100.0


def rule(rows: pd.DataFrame, base: str, cand: str, min_gain: float = 0.005,
         drop_gain: float = 0.005) -> dict:
    """The part B rule: per tree F1 averaged over repeats, gain at least min_gain, 80 percent of plot
    resamples, the gain without the most favourable plot at least drop_gain, and a positive gain in
    every repeat."""
    from pcw import scoring
    a = rows[rows.decoder == base].groupby("TreeID").f1.mean()
    b = rows[rows.decoder == cand].groupby("TreeID").f1.mean().loc[a.index]
    plots = rows.drop_duplicates("TreeID").set_index("TreeID")["plot"].loc[a.index]
    r = scoring.paired_group_test(pd.DataFrame({"group": plots, "base": a, "cand": b}), min_gain)
    per = (rows[rows.decoder == cand].groupby("repeat").f1.mean()
           - rows[rows.decoder == base].groupby("repeat").f1.mean())
    r["per_repeat"] = per.to_dict()
    r["pass_repeats"] = bool((per > 0).all())
    r["pass_drop"] = r["drop_gain"] >= drop_gain - 1e-12
    r["pass"] = bool(r["pass_gain"] and r["pass_share"] and r["pass_drop"] and r["pass_repeats"])
    return r
