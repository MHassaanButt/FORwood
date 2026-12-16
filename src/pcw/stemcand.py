"""Stem candidates of Task 38 and the paired resampling rule that decides between them.

Radius candidates for the FI and SE stem model (both fitted on the training trees of a fold only):
  RampRadius   a quantile of the stem point distances that falls with height (A1). The levels at
               the four height bands are the ones whose raw radius has no bias against the label
               radius in the training trees, made non increasing; the radius of a slice is read
               between the q10 to q50 radii of pcw.inner at the level of its height.
  BlendRadius  tracked radius and q30 radius mixed with a weight that is linear in the slice
               coverage and the relative height (A2, with the segment anchored taper of
               pcw.stem.build_profile).
  SwitchRadius q30 radius below a relative height s, the tracked radius above (A5); choose_switch
               picks s on inner folds of the training trees.
NoJoint        the NO scale and one taper term fitted together against the scored profile (A4).
paired_test    the decision rule: resample groups within each source, recompute the pooled RMSE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from pcw import inner, io, scoring
from pcw import stem as stem_mod

LEVELS = np.array(inner.QUANTILES, float)  # 10 to 50
BANDS = ((0.0, 4.0), (6.0, 10.0), (10.0, 14.0), (16.0, 22.0))  # metres, A1
BAND_PRIOR = (50.0, 40.0, 30.0, 20.0)  # the nominal levels of the bands
LEVEL_GRID = np.arange(LEVELS[0], LEVELS[-1] + 0.5, 0.5)


def radius_at_level(data: dict, level) -> np.ndarray:
    """Radius of every slice at a quantile level (percent, per slice or one value): linear between
    the q10 to q50 radii of pcw.inner; NaN where the slice has none."""
    stack = np.vstack([np.asarray(data[f"q{q}"], float) for q in inner.QUANTILES])
    pos = np.clip((np.broadcast_to(np.asarray(level, float), stack.shape[1]) - LEVELS[0])
                  / (LEVELS[1] - LEVELS[0]), 0.0, len(LEVELS) - 1 - 1e-9)
    lo = np.floor(pos).astype(int)
    f = pos - lo
    cols = np.arange(stack.shape[1])
    return stack[lo, cols] * (1 - f) + stack[lo + 1, cols] * f


def label_radius(z, ref: pd.DataFrame) -> np.ndarray:
    """Half the reference D at heights z (linear), NaN outside the reference range."""
    r = ref.sort_values("Z")
    return np.interp(z, r.Z.to_numpy(), r.D.to_numpy() / 2, left=np.nan, right=np.nan)


def _slice_rows(items):
    """Per accepted slice with an inner radius: z, u, cover, tracked radius, q radii, label radius.
    items: (geo, inner data, tree height, reference rows)."""
    parts = []
    for geo, data, h, ref in items:
        y = label_radius(geo["z"], ref)
        ok = np.asarray(geo["ok"], bool) & np.isfinite(data["q30"]) & np.isfinite(y)
        if not ok.any():
            continue
        d = {"z": geo["z"][ok], "u": geo["z"][ok] / h, "cover": np.asarray(geo["cover"], float)[ok],
             "track": geo["r_raw"][ok], "y": y[ok]}
        for q in inner.QUANTILES:
            d[f"q{q}"] = np.asarray(data[f"q{q}"], float)[ok]
        parts.append(pd.DataFrame(d))
    return pd.concat(parts, ignore_index=True)


class RampRadius:
    """A quantile level that falls with height. fit finds, in each band of BANDS, the level whose
    mean radius equals the mean label radius (the raw bias is zero), keeps the levels non increasing
    with height and inside 10 to 50; the level of a slice is linear between the band centres."""

    def __init__(self):
        self.centres = np.array([(a + b) / 2 for a, b in BANDS])
        self.levels = np.array(BAND_PRIOR)

    def fit(self, items):
        rows = _slice_rows(items)
        lev = []
        for (lo, hi), prior in zip(BANDS, BAND_PRIOR):
            g = rows[(rows.z >= lo) & (rows.z < hi)]
            if len(g) < 50:
                lev.append(prior)
                continue
            bias = [float(np.mean(radius_at_level({f"q{q}": g[f"q{q}"].to_numpy()
                                                   for q in inner.QUANTILES}, L) - g.y.to_numpy()))
                    for L in LEVEL_GRID]
            lev.append(float(LEVEL_GRID[int(np.argmin(np.abs(bias)))]))
        self.levels = np.minimum.accumulate(np.array(lev))
        return self

    def level(self, z) -> np.ndarray:
        return np.interp(np.asarray(z, float), self.centres, self.levels)

    def geo(self, geo: dict, data: dict, h: float) -> dict:
        r = radius_at_level(data, self.level(geo["z"]))
        g = dict(geo)
        g["r_raw"] = r
        g["ok"] = np.asarray(geo["ok"], bool) & np.isfinite(r)
        return g

    def params(self) -> dict:
        return {f"level_{int(c)}m": float(v) for c, v in zip(self.centres, self.levels)}


class BlendRadius:
    """r = w * tracked + (1 - w) * q30 with w = clip(c0 + c1 * coverage + c2 * u, 0, 1), u the relative
    height. The coefficients are the least squares fit of (label - q30) on (tracked - q30) times
    (1, coverage, u) over the training slices that have a q30 radius."""

    def __init__(self):
        self.coef = np.zeros(3)

    def _w(self, cover, u):
        x = np.column_stack([np.ones(len(u)), np.nan_to_num(cover, nan=0.0), u])
        return np.clip(x @ self.coef, 0.0, 1.0)

    def fit(self, items):
        r = _slice_rows(items)
        delta = r.track.to_numpy() - r.q30.to_numpy()
        x = np.column_stack([delta, delta * r.cover.to_numpy(), delta * r.u.to_numpy()])
        self.coef = np.linalg.lstsq(x, r.y.to_numpy() - r.q30.to_numpy(), rcond=None)[0]
        return self

    def geo(self, geo: dict, data: dict, h: float) -> dict:
        q = np.asarray(data["q30"], float)
        w = self._w(np.asarray(geo["cover"], float), np.asarray(geo["z"], float) / h)
        r = w * np.asarray(geo["r_raw"], float) + (1 - w) * q
        g = dict(geo)
        g["r_raw"] = r
        g["ok"] = np.asarray(geo["ok"], bool) & np.isfinite(q) & np.isfinite(r)
        return g

    def params(self) -> dict:
        return {"w_const": float(self.coef[0]), "w_cover": float(self.coef[1]),
                "w_u": float(self.coef[2])}


class SwitchRadius:
    """q30 radius below the relative height s, the tracked radius at and above it (A5). s is fixed
    here; choose_switch picks it on inner folds of the training trees."""

    def __init__(self, s: float = 0.55):
        self.s = float(s)

    def fit(self, items):
        return self

    def geo(self, geo: dict, data: dict, h: float) -> dict:
        q = np.asarray(data["q30"], float)
        low = np.asarray(geo["z"], float) < self.s * h
        r = np.where(low, q, np.asarray(geo["r_raw"], float))
        g = dict(geo)
        g["r_raw"] = r
        g["ok"] = np.asarray(geo["ok"], bool) & np.isfinite(r)
        return g

    def params(self) -> dict:
        return {"switch": self.s}


RADIUS = {"ramp": RampRadius, "blend": BlendRadius, "switch": SwitchRadius}
SWITCH_GRID = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)


def choose_switch(trees, st1, br1, st2, weights, stem_kw: dict, seed: int, source: str = "FI",
                  grid=SWITCH_GRID, n_inner: int = 3, fit_predict=None):
    """The switch height of SwitchRadius with the lowest test weighted mean square error of the
    source's trees on n_inner inner folds of the training trees (the standard split, FI by tree, SE
    by site). The model is fitted on v1 labels (st1, br1) and scored on v2 labels (st2), as the
    outer CV does. Ties go to the lower height. Returns (s, {s: mse}).
    fit_predict(train, s) -> callable(tree_id, source, height) -> (z, d) replaces the stem model
    (tests)."""
    from pcw import cv, scoring

    def default(tr, s):
        ids = set(tr.TreeID)
        m = stem_mod.StemModel(**stem_kw, radius="switch", radius_cfg={"s": s}).fit(
            tr, st1[st1.TreeID.isin(ids)], br1[br1.TreeID.isin(ids)])
        return lambda t, src, h: m.predict(src, h, tree_id=t)[1:]

    fp = fit_predict or default
    fold = cv.folds_for(trees, {"split": "standard", "n_folds": n_inner, "fi_group": "tree"}, seed)
    sse = dict.fromkeys(grid, 0.0)
    wn = dict.fromkeys(grid, 0.0)
    for k in sorted(set(fold) - {-1}):
        tr, va = trees[fold != k], trees[fold == k]
        va = va[va.source == source]
        if not len(va):
            continue
        for s in grid:
            pred = fp(tr, s)
            for t, src, h in zip(va.TreeID, va.source, va.height):
                z, d = pred(t, src, h)
                z, d = scoring.extend_above_top(z, d, h)
                e = scoring.tree_errors(z, d, st2[st2.TreeID == t]).e.to_numpy()
                w = float(weights[t])
                sse[s] += w * float(np.sum(e ** 2))
                wn[s] += w * len(e)
    mse = {s: sse[s] / wn[s] if wn[s] > 0 else np.inf for s in grid}
    best = min(grid, key=lambda s: (mse[s], s))
    return float(best), mse


# ---------------------------------------------------------------- A4: NO scale and taper term
NO_FEATURES = stem_mod.D13_FEATURES + ("w4_low",)
U_PIVOT = 0.5
ALPHA = 0.3  # ridge on the scale slopes, relative to the mean diagonal of the weighted normal matrix
LAMBDAS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, np.inf)  # shrinkage of the taper term, relative; inf switches it off


def eval_rows(ref: pd.DataFrame, h: float, curve):
    """Evaluation heights of one tree with the reference D, the learned shape at its relative
    height and the taper regressor."""
    r = ref.sort_values("Z")
    z = scoring.eval_heights(r.Z.iloc[0], r.Z.iloc[-1])
    u = z / h
    return (z, np.interp(z, r.Z.to_numpy(), r.D.to_numpy()),
            np.interp(u, stem_mod.U_SHAPE, curve), u - U_PIVOT)


class NoJoint:
    """D(z) = s * S(u) * (1 + gamma * (u - 0.5)), s = x.beta on the NO features (crown widths,
    height, class 4 width). beta and gamma minimise the test weighted squared error at the scored
    evaluation heights, gamma ridge shrunk by lam (chosen on inner folds grouped by plot), beta ridge
    shrunk by ALPHA. The shape S is the median NO shape of the training labels."""

    def __init__(self, features=NO_FEATURES, alpha: float = ALPHA, lams=LAMBDAS, clip=(0.05, 0.95)):
        self.features, self.alpha, self.lams, self.clip = tuple(features), alpha, lams, clip

    def _x(self, feats):
        x = np.array([[f[k] for k in self.features] for f in feats], float)
        return np.nan_to_num((x - self.mu) / self.sd)

    def _solve(self, xs, rows, lam):
        """beta (with intercept last) and gamma on rows: lists per tree of (ref, shape, g, weight)."""
        gamma, beta = 0.0, None
        a = np.c_[xs, np.ones(len(xs))]
        for _ in range(30):
            zs, ys, ws = [], [], []
            for i, (ref, sh, g, w) in enumerate(rows):
                zs.append(a[i][None, :] * (sh * (1 + gamma * g))[:, None])
                ys.append(ref)
                ws.append(np.full(len(ref), w))
            z, y, w = np.vstack(zs), np.concatenate(ys), np.concatenate(ws)
            m = (z * w[:, None]).T @ z
            pen = self.alpha * np.trace(m[:-1, :-1]) / max(len(m) - 1, 1) * np.eye(len(m))
            pen[-1, -1] = 0.0
            beta = np.linalg.solve(m + pen, (z * w[:, None]).T @ y)
            if np.isinf(lam):
                break
            s = a @ beta
            num = den = 0.0
            for i, (ref, sh, g, wt) in enumerate(rows):
                u = s[i] * sh * g
                num += wt * float(np.sum(u * (ref - s[i] * sh)))
                den += wt * float(np.sum(u * u))
            new = num / (den * (1 + lam)) if den > 0 else 0.0
            if abs(new - gamma) < 1e-10:
                gamma = new
                break
            gamma = new
        return beta, gamma

    def _rows(self, ids, heights, stem_ref, weights, curve):
        out = []
        for t in ids:
            _, ref, sh, g = eval_rows(stem_ref[stem_ref.TreeID == t], heights[t], curve)
            out.append((ref, sh, g, float(weights[t])))
        return out

    def _loss(self, beta, gamma, xs, rows):
        s = np.c_[xs, np.ones(len(xs))] @ beta
        num = den = 0.0
        for i, (ref, sh, g, w) in enumerate(rows):
            num += w * float(np.sum((s[i] * sh * (1 + gamma * g) - ref) ** 2))
            den += w * len(ref)
        return num / den

    def fit(self, feats: dict, heights: dict, stem_ref: pd.DataFrame, weights, groups: dict,
            curve=None):
        """feats, heights, groups: by TreeID of the NO training trees. curve: the NO shape (median of
        the training labels when not given)."""
        ids = list(feats)
        self.curve = stem_mod.shape_curve(ids, heights, stem_ref) if curve is None else curve
        x = np.array([[feats[t][k] for k in self.features] for t in ids], float)
        self.mu, self.sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0) + 1e-9
        xs = self._x([feats[t] for t in ids])
        rows = self._rows(ids, heights, stem_ref, weights, self.curve)
        g = np.array([groups[t] for t in ids])
        scores = {}
        for lam in self.lams:
            tot = n = 0.0
            for itr, iva in GroupKFold(min(3, len(set(g)))).split(xs, groups=g):
                beta, gamma = self._solve(xs[itr], [rows[i] for i in itr], lam)
                w = np.array([rows[i][3] * len(rows[i][0]) for i in iva])
                tot += self._loss(beta, gamma, xs[iva], [rows[i] for i in iva]) * w.sum()
                n += w.sum()
            scores[lam] = tot / n
        self.lam = min(scores, key=lambda k: (scores[k], k))
        self.beta, self.gamma = self._solve(xs, rows, self.lam)
        self.inner_scores = scores
        d13 = np.array([stem_mod.d13_of(stem_ref[stem_ref.TreeID == t]) / heights[t] for t in ids])
        self.r_lo, self.r_hi = (float(np.quantile(d13, q)) for q in self.clip)
        return self

    def scale(self, feat: dict) -> float:
        s = float(np.r_[self._x([feat])[0], 1.0] @ self.beta)
        return s

    def predict(self, feat: dict, grid, height: float) -> np.ndarray:
        """Dense profile. D at 1.3 m is held inside the training range of D13 / H (the clip of
        pcw.stem.D13Model): the whole profile is rescaled when it falls outside."""
        grid = np.asarray(grid, float)
        u = grid / height
        d = self.scale(feat) * np.interp(u, stem_mod.U_SHAPE, self.curve) * (1 + self.gamma * (u - U_PIVOT))
        d13 = float(np.interp(1.3, grid, d))
        if d13 > 0:
            d = d * np.clip(d13, self.r_lo * height, self.r_hi * height) / d13
        return np.maximum(d, stem_mod.D_FLOOR)

    def params(self) -> dict:
        return {"lam": float(self.lam), "gamma": float(self.gamma), "intercept": float(self.beta[-1]),
                **{f"beta_{k}": float(b) for k, b in zip(self.features, self.beta[:-1])}}


def fit_no_joint(c4: dict, trees, stem_ref, weights) -> NoJoint:
    """NoJoint fitted on the NO training trees; c4 is pcw.nostem.c4_fit of the same trees (its
    c4_model supplies the features, the NO shape and the dense grid)."""
    no = trees[trees.source == "NO"]
    m = c4["c4_model"]
    feats = {t: m._td(t)["feat"] for t in no.TreeID}
    heights = dict(zip(no.TreeID, no.height))
    groups = {t: io.group_of(t) for t in no.TreeID}
    return NoJoint().fit(feats, heights, stem_ref, weights, groups)


def no_joint_profile(c4: dict, joint: NoJoint, tree_id: str, height: float):
    """Dense NO profile (z, d) of the joint fit; trees that c4 cannot measure keep the c4 fallback."""
    from pcw import nostem
    if nostem.c4_fallback(c4, tree_id):
        return nostem.profile(c4, "c4", tree_id, height)
    z = scoring.dense_grid(height)
    return z, joint.predict(c4["c4_model"]._td(tree_id)["feat"], z, height)


# ---------------------------------------------------------------- paired resampling rule
STEM_KW = {"stage": "gtc", "correction": "ratio", "hidden": "lgbm", "guard": True, "clip": "minmax",
           "guard_sources": ["SE"]}  # the FI and SE stem model of stem_c6 and stem_c4 (stem_v4)
MIN_GAIN = 1e-4  # m of pooled RMSE
MIN_SHARE = 0.8
N_BOOT = 4000


def group_table(err: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """Per (source, group): the test weighted sum of squared errors and the weighted row count, the
    mean over repeats. err: repeat, TreeID, e. Groups: FI hundreds digit, SE site, NO plot."""
    w = err.TreeID.map(weights).to_numpy(float)
    d = err.assign(sse=w * err.e.to_numpy() ** 2, wn=w,
                   source=err.TreeID.map(io.source_from_name),
                   group=err.TreeID.map(lambda t: io.group_of(t, "hundreds")))
    per = d.groupby(["repeat", "source", "group"])[["sse", "wn"]].sum()
    return per.groupby(["source", "group"]).mean()


def swap(base: pd.DataFrame, cand: pd.DataFrame, source: str) -> pd.DataFrame:
    """base with the rows of one source taken from the candidate table."""
    out = base.copy()
    idx = out.index.get_level_values("source") == source
    out.loc[idx, "sse"] = cand.loc[out.index[idx], "sse"].to_numpy()
    return out


def pooled_rmse(tab: pd.DataFrame) -> float:
    return float(np.sqrt(tab.sse.sum() / tab.wn.sum()))


def paired_test(base: pd.DataFrame, cand: pd.DataFrame, source: str, n_boot: int = N_BOOT,
                seed: int = 0, min_gain: float = MIN_GAIN, min_share: float = MIN_SHARE) -> dict:
    """Does the candidate for one source beat the base? base and cand: group_table of the whole
    stem (cand differs from base in the rows of source only; the others are taken from base).
    Resamples the groups of every source with replacement, recomputes the pooled RMSE of both and
    returns the gain (base minus candidate, positive is better) on the data, its mean over the
    resamples, the share of resamples with a positive gain, and the gain after removing the group of
    the source whose removal costs the most (drop_gain, with that group). The rule: gain at least
    min_gain, share at least min_share and drop_gain at least min_gain."""
    c = swap(base, cand, source)
    gain = pooled_rmse(base) - pooled_rmse(c)
    rng = np.random.default_rng(seed)
    srcs = sorted(set(base.index.get_level_values("source")))
    tot_b = tot_c = tot_n = 0.0
    for s in srcs:
        b, k = base.xs(s, level="source"), c.xs(s, level="source")
        idx = rng.integers(0, len(b), size=(n_boot, len(b)))
        tot_b = tot_b + b.sse.to_numpy()[idx].sum(axis=1)
        tot_c = tot_c + k.sse.to_numpy()[idx].sum(axis=1)
        tot_n = tot_n + b.wn.to_numpy()[idx].sum(axis=1)
    boot = np.sqrt(tot_b / tot_n) - np.sqrt(tot_c / tot_n)
    drops = {}
    for g in base.xs(source, level="source").index:
        keep = ~((base.index.get_level_values("source") == source)
                 & (base.index.get_level_values("group") == g))
        drops[g] = pooled_rmse(base[keep]) - pooled_rmse(c[keep])
    worst = min(drops, key=drops.get)
    out = {"gain": gain, "boot_mean": float(boot.mean()), "boot_sd": float(boot.std()),
           "share": float((boot > 0).mean()), "drop_gain": drops[worst], "drop_group": worst}
    out["pass_gain"] = gain >= min_gain - 1e-12
    out["pass_share"] = out["share"] >= min_share
    out["pass_drop"] = drops[worst] >= min_gain - 1e-12
    out["pass"] = bool(out["pass_gain"] and out["pass_share"] and out["pass_drop"])
    return out
