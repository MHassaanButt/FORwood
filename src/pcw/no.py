"""NO whorls: comb_cm teeth kept by calibrated tooth probabilities.

The NO clouds are too sparse for peak picking. The decoder lays a comb of teeth on whole centimetres
from a learned start line (pcw.decode.comb_cm, spacing tuned) and keeps the teeth whose calibrated
probability is above F* / 2 (or a multiple of it). Tooth probabilities:
  heat    the largest whorl heat within 5.5 cm of the tooth (pcw.notooth.heat_score) of the score
          variant (detector, net or their mean) with the best tooth AUC on the training trees, from
          the score dumps (pcw.scoredump: tr = inner out of sample heat of the training trees, te = the
          fold model on its held out trees, ti<j> = inner model j on the held out trees)
  droop   a LightGBM on the droop profile of the tooth (pcw.notooth), out of sample on the training
          trees by inner folds grouped by plot
  first stage  the mean of the calibrated heat and droop probabilities (avg); current takes the held
          out heat of the fold model, matched the mean of the calibrated heat of its three inner
          models (the training size of the calibration map)
  context the second stage: a LightGBM on the first stage probability of the tooth and its
          neighbours within 1 m (context_features), out of sample on the training trees by inner
          folds grouped by plot, calibrated again
Shipped: no_cal = context on the matched first stage, kept above F* / 2 (context_matched@1); the pool
rows NO_avg_110 = the current first stage kept above 1.1 F* / 2.
CV: the standard split, NO trees grouped by plot, every rule fitted on the training trees of the fold;
predictions pass the branch file round trip before scoring.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from pcw import cv, dataversion, decode, io, notooth, scoredump, scoring, submit

CFG = {"split": "standard", "n_folds": 5, "fi_group": "tree"}
SCORES = Path("cache/tmp/no_scores")
TEST = Path("dataset/test/laz")
N_INNER = 3
SCALES = (1.1, 1.0)
WIN = 1.0  # m, context window
GAP = 0.5  # m, expected gap between whorls
N_OFF = 9  # teeth either side (spacing 0.11 m: about 1.0 m)
PARAMS2 = {**notooth.PARAMS, "n_estimators": 150, "colsample_bytree": 0.8, "num_leaves": 7}
HEAT_VARIANTS = ("lgb", "cnn", "mix")


class Data:
    """The NO training trees: heights, labels, plots and their tooth profiles."""

    def __init__(self, prof_version: str = notooth.VERSION):
        dataversion.use("dataset")
        self.prof_version = prof_version
        self.trees, _, branch, _ = io.load_train("dataset")
        self.hh = dict(zip(self.trees.TreeID, self.trees.height))
        self.ids = list(self.trees.TreeID[self.trees.source == "NO"])
        self.labs = {t: np.sort(branch.loc[branch.TreeID == t, "Z"].to_numpy()) for t in self.ids}
        self.plot = {t: io.group_of(t) for t in self.ids}
        self._prof = {}

    def prof(self, t):
        if t not in self._prof:
            self._prof[t] = notooth.load_profiles(t, version=self.prof_version)
        return self._prof[t]

    def split(self, seed):
        """Fold of every tree by the standard split of a repeat."""
        fold = cv.folds_for(self.trees, CFG, seed)
        return dict(zip(self.trees.TreeID, fold))

    def add_test(self, heights: dict) -> list:
        """Register test trees (heights from the cloud headers, no labels, profiles cached)."""
        self.hh.update(heights)
        for t in heights:
            notooth.cache_profiles(t, TEST / f"{t}.laz")
            self.labs.setdefault(t, np.empty(0))
        return list(heights)


def fit_decoders(d: Data, ntr: list) -> dict:
    """Baseline comb, comb10_height and comb_cm fitted on the training trees."""
    hs, labs = [d.hh[t] for t in ntr], [d.labs[t] for t in ntr]
    ab = decode.fit_start(hs, [lab[0] for lab in labs])
    return {"ab": ab, "comb": scoring.tune_comb(hs, labs),
            "h10": decode.tune_comb_offset(hs, labs, ab), "cm": decode.tune_comb_cm(hs, labs, ab)}


def teeth_cm(dec: dict, h: float) -> np.ndarray:
    return decode.comb_cm(h, decode.start_height(dec["ab"], h) + dec["cm"]["offset"],
                          dec["cm"]["spacing"])


def row(seed, k, t, name, z, d: Data, dec: dict, **cols) -> dict:
    """One scored held out tree. z passes through the branch file first."""
    h = d.hh[t]
    z = submit.serialized_whorls({t: z}, {t: h})[t]
    fc = scoring.tree_f1(scoring.comb(h, dec["comb"]["start"], dec["comb"]["spacing"]), d.labs[t])
    return {"repeat": seed, "fold": k, "TreeID": t, "decoder": name,
            "f1": scoring.tree_f1(z, d.labs[t]), "f1_comb": fc, "n": len(z), **cols}


def decode_fold(train: list, test: list, d: Data, dec: dict, raw_tr: dict, raw_te: dict) -> dict:
    """Calibrate raw tooth scores on the training teeth; per test tree its teeth and probabilities,
    with F* / 2 (thr) and the threshold tuned on the training trees (thr_tuned)."""
    tr = []
    for t in train:
        z = teeth_cm(dec, d.hh[t])
        y, sc = notooth.hits(z, d.labs[t])
        tr.append((t, z, y, sc))
    raw = np.concatenate([raw_tr[t][sc] for t, _, _, sc in tr])
    iso = notooth.calibrate(raw, np.concatenate([y[sc] for _, _, y, sc in tr]))
    cal = [(z, np.where(sc, iso.predict(raw_tr[t]), 0.0), d.labs[t]) for t, z, _, sc in tr]
    # teeth the scorer ignores keep probability 0 in the training trees: dropping them costs nothing
    info = notooth.f_star_info(cal, dec["cm"]["f1"])
    thr_t = notooth.tune_threshold(cal)
    out = {"fstar": info["fstar"], "thr": info["thr"], "thr_tuned": thr_t, "iso": iso, "te": {},
           "fs_info": info}
    for t in test:
        out["te"][t] = (teeth_cm(dec, d.hh[t]), iso.predict(raw_te[t]))
    return out


def heat_of(sc: dict, k, part, t, variant) -> np.ndarray:
    def g(c):
        return sc[f"{k}|{part}|{t}|{c}"].astype(float)

    return {"lgb": g("lgb"), "cnn": g("cnn"), "mix": 0.5 * (g("lgb") + g("cnn"))}[variant]


def features_of(d: Data, t, z) -> pd.DataFrame:
    return notooth.tooth_features(d.prof(t), z)


def oof_raw(d: Data, train: list, dec: dict, n_inner=4) -> tuple:
    """Out of sample droop probability of the teeth of the training trees (inner folds grouped by
    plot) and the classifier trained on all of them."""
    xs, ys, scs = {}, {}, {}
    for t in train:
        z = teeth_cm(dec, d.hh[t])
        ys[t], scs[t] = notooth.hits(z, d.labs[t])
        xs[t] = features_of(d, t, z)
    raw = {t: np.zeros(len(xs[t])) for t in train}
    groups = np.array([d.plot[t] for t in train])
    for a, b in GroupKFold(min(n_inner, len(set(groups)))).split(train, groups=groups):
        x = pd.concat([xs[train[i]][scs[train[i]]] for i in a])
        y = np.concatenate([ys[train[i]][scs[train[i]]] for i in a])
        m = notooth.fit_classifier(x, y)
        for i in b:
            raw[train[i]] = m.predict_proba(xs[train[i]])[:, 1]
    x = pd.concat([xs[t][scs[t]] for t in train])
    y = np.concatenate([ys[t][scs[t]] for t in train])
    return raw, notooth.fit_classifier(x, y)


def calibrated_oof(d: Data, ntr, dec, raw_tr, raw_te) -> tuple:
    """Isotonic probabilities of raw tooth scores, fitted on the scored teeth of the training
    trees: (training trees, test trees)."""
    ys, scs = {}, {}
    for t in ntr:
        ys[t], scs[t] = notooth.hits(teeth_cm(dec, d.hh[t]), d.labs[t])
    iso = notooth.calibrate(np.concatenate([raw_tr[t][scs[t]] for t in ntr]),
                            np.concatenate([ys[t][scs[t]] for t in ntr]))
    return ({t: iso.predict(v) for t, v in raw_tr.items()},
            {t: iso.predict(v) for t, v in raw_te.items()})


def best_heat(d: Data, sc, k, ntr, dec) -> str:
    """The heat variant with the best tooth AUC on the training trees."""
    best, best_auc = None, -1.0
    for v in HEAT_VARIANTS:
        ys, ss = [], []
        for t in ntr:
            z = teeth_cm(dec, d.hh[t])
            y, scd = notooth.hits(z, d.labs[t])
            ys.append(y[scd])
            ss.append(notooth.heat_score(heat_of(sc, k, "tr", t, v), z)[scd])
        a = notooth.auc(np.concatenate(ys), np.concatenate(ss))
        if a > best_auc:
            best, best_auc = v, a
    return best


def fit_iso(d: Data, ntr, teeth, scores):
    ys, ss = [], []
    for t in ntr:
        y, scd = notooth.hits(teeth[t], d.labs[t])
        ys.append(y[scd])
        ss.append(scores[t][scd])
    return notooth.calibrate(np.concatenate(ss), np.concatenate(ys))


def matched_probs(d: Data, ntr, nte, teeth, tr: dict, ti: list, te: dict, variant: str) -> tuple:
    """Calibrated probabilities from raw tooth scores: tr of the training trees (out of sample)
    fit the map; current applies it to te, matched averages it over the inner model scores ti."""
    iso = fit_iso(d, ntr, teeth, tr)
    ch_tr = {t: iso.predict(v) for t, v in tr.items()}
    if variant == "matched":
        ch_te = {t: np.mean([iso.predict(s[t]) for s in ti], axis=0) for t in nte}
    else:
        ch_te = {t: iso.predict(te[t]) for t in nte}
    return ch_tr, ch_te


def heat_probs(d: Data, sc, k, ntr, nte, teeth, best, variant) -> tuple:
    """Calibrated heat probability of the teeth of the training and held out trees."""
    def s(part, t):
        return notooth.heat_score(heat_of(sc, k, part, t, best), teeth[t])

    ti = [{t: s(f"ti{j}", t) for t in nte} for j in range(N_INNER)] if variant == "matched" else []
    te = {t: s("te", t) for t in nte} if variant != "matched" else {}
    return matched_probs(d, ntr, nte, teeth, {t: s("tr", t) for t in ntr}, ti, te, variant)


def droop_probs(d: Data, ntr, nte, dec, teeth) -> tuple:
    droop_tr, m1 = oof_raw(d, ntr, dec)
    droop_te = {t: m1.predict_proba(features_of(d, t, teeth[t]))[:, 1] for t in nte}
    return calibrated_oof(d, ntr, dec, droop_tr, droop_te)


def first_stage(d: Data, sc, k, ntr, nte, dec, droop, variant, third=None) -> dict:
    """The mean of the calibrated heat and droop probabilities (and of the calibrated
    probabilities in third = (training, held out) when given), decoded with F* / 2."""
    teeth = {t: teeth_cm(dec, d.hh[t]) for t in ntr + nte}
    best = best_heat(d, sc, k, ntr, dec)
    ch_tr, ch_te = heat_probs(d, sc, k, ntr, nte, teeth, best, variant)
    cd_tr, cd_te = droop
    if third is None:
        avg_tr = {t: 0.5 * (ch_tr[t] + cd_tr[t]) for t in ntr}
        avg_te = {t: 0.5 * (ch_te[t] + cd_te[t]) for t in nte}
    else:
        ce_tr, ce_te = third
        avg_tr = {t: (ch_tr[t] + cd_tr[t] + ce_tr[t]) / 3 for t in ntr}
        avg_te = {t: (ch_te[t] + cd_te[t] + ce_te[t]) / 3 for t in nte}
    res = decode_fold(ntr, nte, d, dec, avg_tr, avg_te)
    return {"teeth": teeth, "best": best, "heat_tr": ch_tr, "heat_te": ch_te, "avg_tr": avg_tr,
            "avg_te": avg_te, "res": res, "p_tr": {t: res["iso"].predict(avg_tr[t]) for t in ntr},
            "p_te": {t: p for t, (_, p) in res["te"].items()}}


def context_features(z, p, thr, h) -> pd.DataFrame:
    """Second stage features of the teeth of one tree from their first stage probabilities."""
    n = len(z)
    cols = {"p": p, "u": z / h}
    pad = np.r_[np.full(N_OFF, np.nan), p, np.full(N_OFF, np.nan)]
    for o in range(1, N_OFF + 1):
        cols[f"p_m{o}"] = pad[N_OFF - o: N_OFF - o + n]
        cols[f"p_p{o}"] = pad[N_OFF + o: N_OFF + o + n]
    near = np.abs(z[:, None] - z[None, :])
    other = ~np.eye(n, dtype=bool)
    for w in (0.5, WIN):
        m = (near <= w + 1e-9) & other
        pw = np.where(m, p[None, :], np.nan)
        cols[f"max_{w:g}"] = np.nanmax(np.where(m.any(axis=1)[:, None], pw, 0.0), axis=1)
        cols[f"sum_{w:g}"] = np.nansum(pw, axis=1)
        cols[f"rank_{w:g}"] = (np.where(m, p[None, :] < p[:, None], False).sum(axis=1)
                               / np.maximum(m.sum(axis=1), 1))
    conf = np.flatnonzero(p > thr)
    i = np.arange(n)
    a = np.searchsorted(conf, i, side="right")  # first confident tooth above i
    b = np.searchsorted(conf, i, side="left") - 1  # last confident tooth below i
    up = np.where(a < len(conf), (z[conf[np.minimum(a, len(conf) - 1)]] - z) / GAP, 3.0) \
        if len(conf) else np.full(n, 3.0)
    dn = np.where(b >= 0, (z - z[conf[np.maximum(b, 0)]]) / GAP, 3.0) \
        if len(conf) else np.full(n, 3.0)
    cols["up_gap"], cols["down_gap"] = up, dn
    return pd.DataFrame(cols)


def second_stage(d: Data, fs, ntr, nte, extra: dict | None = None) -> tuple:
    """Out of sample second stage scores of the training teeth (inner folds by plot) and the scores
    of the held out teeth. extra: per tree a frame of further tooth features (one row per tooth)
    put beside the context features."""
    import lightgbm as lgb
    thr = fs["res"]["thr"]
    xs, ys, scs = {}, {}, {}
    for t in ntr + nte:
        z = fs["teeth"][t]
        p = fs["p_tr"][t] if t in fs["p_tr"] else fs["p_te"][t]
        xs[t] = context_features(z, p, thr, d.hh[t])
        if extra is not None:
            if len(extra[t]) != len(z):
                raise ValueError(f"{t}: {len(extra[t])} extra rows for {len(z)} teeth")
            xs[t] = pd.concat([xs[t], extra[t].reset_index(drop=True)], axis=1)
        if t in ntr:
            ys[t], scs[t] = notooth.hits(z, d.labs[t])

    def fit(ids):
        x = pd.concat([xs[t][scs[t]] for t in ids])
        y = np.concatenate([ys[t][scs[t]] for t in ids])
        return lgb.LGBMClassifier(**PARAMS2).fit(x, y)

    raw = {}
    groups = np.array([d.plot[t] for t in ntr])
    for a, b in GroupKFold(min(4, len(set(groups)))).split(ntr, groups=groups):
        m = fit([ntr[i] for i in a])
        for i in b:
            raw[ntr[i]] = m.predict_proba(xs[ntr[i]])[:, 1]
    m = fit(ntr)
    return raw, {t: m.predict_proba(xs[t])[:, 1] for t in nte}


def kept_teeth(res: dict, scale: float = 1.0) -> dict:
    """Teeth of every test tree with a probability above scale times the F* / 2 threshold."""
    return {t: z[p > scale * res["thr"]] for t, (z, p) in res["te"].items()}


# ---------------------------------------------------------------- final model (test trees)
def load_final(tag: str, prof_version: str) -> dict:
    """The final model score dump of a tag in the layout of the CV dumps (fold 0). A dump made
    after Task 32 carries the meta record (no folds, mirror views, the tooth profile version);
    the Task 29 dumps (scoredump.LEGACY) are read without it."""
    f = SCORES / f"{tag}.npz"
    if f.stem in scoredump.LEGACY:
        sc0, _ = scoredump.load(f, legacy=True)
    else:
        sc0, _ = scoredump.load(f, folds={}, mirror=True, expect={"prof_version": str(prof_version)})
    return {f"0|{k}": v for k, v in sc0.items()}


def final_filter(d: Data, heights: dict, variant: str, tag: str) -> tuple:
    """The heat or avg filter fitted on all NO training trees and applied to the test trees:
    (decode_fold result, heat score variant, comb decoders)."""
    sc = load_final(tag, d.prof_version)
    dec = fit_decoders(d, d.ids)
    names = d.add_test(heights)
    teeth = {t: teeth_cm(dec, d.hh[t]) for t in d.ids + names}
    best = best_heat(d, sc, 0, d.ids, dec)
    heat_tr = {t: notooth.heat_score(heat_of(sc, 0, "tr", t, best), teeth[t]) for t in d.ids}
    heat_te = {t: notooth.heat_score(heat_of(sc, 0, "te", t, best), teeth[t]) for t in names}
    if variant == "heat":
        rtr, rte = heat_tr, heat_te
    elif variant == "avg":
        droop_tr, m1 = oof_raw(d, d.ids, dec)
        droop_te = {t: m1.predict_proba(features_of(d, t, teeth[t]))[:, 1] for t in names}
        ch_tr, ch_te = calibrated_oof(d, d.ids, dec, heat_tr, heat_te)
        cd_tr, cd_te = calibrated_oof(d, d.ids, dec, droop_tr, droop_te)
        rtr = {t: 0.5 * (ch_tr[t] + cd_tr[t]) for t in d.ids}
        rte = {t: 0.5 * (ch_te[t] + cd_te[t]) for t in names}
    else:
        raise ValueError(f"unknown filter {variant}")
    return decode_fold(d.ids, names, d, dec, rtr, rte), best, dec


def final_context(d: Data, heights: dict, tag: str, third=None) -> tuple:
    """context_matched fitted on all NO training trees for the test trees: (kept teeth, text).
    third(d, dec, teeth, names): calibrated probabilities (training, test) of a third member."""
    sc = load_final(tag, d.prof_version)
    dec = fit_decoders(d, d.ids)
    names = d.add_test(heights)
    teeth = {t: teeth_cm(dec, d.hh[t]) for t in d.ids + names}
    droop = droop_probs(d, d.ids, names, dec, teeth)
    ex = third(d, dec, teeth, names) if third is not None else None
    fs = first_stage(d, sc, 0, d.ids, names, dec, droop, "matched", ex)
    raw_tr, raw_te = second_stage(d, fs, d.ids, names)
    res = decode_fold(d.ids, names, d, dec, raw_tr, raw_te)
    kept = kept_teeth(res)
    info = (f"context_matched ({tag}, heat score {fs['best']}, test heat from the "
            f"{N_INNER} inner models{', third member' if third else ''}) on all {len(d.ids)} NO "
            f"training trees: comb_cm offset {dec['cm']['offset']:+.2f} m, spacing "
            f"{dec['cm']['spacing']:.2f} m; first stage F* {fs['res']['fstar']:.4f}; second stage "
            f"F* {res['fstar']:.4f} ({'converged' if res['fs_info']['converged'] else 'NOT converged'}"
            f"), threshold {res['thr']:.4f}; teeth kept {sum(len(v) for v in kept.values())} of "
            f"{sum(len(z) for z, _ in res['te'].values())}")
    return kept, info


# ---------------------------------------------------------------- CV
def load_cv(seed: int, fold: dict, tag: str = "no39m") -> dict:
    return scoredump.load(SCORES / f"{tag}_s{seed}.npz", folds=fold, mirror=True,
                          expect={"inner_sets": N_INNER})[0]


def cv_rows(d: Data, seeds, variant: str = "matched", third=None, tag: str = "no39m") -> tuple:
    """Per held out tree and repeat the official F1 of the first stage (variant, at SCALES of
    F* / 2 and at the tuned threshold), the context second stage on it, and the shipped base
    current@1.1. third(seed, k, ntr, nte, dec, teeth): calibrated probabilities (training, held
    out) of a third member averaged into the first stage (decoders get the suffix +). Returns
    (rows, per fold F* records)."""
    rows, conv = [], []
    sfx = "+" if third is not None else ""
    for seed in seeds:
        fold = d.split(seed)
        sc = load_cv(seed, fold, tag)
        for k in sorted({fold[t] for t in d.ids}):
            ntr = [t for t in d.ids if fold[t] != k]
            nte = [t for t in d.ids if fold[t] == k]
            dec = fit_decoders(d, ntr)
            teeth = {t: teeth_cm(dec, d.hh[t]) for t in ntr + nte}
            droop = droop_probs(d, ntr, nte, dec, teeth)
            ex = third(seed, k, ntr, nte, dec, teeth) if third is not None else None
            fs = first_stage(d, sc, k, ntr, nte, dec, droop, variant, ex)
            res = fs["res"]
            conv.append({"repeat": seed, "fold": k, "variant": variant + sfx, **res["fs_info"],
                         "thr": res["thr"], "thr_tuned": res["thr_tuned"]})
            for t in nte:
                z, p = res["te"][t]
                for s in SCALES:
                    rows.append(_row(seed, k, t, f"{variant}{sfx}@{s:g}", z, p > s * res["thr"],
                                     d, dec))
                rows.append(_row(seed, k, t, f"{variant}{sfx}_tuned", z, p > res["thr_tuned"], d,
                                 dec))
            raw_tr, raw_te = second_stage(d, fs, ntr, nte)
            r2 = decode_fold(ntr, nte, d, dec, raw_tr, raw_te)
            conv.append({"repeat": seed, "fold": k, "variant": f"context_{variant}{sfx}",
                         **r2["fs_info"], "thr": r2["thr"], "thr_tuned": r2["thr_tuned"]})
            for t in nte:
                z, p = r2["te"][t]
                for s in SCALES:
                    rows.append(_row(seed, k, t, f"context_{variant}{sfx}@{s:g}", z,
                                     p > s * r2["thr"], d, dec))
            if variant != "current" and third is None:  # the base is the shipped first stage
                fs0 = first_stage(d, sc, k, ntr, nte, dec, droop, "current")
                for t in nte:
                    z, p = fs0["res"]["te"][t]
                    rows.append(_row(seed, k, t, "current@1.1", z, p > 1.1 * fs0["res"]["thr"],
                                     d, dec))
            print(f"NO repeat {seed} fold {k} done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(conv)


def matched_heat(sc, k, t, best) -> np.ndarray:
    """The 1 cm heat of a held out tree as matched reads it: the mean over the inner models."""
    return np.mean([heat_of(sc, k, f"ti{j}", t, best) for j in range(N_INNER)], axis=0)


def cv_teeth(d: Data, seeds, tag: str = "no39m", add_features=None) -> tuple:
    """context_matched per tooth, standard repeats, NO trees grouped by plot. Returns (teeth, heat,
    folds): teeth one row per comb tooth of every training (role train, out of sample context
    probability) and held out tree (role test) of every fold, with the first stage (p1) and context
    (p) probabilities, the raw context score (s), the hit and scored flags; heat (repeat, fold,
    TreeID) -> matched 1 cm heat of the held out trees; folds one row per fold with the threshold, F*, the start line and comb.
    add_features(seed, k, ntr, nte, fs): per tree extra context features (second_stage); the fold record
    then also carries the base threshold and the teeth the base context probability and raw score
    (p_base, s_base)."""
    rows, heat, meta = [], {}, []
    for seed in seeds:
        fold = d.split(seed)
        sc = load_cv(seed, fold, tag)
        for k in sorted({fold[t] for t in d.ids}):
            ntr = [t for t in d.ids if fold[t] != k]
            nte = [t for t in d.ids if fold[t] == k]
            dec = fit_decoders(d, ntr)
            teeth = {t: teeth_cm(dec, d.hh[t]) for t in ntr + nte}
            droop = droop_probs(d, ntr, nte, dec, teeth)
            fs = first_stage(d, sc, k, ntr, nte, dec, droop, "matched")
            raw_tr, raw_te = second_stage(d, fs, ntr, nte)
            r2 = decode_fold(ntr, nte, d, dec, raw_tr, raw_te)
            rec = {"repeat": seed, "fold": k, "thr": r2["thr"], "fstar": r2["fstar"],
                   "converged": r2["fs_info"]["converged"], "a": dec["ab"][0], "b": dec["ab"][1],
                   "offset": dec["cm"]["offset"], "spacing": dec["cm"]["spacing"],
                   "best": fs["best"]}
            p_tr = {t: r2["iso"].predict(raw_tr[t]) for t in ntr}
            p_te = {t: p for t, (_, p) in r2["te"].items()}
            raw = {**raw_tr, **raw_te}
            base = (p_tr, p_te, raw)
            if add_features is not None:
                x_tr, x_te = second_stage(d, fs, ntr, nte, add_features(seed, k, ntr, nte, fs))
                rx = decode_fold(ntr, nte, d, dec, x_tr, x_te)
                rec.update({"thr_base": rec["thr"], "fstar_base": rec["fstar"], "thr": rx["thr"],
                            "fstar": rx["fstar"], "converged": rx["fs_info"]["converged"]})
                p_tr = {t: rx["iso"].predict(x_tr[t]) for t in ntr}
                p_te = {t: p for t, (_, p) in rx["te"].items()}
                raw = {**x_tr, **x_te}
            meta.append(rec)
            for role, ids in (("train", ntr), ("test", nte)):
                for t in ids:
                    z = teeth[t]
                    y, scd = notooth.hits(z, d.labs[t])
                    p1 = fs["p_tr"][t] if role == "train" else fs["p_te"][t]
                    p = p_tr[t] if role == "train" else p_te[t]
                    r = {"repeat": seed, "fold": k, "role": role, "TreeID": t, "plot": d.plot[t],
                         "H": d.hh[t], "z": z, "p1": p1, "p": p, "s": raw[t], "y": y, "scored": scd}
                    if add_features is not None:
                        r["p_base"] = base[0][t] if role == "train" else base[1][t]
                        r["s_base"] = base[2][t]
                    rows.append(pd.DataFrame(r))
            for t in nte:
                heat[(seed, k, t)] = matched_heat(sc, k, t, fs["best"])
            print(f"NO teeth repeat {seed} fold {k} done", flush=True)
    return pd.concat(rows, ignore_index=True), heat, pd.DataFrame(meta)


def _row(seed, k, t, name, z, keep, d: Data, dec) -> dict:
    return row(seed, k, t, name, z[keep], d, dec, plot=d.plot[t], n_teeth=len(z),
               n_lab=len(d.labs[t]))


def cv_table(rows: pd.DataFrame, base: str, min_gain: float = 0.005) -> pd.DataFrame:
    """Per decoder: mean F1, F1 per repeat, kept teeth per label, and the paired rule against base
    (plots resampled, gain at least min_gain, 80 percent of resamples, the gain left after removing
    the most favourable plot)."""
    per_rep = rows.groupby(["decoder", "repeat"]).f1.mean().unstack()
    base_t = rows[rows.decoder == base].groupby("TreeID").f1.mean()
    plots = rows.drop_duplicates("TreeID").set_index("TreeID")["plot"]
    out = []
    for dec, g in rows.groupby("decoder"):
        cand = g.groupby("TreeID").f1.mean().loc[base_t.index]
        r = scoring.paired_group_test(pd.DataFrame({"group": plots.loc[base_t.index],
                                                    "base": base_t, "cand": cand}), min_gain)
        out.append({"decoder": dec, "F1": g.f1.mean(),
                    "per repeat": " ".join(f"{v:.4f}" for v in per_rep.loc[dec]),
                    "kept per label": g.n.sum() / g.n_lab.sum(), "gain": r["gain"],
                    "share": r["share"], "gain w/o best plot": r["drop_gain"],
                    "PASS": "yes" if r["pass"] and dec != base else "no"})
    return pd.DataFrame(out).set_index("decoder")
