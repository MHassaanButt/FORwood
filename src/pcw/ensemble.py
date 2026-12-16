"""An independent ensemble member: the whorl net and stem estimator of third_party/cnn1d (MIT, commit
72a42d7), run inside our folds.

Only the author's code is used, with its code defaults; every setting the author tuned is tuned again
in our inner folds. Parts:
  features    per tree, their stem fit (stem.fit_stem_multi), crown axis and 1 cm height features
              (prep2), cached as cache/<data version>/cnn1d/feat/<tree>.npz with a meta record
  heat        their dilated 1D CNN (whorl_cnn) trained on one set of training trees with one seed
              (feature scaling from those trees only), its heat for the trees asked, cached per
              (training trees, seed, code, data version) key with the weights
  sets        the outer folds of a split and repeat with the inner split of each, as the whorl model
              fits them (pcw.cv.folds_for, WhorlModel.inner_splits), and the final model
  fold_heat   seed mean heat of one fold set: te (outer model on its held out trees), tr (inner out of
              fold heat of its training trees) and ti<j> (inner model j on the held out trees)
  on_grid     their heat moved to our 1 cm bins (both grids have bin centres at (i + 0.5) cm)
The blend itself is pcw.whorl.WhorlModel._combine: (1 - w) our score + w their heat before the span
cut, w tuned per source on the inner components with the other settings.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pcw import dataversion, io

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "third_party" / "cnn1d" / "src"
COMMIT = "72a42d77e1cc"
FEAT_KIND = "prep2"  # their 1 cm feature version
# their whorl_cnn defaults, and what its main sets for 1 cm bins (crop 10.24 m, deeper dilations)
NET_CFG = {"epochs": 60, "width": 64, "steps_per_epoch": 40, "crop": 1024,
           "dil": [1, 2, 4, 8, 16, 32, 1, 2, 4, 8], "sigma": 0.03}
ENS_GRID = (0.0, 0.25, 0.5, 0.75)  # weight of their heat in the blend
SEEDS = (0, 1, 2)
DZ = 0.01


def vendored(name: str):
    """A module of the vendored code (its folder is put on the import path once)."""
    if str(VENDOR) not in sys.path:
        sys.path.append(str(VENDOR))
    return importlib.import_module(name)


# ------------------------------------------------------------------ features
def feature_file(tid: str) -> Path:
    return dataversion.cache_dir("cnn1d/feat") / f"{tid}.npz"


def _meta(**kw) -> np.ndarray:
    return np.array(json.dumps({"code": COMMIT, "data": dataversion.data_version(), **kw},
                               sort_keys=True))


def tree_features(path) -> dict | None:
    """Their per tree arrays of one cloud (prep2.one without its file layout); None when their stem
    fit finds no stem."""
    import laspy
    stem, prep2 = vendored("stem"), vendored("prep2")
    f = laspy.read(str(path))
    p = np.vstack([f.x, f.y, f.z]).T
    inten = (np.asarray(f.intensity, dtype=np.float64)
             if "intensity" in f.point_format.dimension_names else None)
    if inten is not None and not np.any(inten):
        inten = None
    st = stem.fit_stem_multi(p)
    if not np.isfinite(st["r"]).any():
        return None
    st["ax"], st["ay"] = prep2.crown_axis(p, st)
    zb, x = prep2.features(p, st, inten)
    return {"zb": zb, "X": x, "sz": st["z"], "sx": st["ax"], "sy": st["ay"], "sr": st["r"],
            "srel": st["reliable"], "H": st["H"], "n_points": len(p),
            "z_crown": st.get("z_crown", np.nan)}


def cache_features(tid: str, path) -> str:
    """Compute and cache the features of one tree unless cached; returns a status word."""
    f = feature_file(tid)
    if f.exists():
        return "cached"
    d = tree_features(path)
    if d is None:
        io.savez_atomic(f, compressed=True, ok=np.array(False), meta=_meta(kind=FEAT_KIND))
        return "no stem"
    io.savez_atomic(f, compressed=True, ok=np.array(True), meta=_meta(kind=FEAT_KIND), **d)
    return f"bins {len(d['zb'])}"


def load_features(tid: str) -> dict | None:
    """The cached features of a tree (None when their stem fit failed). Missing raises."""
    with np.load(feature_file(tid)) as z:
        meta = json.loads(str(z["meta"]))
        if meta["code"] != COMMIT or meta["kind"] != FEAT_KIND:
            raise ValueError(f"features of {tid} are from {meta}, not {COMMIT} {FEAT_KIND}")
        if not bool(z["ok"]):
            return None
        return {k: z[k] for k in z.files if k not in ("ok", "meta")}


# ------------------------------------------------------------------ nets and heat
def net_key(train_ids, seed: int) -> str:
    k = {"code": COMMIT, "net": NET_CFG, "feat": FEAT_KIND, "train": sorted(train_ids),
         "seed": int(seed), "data": dataversion.data_version()}
    return hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()[:20]


def heat_file(key: str) -> Path:
    return dataversion.cache_dir("cnn1d/heat") / f"{key}.npz"


def weight_file(key: str) -> Path:
    return dataversion.cache_dir("cnn1d/net") / f"{key}.pt"


def _cnn():
    wc = vendored("whorl_cnn")
    wc.CROP, wc.DIL, wc.SIGMA = NET_CFG["crop"], tuple(NET_CFG["dil"]), NET_CFG["sigma"]
    return wc


def _trees(ids) -> dict:
    out = {}
    for t in ids:
        f = load_features(t)
        if f is not None:
            out[t] = {"zb": f["zb"], "X": f["X"], "H": float(f["H"]), "n": int(f["n_points"])}
    return out


def _train(train_ids, labels: dict, seed: int, device):
    """Their net trained on the trees of train_ids that have features; (net, mu, sd)."""
    if os.environ.get("CACHED_NETS_ONLY") == "1":
        raise RuntimeError(f"net {net_key(train_ids, seed)} is not cached and CACHED_NETS_ONLY is set")
    import torch
    wc = _cnn()
    trees = _trees(train_ids)
    wc.targets(trees, {t: labels.get(t, np.zeros(0)) for t in trees})
    ids = sorted(trees)
    allx = np.concatenate([trees[t]["X"] for t in ids])
    mu = allx.mean(0).astype(np.float32)
    sd = (allx.std(0) + 1e-6).astype(np.float32)
    net = wc.train(trees, ids, mu, sd, NET_CFG["epochs"], device, seed=int(seed),
                   steps_per_epoch=NET_CFG["steps_per_epoch"], width=NET_CFG["width"])
    f = weight_file(net_key(train_ids, seed))
    f.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    torch.save({"state": net.state_dict(), "mu": torch.from_numpy(mu),
                "sd": torch.from_numpy(sd), "n_in": len(mu)}, tmp)
    tmp.chmod(0o600)
    tmp.replace(f)
    return net, mu, sd


def _load_net(key: str, device):
    import torch
    wc = _cnn()
    blob = torch.load(weight_file(key), map_location=device, weights_only=True)
    net = wc.Net(int(blob["n_in"]), w=NET_CFG["width"]).to(device)
    net.load_state_dict(blob["state"])
    return net, blob["mu"].numpy(), blob["sd"].numpy()


def read_heat(key: str) -> dict:
    f = heat_file(key)
    if not f.exists():
        return {}
    with np.load(f) as z:
        return {k: z[k] for k in z.files if k != "_meta"}


def fit_heat(train_ids, predict_ids, labels: dict, seed: int, device=None,
             train_ok: bool = True) -> dict:
    """Heat of their net (training trees train_ids, seed) for predict_ids, from the cache where it
    is there; the net is loaded from its weights or trained (refused when train_ok is false). A
    tree without features gets an empty array."""
    import torch
    key = net_key(train_ids, seed)
    have = read_heat(key)
    missing = [t for t in dict.fromkeys(predict_ids) if t not in have]
    if not missing:
        return {t: have[t] for t in predict_ids}
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if weight_file(key).exists():
        net, mu, sd = _load_net(key, device)
    elif train_ok:
        net, mu, sd = _train(train_ids, labels, seed, device)
    else:
        raise RuntimeError(f"net {key} is not cached and training is off")
    wc = _cnn()
    for t, d in _trees(missing).items():
        have[t] = np.asarray(wc.predict(net, d, mu, sd, device), np.float32)
    for t in missing:
        have.setdefault(t, np.zeros(0, np.float32))
    meta = _meta(kind="heat", net=NET_CFG, seed=int(seed), train=sorted(train_ids))
    io.savez_atomic(heat_file(key), compressed=True, _meta=meta, **have)
    return {t: have[t] for t in predict_ids}


def on_grid(heat, tid: str, n: int) -> np.ndarray:
    """Their heat of a tree on our n bins of DZ (zero where they have no bins)."""
    if len(heat) == 0:
        return np.zeros(n)
    zb = (np.arange(len(heat)) + 0.5) * DZ
    return np.interp((np.arange(n) + 0.5) * DZ, zb, np.asarray(heat, float), right=0.0)


# ------------------------------------------------------------------ fold sets
SPLIT_NAMES = {"std": "standard", "w": "se_within"}


def sets(trees, cfg: dict, split: str, repeats) -> list:
    """Fold sets of a split: name, train, test and inner [(train, validation)], in the order and
    with the inner splits the whorl model of cfg uses."""
    from pcw import cv, models
    model = models.get_model(cfg)
    src = dict(zip(trees.TreeID, trees.source))
    out = []
    for r in repeats:
        fold = cv.folds_for(trees, {**cfg, "split": SPLIT_NAMES[split]}, r)
        for k in sorted(set(fold) - {-1}):
            tr, te = trees[fold != k], trees[fold == k]
            out.append({"name": f"{split}_s{r}_f{k}", "split": split, "repeat": int(r),
                        "fold": int(k), "train": list(tr.TreeID), "test": list(te.TreeID),
                        "inner": _inner(model, tr, src)})
    return out


def _inner(model, tr, src) -> list:
    return [(list(tr.TreeID.iloc[a]), list(tr.TreeID.iloc[b]))
            for a, b in model.inner_splits(tr, src)]


def final_set(trees, cfg: dict, test_ids) -> dict:
    from pcw import models
    src = dict(zip(trees.TreeID, trees.source))
    return {"name": "final", "split": "final", "repeat": 0, "fold": 0,
            "train": list(trees.TreeID), "test": list(test_ids),
            "inner": _inner(models.get_model(cfg), trees, src)}


def set_jobs(fs: dict) -> list:
    """(training trees, trees to predict) of every net a fold set needs: one per inner split and
    the outer one."""
    jobs = [(a, list(b) + list(fs["test"])) for a, b in fs["inner"]]
    return jobs + [(fs["train"], list(fs["test"]))]


def fold_heat(fs: dict, labels: dict, seeds=SEEDS, train_ok: bool = False) -> dict:
    """Seed mean heat of a fold set: {"te": {tree: heat}, "tr": {...}, "ti0": ..., "ti1": ...}."""
    def mean(train, ids):
        hs = [fit_heat(train, ids, labels, s, train_ok=train_ok) for s in seeds]
        return {t: np.mean([h[t] for h in hs], axis=0) if len(hs[0][t]) else hs[0][t]
                for t in ids}
    out = {"te": mean(fs["train"], fs["test"]), "tr": {}}
    for j, (a, b) in enumerate(fs["inner"]):
        h = mean(a, list(b) + list(fs["test"]))
        out["tr"].update({t: h[t] for t in b})
        out[f"ti{j}"] = {t: h[t] for t in fs["test"]}
    return out


# ------------------------------------------------------------------ evaluation
FI_THR = 0.37  # the shipped FI threshold (no_cal: FI_thr37)
TOLS = (0.025, 0.05, 0.1)


def fold_variants(st: dict, heat: dict, src: dict, branch) -> dict:
    """(source, variant) -> model for one saved fold model: base (the shipped settings: FI threshold
    0.37, SE the fold model as fitted), ens (the blend weight tuned on the inner trees with the
    other settings, FI threshold kept at 0.37), ens_thr (FI with the threshold tuned too) and alone
    (their heat alone, weight 1, through our decoder)."""
    from pcw import gates
    return {("FI", "base"): gates.with_fixed_thr(st, src, branch, "FI", FI_THR),
            ("FI", "ens"): gates.with_ensemble(st, src, branch, "FI", heat, ENS_GRID, FI_THR),
            ("FI", "ens_thr"): gates.with_ensemble(st, src, branch, "FI", heat, ENS_GRID),
            ("FI", "alone"): gates.with_ensemble(st, src, branch, "FI", heat, (1.0,)),
            ("SE", "base"): st["model"],
            ("SE", "ens"): gates.with_ensemble(st, src, branch, "SE", heat, ENS_GRID),
            ("SE", "alone"): gates.with_ensemble(st, src, branch, "SE", heat, (1.0,))}


def tree_scores(rows, labels: dict, heights: dict) -> list:
    """Per (variant, split, repeat, tree) of rows: official F1 at TOLS and the counts at 0.05 m,
    after the branch file round trip. rows: variant, split, repeat, TreeID, Z."""
    from pcw import scoring, submit
    out = []
    for (v, sp, r, t), g in rows.groupby(["variant", "split", "repeat", "TreeID"]):
        z = submit.serialized_whorls({t: g.Z.dropna().to_numpy()}, {t: heights[t]})[t]
        lab = labels[t]
        c = scoring.whorl_counts(scoring.scored_predictions(z, lab), lab, scoring.TOL)
        out.append({"variant": v, "split": sp, "repeat": r, "TreeID": t, "tp": c["tp"],
                    "fp": c["fp"], "fn": c["fn"],
                    **{f"f1_{tol:g}": scoring.tree_f1(z, lab, tol) for tol in TOLS}})
    return out


def error_overlap(ours, theirs, lab) -> dict:
    """Our misses (labels not matched within 0.05 m) that their predictions match, and our far
    false positives (farther than 0.10 m from every label, below the lowest included) where
    they predict nothing within 0.05 m; and the same the other way round."""
    from pcw import scoring
    ours, theirs = np.asarray(ours, float), np.asarray(theirs, float)
    kp_o, kl_o = scoring.classify(ours, lab)
    kp_t, kl_t = scoring.classify(theirs, lab)
    far_o = ours[np.isin(kp_o, ("far_fp", "below"))]
    far_t = theirs[np.isin(kp_t, ("far_fp", "below"))]

    def clear(z, other):
        return int(sum(not np.any(np.abs(other - x) <= 0.05 + 1e-9) for x in z))

    return {"miss_ours": int((kl_o != "tp").sum()), "miss_ours_theirs_hit": int(((kl_o != "tp")
            & (kl_t == "tp")).sum()), "far_ours": len(far_o), "far_ours_theirs_clear":
            clear(far_o, theirs), "miss_theirs": int((kl_t != "tp").sum()),
            "miss_theirs_ours_hit": int(((kl_t != "tp") & (kl_o == "tp")).sum()),
            "far_theirs": len(far_t), "far_theirs_ours_clear": clear(far_t, ours)}


def no_third(d, trees, cfg: dict, labels: dict):
    """The third NO tooth probability for pcw.no.cv_rows: their heat (largest within 5.5 cm of a
    tooth; their 1 cm bins are our rows) calibrated on the inner out of fold heat of the training
    trees and applied as the mean over the three inner models (matched, as no_cal's heat)."""
    from pcw import no, notooth
    cache = {}

    def third(seed, k, ntr, nte, dec, teeth):
        if seed not in cache:
            cache[seed] = {fs["fold"]: fs for fs in sets(trees, cfg, "std", [seed])}
        fs = cache[seed][k]
        if not (set(nte) <= set(fs["test"]) and set(ntr) <= set(fs["train"])):
            raise RuntimeError(f"NO fold {seed}/{k} is not the fold set {fs['name']}")
        h = fold_heat(fs, labels)
        raw_tr = {t: notooth.heat_score(h["tr"][t], teeth[t]) for t in ntr}
        raw_ti = [{t: notooth.heat_score(h[f"ti{j}"][t], teeth[t]) for t in nte}
                  for j in range(len(fs["inner"]))]
        return no.matched_probs(d, ntr, nte, teeth, raw_tr, raw_ti, {}, "matched")

    return third


# ------------------------------------------------------------------ stem
MEMBERS = ("c6", "c4", "jk")  # stem_c6, stem_c4 and their profile
STEM_GRID = [(a / 4, b / 4, (4 - a - b) / 4) for a in range(5) for b in range(5 - a)]
INNER_CFG = {"split": "standard", "n_folds": 3, "fi_group": "tree"}
HONLY = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 20,
         "l2_regularization": 1.0, "random_state": 0}  # their height only model (stem_final.py)


_STEM_FEAT: dict = {}


def _stem_trees(ids) -> dict:
    """Their stem fit arrays of the trees that have one (kept in memory once read)."""
    keys = ("sz", "sr", "srel", "H", "n_points", "z_crown")
    for t in ids:
        if t not in _STEM_FEAT:
            f = load_features(t)
            _STEM_FEAT[t] = None if f is None else {k: f[k] for k in keys}
    return {t: _STEM_FEAT[t] for t in ids if _STEM_FEAT[t] is not None}


def _jk_models(ids, st2):
    """Their corrected profile model (stem_diam) and height only model on these trees."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    sd, ev = vendored("stem_diam"), vendored("eval_stem_var")
    trees = _stem_trees(ids)
    refs = st2[st2.TreeID.isin(set(trees))][["TreeID", "Z", "D"]]
    x, y, _, _, _ = sd.train_rows(trees, refs)
    m8 = sd.model().fit(x, y)
    xh, yh = [], []
    for t, g in refs.groupby("TreeID"):
        xh.append(ev.honly_feats(trees[t], t, g.Z.to_numpy()))
        yh.append(g.D.to_numpy())
    mh = HistGradientBoostingRegressor(**HONLY).fit(np.vstack(xh), np.concatenate(yh))
    return m8, mh


def _jk_parts(models, tid):
    """(z, corrected profile, height only profile) of a tree on their grid."""
    sd, es, ev = vendored("stem_diam"), vendored("eval_stem"), vendored("eval_stem_var")
    t = _stem_trees([tid])[tid]
    z = es.grid(t, 0.5)
    f, dfit = sd.feats(t, tid, z)
    d8 = np.maximum(dfit + models[0].predict(f), 0.005)
    dh = np.maximum(models[1].predict(ev.honly_feats(t, tid, z)), 0.005)
    return z, d8, dh


def _jk_profile(parts, lam: float, iso: int):
    es = vendored("eval_stem")
    z, d8, dh = parts
    d = (1 - lam) * d8 + lam * dh
    return z, (es.iso_dec(d, np.ones(len(d))) if iso else d)


def _errors(z, d, h, ref):
    from pcw import scoring
    z, d = scoring.extend_above_top(z, d, h)
    return scoring.tree_errors(z, d, ref)


def jk_stem(train, st2, seed: int):
    """Their stem pipeline (v8c) fitted on the training trees (frame: TreeID, source, height):
    corrected profile blended with the height only model by lam and made non increasing (iso), lam
    and iso per source chosen as the author does (lowest mean square error of the source's trees at
    the evaluation heights, their grid) but on 3 inner folds of these trees. Returns a function
    tree -> (z, d) and the choice {source: (lam, iso)}."""
    lams = [float(v) for v in vendored("eval_stem_var").LAMS]
    from pcw import cv
    fold = cv.folds_for(train, INNER_CFG, seed)
    sse = {}
    for k in sorted(set(fold) - {-1}):
        a, b = train[fold != k], train[fold == k]
        models = _jk_models(list(a.TreeID), st2)
        for t, s, h in zip(b.TreeID, b.source, b.height):
            ref = st2[st2.TreeID == t]
            if t not in _stem_trees([t]) or not len(ref):
                continue
            parts = _jk_parts(models, t)
            for lam in lams:
                for iso in (0, 1):
                    e = _errors(*_jk_profile(parts, lam, iso), h, ref).e.to_numpy()
                    acc = sse.setdefault((s, lam, iso), [0.0, 0])
                    acc[0] += float(np.sum(e ** 2))
                    acc[1] += len(e)
    choice = {}
    for s in sorted({k[0] for k in sse}):
        mse = {(lam, iso): v[0] / max(v[1], 1) for (ss, lam, iso), v in sse.items() if ss == s}
        choice[s] = min(mse, key=lambda c: (mse[c], c))
    models = _jk_models(list(train.TreeID), st2)

    def predict(tid, source):
        lam, iso = choice.get(source, (0.0, 0))
        return _jk_profile(_jk_parts(models, tid), lam, iso)

    return predict, choice


def member_errors(train, held, labels: dict, weights, seed: int) -> pd.DataFrame:
    """Evaluation height errors (official rule, v2 labels) of the held out trees for the three
    members fitted on the training trees: c6 and c4 (FI and SE: the stem model with the q30 or
    the tracked radius, v1 labels; NO: the c4 model plus the offset of 3 inner folds or without),
    jk (jk_stem). labels: {"v1": (stem, branch), "v2": (stem, branch)}. Rows: member, TreeID,
    source, H, z, e."""
    from pcw import nostem, stemcand
    from pcw import stem as stem_mod
    (st1, br1), (st2, _) = labels["v1"], labels["v2"]
    ids = set(train.TreeID)
    s1, b1 = st1[st1.TreeID.isin(ids)], br1[br1.TreeID.isin(ids)]
    ours = {"c6": stem_mod.StemModel(**stemcand.STEM_KW, radius="q30").fit(train, s1, b1),
            "c4": stem_mod.StemModel(**stemcand.STEM_KW).fit(train, s1, b1)}
    no_fit, b3 = None, 0.0
    if (held.source == "NO").any():
        no_fit = nostem.c4_fit(train, labels)
        b3 = nostem.fit_offset(train, labels, weights, 3)
    jk, _ = jk_stem(train, st2, seed)
    rows = []
    for t, s, h in zip(held.TreeID, held.source, held.height):
        ref = st2[st2.TreeID == t]
        if not len(ref):
            continue
        prof = {}
        if s == "NO":
            z, d = nostem.profile(no_fit, "c4", t, h)
            prof["c6"] = (z, np.maximum(d + b3, stem_mod.D_FLOOR))
            prof["c4"] = (z, np.maximum(d, stem_mod.D_FLOOR))
        else:
            for name, m in ours.items():
                prof[name] = m.predict(s, h, tree_id=t)[1:]
        prof["jk"] = jk(t, s)
        errs = {name: _errors(z, d, h, ref) for name, (z, d) in prof.items()}
        zs = errs["c6"].z.to_numpy()
        for name, e in errs.items():
            if not np.array_equal(e.z.to_numpy(), zs):
                raise RuntimeError(f"{t}: {name} errors are not at the heights of c6")
            rows.append(e.assign(member=name, TreeID=t, source=s, H=h))
    return pd.concat(rows, ignore_index=True)


def tune_stem_weights(err: pd.DataFrame, weights) -> dict:
    """Per source the member weights (c6, c4, jk) on STEM_GRID with the lowest test weighted mean
    square error of the averaged profile (errors add with the weights); ties to the first."""
    out = {}
    for s, g in err.groupby("source"):
        wide = g.pivot_table(index=["TreeID", "z"], columns="member", values="e")
        e = wide[list(MEMBERS)].to_numpy()
        w = wide.index.get_level_values("TreeID").map(weights).to_numpy(float)
        mse = [float(np.sum(w * (e @ np.array(c)) ** 2) / np.sum(w)) for c in STEM_GRID]
        out[s] = STEM_GRID[int(np.argmin(mse))]
    return out


def stem_fold(trees, test, labels: dict, seed: int, k: int, fold) -> tuple:
    """One outer fold: member errors of the held out trees, and the member weights per source
    tuned on 3 inner folds of the training trees."""
    from pcw import cv, scoring
    w = scoring.test_weights(trees, test)
    tr, te = trees[fold != k], trees[fold == k]
    inner = cv.folds_for(tr, INNER_CFG, seed)
    import time
    t0 = time.time()
    errs = []
    for j in sorted(set(inner) - {-1}):
        errs.append(member_errors(tr[inner != j], tr[inner == j], labels, w, seed))
        print(f"stem repeat {seed} fold {k} inner {j}: {time.time() - t0:.0f} s", flush=True)
    wt = tune_stem_weights(pd.concat(errs, ignore_index=True), w)
    out = member_errors(tr, te, labels, w, seed).assign(repeat=seed, fold=k)
    return out, [{"repeat": seed, "fold": k, "source": s, "w_c6": c[0], "w_c4": c[1],
                  "w_jk": c[2]} for s, c in wt.items()]


# ------------------------------------------------------------------ report
GAIN_WHORL = {"FI": 0.003, "SE": 0.003, "NO": 0.005}
GAIN_STEM = 1e-4


def per_tree(scores: pd.DataFrame, variant: str, split: str, col: str = "f1_0.05") -> pd.Series:
    d = scores[(scores.variant == variant) & (scores.split == split)]
    return d.groupby("TreeID")[col].mean()


def whorl_table(scores: pd.DataFrame, source: str, split: str, weights=None) -> pd.DataFrame:
    """Per variant: F1 at the three tolerances (mean per tree, weighted for SE), pooled precision
    and recall at 0.05 m, F1 per repeat."""
    out = []
    for v, g in scores[scores.split == split].groupby("variant"):
        w = None if weights is None else g.TreeID.map(weights).to_numpy(float)
        row = {"variant": v}
        for tol in TOLS:
            row[f"F1 {tol:g}"] = float(np.average(g[f"f1_{tol:g}"], weights=w))
        tp, fp, fn = (float(np.average(g[c], weights=w)) for c in ("tp", "fp", "fn"))
        row["P"], row["R"] = tp / max(tp + fp, 1e-9), tp / max(tp + fn, 1e-9)
        row["per repeat"] = " ".join(
            f"{np.average(x['f1_0.05'], weights=None if weights is None else x.TreeID.map(weights)):.4f}"
            for _, x in g.groupby("repeat"))
        out.append(row)
    return pd.DataFrame(out).set_index("variant")


def whorl_rule(scores, source: str, split: str, cand: str, weights=None) -> dict:
    """The paired rule of a candidate against base on one split: per tree F1 at 0.05 m averaged
    over repeats; FI groups are trees (resampled), SE groups sites (trees resampled inside each
    site, the test site mix as weights)."""
    from pcw import io, scoring
    b, c = per_tree(scores, "base", split), per_tree(scores, cand, split)
    d = pd.DataFrame({"base": b, "cand": c.loc[b.index]})
    d["group"] = [io.group_of(t) for t in d.index]
    if weights is not None:
        d["weight"] = d.index.map(weights)
    return scoring.paired_group_test(d, GAIN_WHORL[source], strata=weights is not None)


def overlap_table(rows: pd.DataFrame, labels: dict, heights: dict, source: str, splits) -> dict:
    from pcw import submit
    tot = {}
    r = rows[(rows.source == source) & rows.split.isin(splits)]
    for (sp, rep, t), g in r.groupby(["split", "repeat", "TreeID"]):
        z = {v: submit.serialized_whorls({t: x.Z.dropna().to_numpy()}, {t: heights[t]})[t]
             for v, x in g.groupby("variant")}
        o = error_overlap(z["base"], z["alone"], labels[t])
        for k, val in o.items():
            tot[k] = tot.get(k, 0) + val
    return tot


def stem_variants(rows: pd.DataFrame, wts: pd.DataFrame) -> dict:
    """Error rows of c6, c4, jk, A3 (half c6, half c4) and ens (the inner tuned weights)."""
    key = ["repeat", "fold", "TreeID", "source", "H", "z"]
    wide = rows.pivot_table(index=key, columns="member", values="e").reset_index()
    out = {m: wide[key].assign(e=wide[m].to_numpy()) for m in MEMBERS}
    out["a3"] = wide[key].assign(e=0.5 * wide.c6.to_numpy() + 0.5 * wide.c4.to_numpy())
    w = wide.merge(wts, on=["repeat", "fold", "source"], how="left")
    if w[["w_c6", "w_c4", "w_jk"]].isna().any().any():
        raise RuntimeError("stem rows without tuned weights")
    out["ens"] = wide[key].assign(e=(w.w_c6 * w.c6 + w.w_c4 * w.c4 + w.w_jk * w.jk).to_numpy())
    return out


def paired_all(base: pd.DataFrame, cand: pd.DataFrame, n_boot: int = 4000, seed: int = 0) -> dict:
    """The stem rule over all sources at once: groups of every source resampled, pooled RMSE gain
    (base minus candidate), share of positive resamples, gain after removing the most favourable
    group (any source)."""
    from pcw import stemcand
    gain = stemcand.pooled_rmse(base) - stemcand.pooled_rmse(cand)
    rng = np.random.default_rng(seed)
    tb = tc = tn = 0.0
    for s in sorted(set(base.index.get_level_values("source"))):
        b, c = base.xs(s, level="source"), cand.xs(s, level="source")
        idx = rng.integers(0, len(b), size=(n_boot, len(b)))
        tb = tb + b.sse.to_numpy()[idx].sum(axis=1)
        tc = tc + c.sse.to_numpy()[idx].sum(axis=1)
        tn = tn + b.wn.to_numpy()[idx].sum(axis=1)
    boot = np.sqrt(tb / tn) - np.sqrt(tc / tn)
    drops = {g: stemcand.pooled_rmse(base.drop(g)) - stemcand.pooled_rmse(cand.drop(g))
             for g in base.index}
    worst = min(drops, key=drops.get)
    out = {"gain": gain, "share": float((boot > 0).mean()), "drop_gain": drops[worst],
           "drop_group": "/".join(worst)}
    out["pass"] = bool(gain >= GAIN_STEM - 1e-12 and out["share"] >= stemcand.MIN_SHARE
                       and drops[worst] >= GAIN_STEM - 1e-12)
    return out


def stem_lines(source: str, trees, labels: dict, heights: dict, weights, seed: int = 0,
               swap_radius: str | None = None) -> tuple:
    """The stem file lines of the test trees of one source (FI or SE) from the member average fitted
    on all training trees: member weights tuned on 3 inner folds of the training trees (as in the
    CV), c6 and c4 dense profiles (stem model with the q30 and the tracked radius, v1 labels), their
    profile interpolated onto the c6 heights (the evaluation heights are grid points of both).
    swap_radius: also the lines of the same average with the c6 member's radius replaced (for
    example joint, pcw.jointstem), the weights kept.
    Returns (lines, weights (c6, c4, jk), the c6 lines for the reproduction check, the swapped
    lines or None)."""
    from pcw import cv, stemcand, submit
    from pcw import stem as stem_mod
    (st1, br1), (st2, _) = labels["v1"], labels["v2"]
    inner = cv.folds_for(trees, INNER_CFG, seed)
    errs = [member_errors(trees[inner != j], trees[inner == j], labels, weights, seed)
            for j in sorted(set(inner) - {-1})]
    wt = tune_stem_weights(pd.concat(errs, ignore_index=True), weights)[source]
    names = [t for t in heights if _source(t) == source]
    q30 = stem_mod.StemModel(**stemcand.STEM_KW, radius="q30").fit(trees, st1, br1)
    track = stem_mod.StemModel(**stemcand.STEM_KW).fit(trees, st1, br1)
    d6 = submit.predict_trees(q30, names, heights)[1]
    d4 = submit.predict_trees(track, names, heights)[1]
    jk, _ = jk_stem(trees, st2, seed)
    ds = None
    if swap_radius is not None:
        ds = submit.predict_trees(stem_mod.StemModel(**stemcand.STEM_KW, radius=swap_radius)
                                  .fit(trees, st1, br1), names, heights)[1]
    prof, swapped = {}, {}
    for t in names:
        z = d6[t][0]
        if not np.allclose(d4[t][0], z) or (ds is not None and not np.allclose(ds[t][0], z)):
            raise ValueError(f"{t}: member profiles on different grids")
        zj, dj = jk(t, source)
        rest = wt[1] * d4[t][1] + wt[2] * np.interp(z, zj, dj)
        prof[t] = (z, wt[0] * d6[t][1] + rest)
        if ds is not None:
            swapped[t] = (z, wt[0] * ds[t][1] + rest)

    def lines(p):
        text = submit.format_stem(p).to_csv(index=False)
        return [x for x in text.splitlines()[1:] if _source(x.split(",")[0]) == source]

    return lines(prof), wt, lines(d6), lines(swapped) if ds is not None else None


def _source(tid: str) -> str:
    from pcw import io as pio
    return pio.source_from_name(tid)


def final_whorls(m, src: dict, branch, source: str, heat: dict, heights: dict, grid=ENS_GRID) -> tuple:
    """Whorls of the test trees of source (heights: tree to top) from the final model m with the
    member's heat blended in (pcw.gates.with_ensemble: the blend weight and the other settings tuned
    on the inner components of the training trees, then the tree shift and localisation refitted).
    heat: pcw.ensemble.fold_heat of the final set (tr: inner out of fold heat, te: the test trees).
    Returns ({tree: whorl heights}, the settings of the source)."""
    from pcw import gates
    comps = {t: m._components(m.models, t, source) for t in heights}
    v = gates.with_ensemble({"model": m, "test": comps}, src, branch, source, heat, grid)
    out = {t: np.asarray(v.predict_whorls(source, h, t), float) for t, h in heights.items()}
    return out, dict(v.params_by_source[source])
