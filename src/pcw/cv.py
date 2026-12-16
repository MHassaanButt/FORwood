"""Grouped cross validation and score aggregation."""
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from pcw import io, scoring, submit


def assign_folds(trees: pd.DataFrame, n_splits: int, seed: int, fi_group: str = "tree"):
    """Fold index per tree. Stratified by source, groups never split across folds."""
    groups = trees["TreeID"].map(lambda t: io.group_of(t, fi_group)).to_numpy()
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(trees), -1)
    for k, (_, te) in enumerate(skf.split(trees, trees["source"], groups)):
        fold[te] = k
    return fold


def se_site_folds(trees: pd.DataFrame):
    """Leave one SE site out: SE trees get the index of their site, all others -1 (always train)."""
    sites = sorted({t.split("_")[0] for t, s in zip(trees.TreeID, trees.source) if s == "SE"})
    return np.array([sites.index(t.split("_")[0]) if s == "SE" else -1
                     for t, s in zip(trees.TreeID, trees.source)])


def se_within_folds(trees: pd.DataFrame, n_splits: int, seed: int, fi_group: str = "tree"):
    """FI and NO trees as in assign_folds; SE trees regrouped by tree and stratified by site, so
    the training folds hold trees of the held out trees' own sites (as for the SE test trees)."""
    fold = assign_folds(trees, n_splits, seed, fi_group)
    se = np.flatnonzero((trees["source"] == "SE").to_numpy())
    if len(se) >= n_splits:
        sites = trees["TreeID"].iloc[se].str.split("_").str[0].to_numpy()
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # sites with fewer trees than folds
            for k, (_, te) in enumerate(skf.split(se, sites)):
                fold[se[te]] = k
    return fold


def folds_for(trees, cfg: dict, seed: int):
    """Fold index per tree for the configured split (standard, se_loso or se_within)."""
    split = cfg.get("split", "standard")
    if split == "se_loso":
        return se_site_folds(trees)
    if split == "se_within":
        return se_within_folds(trees, cfg["n_folds"], seed, cfg.get("fi_group", "tree"))
    if split != "standard":
        raise ValueError(f"unknown split {split}")
    return assign_folds(trees, cfg["n_folds"], seed, cfg.get("fi_group", "tree"))


def collect(model_factory, trees, stem, branch, cfg: dict):
    """Out of fold predictions scored per tree, after the round trip through the submission
    files (submit.serialized_whorls and serialized_stem), so the CV scores what the zip holds.

    Returns whorl counts, stem counts, whorl predictions, official grid stem predictions and the
    predictions at every labelled stem height.
    """
    tols = [cfg["tolerance"], *cfg.get("extra_tolerances", [])]
    wrows, srows, wpred, spred, points, orows = [], [], [], [], [], []
    for seed in cfg["seeds"]:
        fold = folds_for(trees, cfg, seed)
        for k in sorted(set(fold) - {-1}):
            tr, te = trees[fold != k], trees[fold == k]
            combs = {}  # the comb of the official Skill, tuned on the training trees of this fold
            for s in scoring.SOURCES:
                ts = tr[tr.source == s]
                if len(ts):
                    combs[s] = scoring.tune_comb(
                        list(ts.height), [branch.loc[branch.TreeID == t, "Z"].to_numpy()
                                          for t in ts.TreeID])
            model = model_factory().fit(tr, stem[stem.TreeID.isin(tr.TreeID)],
                                        branch[branch.TreeID.isin(tr.TreeID)])
            for t, s, h in zip(te.TreeID, te.source, te.height):
                wz, sz, sd = model.predict(s, h, tree_id=t)
                sz, sd = scoring.extend_above_top(sz, sd, h)
                # score what the zip would hold (Task 39): rounded, clipped, read back
                wz = submit.serialized_whorls({t: wz}, {t: h})[t]
                sz, sd = submit.serialized_stem({t: (sz, sd)})[t]
                tz = branch.loc[branch.TreeID == t, "Z"].to_numpy()
                for tol in tols:
                    wrows.append({"repeat": seed, "TreeID": t, "source": s, "tol": tol,
                                  **scoring.whorl_counts(wz, tz, tol, cfg.get("matching", "optimal"))})
                ref = stem[stem.TreeID == t]
                pz = ref["Z"].to_numpy()
                points += [(seed, t, s, z_, d_, p_) for z_, d_, p_ in
                           zip(pz, ref["D"].to_numpy(), np.interp(pz, sz, sd))]
                og = scoring.official_grid(h)
                for grid, (gz, gd) in {"dense": (sz, sd),
                                       "official": (og, np.interp(og, sz, sd))}.items():
                    srows.append({"repeat": seed, "TreeID": t, "source": s, "grid": grid,
                                  **scoring.stem_counts(gz, gd, ref["Z"], ref["D"])})
                wpred += [(seed, t, i + 1, z) for i, z in enumerate(np.sort(wz))]
                ref_off = stem[stem.TreeID == t]
                e = scoring.stem_errors(sz, sd, ref_off["Z"], ref_off["D"]) if len(ref_off) \
                    else np.empty(0)
                c = combs.get(s)
                orows.append({"repeat": seed, "TreeID": t, "source": s,
                              "f1": scoring.tree_f1(wz, tz),
                              **{f"f1_tol{tol:g}": scoring.tree_f1(wz, tz, tol)
                                 for tol in cfg.get("extra_tolerances", [])},
                              "f1_comb": scoring.tree_f1(scoring.comb(h, c["start"], c["spacing"]),
                                                          tz) if c else np.nan,
                              "stem_sq": float((e**2).sum()), "stem_n": len(e),
                              "stem_err": float(e.sum())})
                og_d = np.interp(og, sz, sd)
                spred += [(seed, t, z, d) for z, d in zip(og, og_d)]
    return (pd.DataFrame(wrows), pd.DataFrame(srows),
            pd.DataFrame(wpred, columns=["repeat", "TreeID", "whorl_number", "Z"]),
            pd.DataFrame(spred, columns=["repeat", "TreeID", "Z", "D"]),
            pd.DataFrame(points, columns=["repeat", "TreeID", "source", "Z", "D_true", "D_pred"]),
            pd.DataFrame(orows))


def test_weights(trees: pd.DataFrame, test_mix: dict) -> pd.Series:
    """Weight per source so that the trees match the test mix: n_test / n_train."""
    n = trees["source"].value_counts()
    return pd.Series({s: test_mix[s] / n[s] for s in test_mix})


def summarise(wc: pd.DataFrame, sc: pd.DataFrame, cfg: dict, trees: pd.DataFrame, off=None):
    """Metrics per repeat for all trees, each source and the test mix, then mean and spread.

    Whorl metrics without a suffix are means over trees (the official way). The _pooled ones
    sum TP, FP and FN over trees first.
    """
    sw = test_weights(trees, cfg["test_mix"])
    scopes = {"all": None, **{s: s for s in io.SOURCES}, "testmix": "mix", "SE_lt15": "short"}
    short = set(trees.TreeID[(trees.source == "SE") & (trees.height < 15.0)])
    rows = []
    for rep in sorted(wc.repeat.unique()):
        for scope, key in scopes.items():
            def pick(df, rep=rep, key=key):
                d = df[df.repeat == rep]
                if key in io.SOURCES:
                    d = d[d.source == key]
                if key == "short":
                    d = d[d.TreeID.isin(short)]
                w = d.source.map(sw).to_numpy() if key == "mix" else None
                return d, w
            for tol in [cfg["tolerance"], *cfg.get("extra_tolerances", [])]:
                d, w = pick(wc[wc.tol == tol])
                tree = scoring.whorl_scores_per_tree(d, w)
                pooled = scoring.whorl_scores(d, w)
                if tol == cfg["tolerance"]:
                    rows += [(rep, scope, k, v) for k, v in tree.items()]
                    rows += [(rep, scope, f"{k}_pooled", v) for k, v in pooled.items()]
                else:
                    rows.append((rep, scope, f"f1_tol{tol:g}", tree["f1"]))
                    rows.append((rep, scope, f"f1_pooled_tol{tol:g}", pooled["f1"]))
            for grid in ("dense", "official"):
                d, w = pick(sc[sc.grid == grid])
                for k, v in scoring.stem_scores(d, w).items():
                    rows.append((rep, scope, f"stem_{k}_{grid}", v))
    if off is not None and len(off):
        rows += official_rows(off)
    long = pd.DataFrame(rows, columns=["repeat", "scope", "metric", "value"])
    agg = long.groupby(["scope", "metric"])["value"].agg(["mean", "std"]).reset_index()
    return long, agg


def official_rows(off: pd.DataFrame) -> list:
    """Official metrics per repeat: mean F1, comb F1 and Skill per source, overall Skill (mean of
    the source Skills), pooled stem RMSE and bias per source and over all trees. off_f1_tol<t>:
    the official F1 at another tolerance (predictions more than t above the top label ignored)."""
    rows = []
    for rep, d in off.groupby("repeat"):
        skills = []
        for s in scoring.SOURCES:
            g = d[d.source == s]
            if not len(g):
                continue
            f1, comb = float(g.f1.mean()), float(g.f1_comb.mean())
            sk = scoring.skill(f1, comb)
            skills.append(sk)
            rows += [(rep, s, "off_f1", f1), (rep, s, "off_comb_f1", comb), (rep, s, "off_skill", sk)]
            rows += [(rep, s, f"off_{c}", float(g[c].mean())) for c in g.columns
                     if c.startswith("f1_tol")]
        for scope, g in [("all", d)] + [(s, d[d.source == s]) for s in scoring.SOURCES]:
            n = g.stem_n.sum()
            if n:
                rows += [(rep, scope, "off_stem_rmse", float(np.sqrt(g.stem_sq.sum() / n))),
                         (rep, scope, "off_stem_bias", float(g.stem_err.sum() / n))]
        if len(skills) == len(scoring.SOURCES):
            rows.append((rep, "all", "off_skill", float(np.mean(skills))))
    return rows


def rescore(pred: pd.DataFrame, trees, branch, cfg: dict, tols=(scoring.TOL,), combs=None):
    """Saved out of fold whorls (repeat, TreeID, Z) scored again by the official rule after the
    round trip through the branch file (submit.serialized_whorls), the same
    at every tolerance. One row per repeat and tree: source, f1_tol<t> per tolerance (a tree
    without predictions scores 0) and f1_comb, the comb tuned at the official tolerance on the
    training trees of the tree's fold. The folds are rebuilt from cfg (split, n_folds, fi_group).
    combs: a dict to share the tuned combs between runs of one split; filled here."""
    labels = {t: np.sort(g.Z.to_numpy()) for t, g in branch.groupby("TreeID")}
    combs = {} if combs is None else combs
    rows = []
    for seed in sorted(pred.repeat.unique()):
        fold = folds_for(trees, cfg, seed)
        byt = {t: g.Z.to_numpy() for t, g in pred[pred.repeat == seed].groupby("TreeID")}
        hh = dict(zip(trees.TreeID, trees.height))
        byt = submit.serialized_whorls(byt, {t: hh[t] for t in byt})  # as the zip holds them
        for k in sorted(set(fold) - {-1}):
            tr, te = trees[fold != k], trees[fold == k]
            for s in scoring.SOURCES:
                ts = tr[tr.source == s]
                if (seed, k, s) not in combs and len(ts):
                    combs[(seed, k, s)] = scoring.tune_comb(list(ts.height),
                                                             [labels[t] for t in ts.TreeID])
            for t, s, h in zip(te.TreeID, te.source, te.height):
                c = combs.get((seed, k, s))
                rows.append({"repeat": seed, "TreeID": t, "source": s,
                             "f1_comb": scoring.tree_f1(scoring.comb(h, c["start"], c["spacing"]),
                                                         labels[t]) if c else np.nan,
                             **{f"f1_tol{tol:g}": scoring.tree_f1(byt.get(t), labels[t], tol)
                                for tol in tols}})
    return pd.DataFrame(rows)


def rescored_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Per repeat and scope (each source, and all): mean F1 at every tolerance, the comb F1 and
    the Skill at the official tolerance. The Skill of all is the mean of the source Skills; its
    F1 columns are the means over all trees."""
    f = f"f1_tol{scoring.TOL:g}"
    out = []
    for rep, d in rows.groupby("repeat"):
        skills = []
        for s in scoring.SOURCES:
            g = d[d.source == s]
            if not len(g):
                continue
            m = g.drop(columns=["repeat", "TreeID", "source"]).mean()
            skills.append(scoring.skill(float(m[f]), float(m.f1_comb)))
            out.append({"repeat": rep, "scope": s, "skill": skills[-1], **m.to_dict()})
        m = d.drop(columns=["repeat", "TreeID", "source"]).mean()
        out.append({"repeat": rep, "scope": "all", **m.to_dict(),
                    "skill": float(np.mean(skills)) if len(skills) == len(scoring.SOURCES)
                    else np.nan})
    return pd.DataFrame(out).set_index(["repeat", "scope"])
