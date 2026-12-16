"""Local official score (v2 rules) of out of fold predictions, with the comb tuned inside the folds.

usage: python scripts/score_official.py --whorl_run whorl_v3 --stem_run stem_v4 --root dataset
                                        [--tag text] [--out results/audit/official_local.txt]

The folds of the whorl run are rebuilt from its config. In each training fold the comb (start and
spacing per source) is tuned on the training trees and applied to the held out trees. Reports per
source and overall: comb F1, model F1 and Skill as mean (spread) over repeats, and the pooled stem
RMSE of the stem run. The labels come from the --root folder, so v1 and v2 can be compared.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import cv, dataversion, io, scoring


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--whorl_run", required=True)
    ap.add_argument("--stem_run", default=None)
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results/audit/official_local.txt")
    a = ap.parse_args()
    version = dataversion.use(a.root)
    cfg = json.loads(Path(f"results/runs/{a.whorl_run}.json").read_text())["config"]
    trees, stem, branch, _ = io.load_train(a.root)
    labels = {t: np.sort(g.Z.to_numpy()) for t, g in branch.groupby("TreeID")}
    h = dict(zip(trees.TreeID, trees.height))
    pred = pd.read_csv(f"results/oof/{a.whorl_run}/whorls.csv", dtype={"TreeID": str})
    rows, params = [], []
    for seed in cfg["seeds"]:
        fold = cv.folds_for(trees, cfg, seed)
        pr = pred[pred.repeat == seed]
        byt = {t: g.Z.to_numpy() for t, g in pr.groupby("TreeID")}
        for k in sorted(set(fold) - {-1}):
            tr, te = trees[fold != k], trees[fold == k]
            for s in scoring.SOURCES:
                ts = list(tr.TreeID[tr.source == s])
                if not ts:
                    continue
                best = scoring.tune_comb([h[t] for t in ts], [labels[t] for t in ts])
                params.append({"repeat": seed, "fold": k, "source": s, **best})
                for t in te.TreeID[te.source == s]:
                    c = scoring.comb(h[t], best["start"], best["spacing"])
                    rows.append({"repeat": seed, "TreeID": t, "source": s,
                                 "f1_model": scoring.tree_f1(byt.get(t), labels[t]),
                                 "f1_comb": scoring.tree_f1(c, labels[t])})
    df = pd.DataFrame(rows)
    per = df.groupby(["repeat", "source"])[["f1_model", "f1_comb"]].mean()
    per["skill"] = [scoring.skill(m, c) for m, c in zip(per.f1_model, per.f1_comb)]
    overall = per.groupby("repeat").skill.mean()
    lines = [f"local official score, whorls {a.whorl_run}, stem {a.stem_run}, labels {Path(a.root).name} "
             f"({version}) {a.tag}".rstrip(),
             f"{'source':8s} {'comb F1':>16s} {'model F1':>16s} {'Skill':>16s}"]
    for s in scoring.SOURCES:
        g = per.xs(s, level="source")
        lines.append(f"{s:8s} " + " ".join(f"{g[c].mean():8.4f} ({g[c].std():.4f})"
                                          for c in ("f1_comb", "f1_model", "skill")))
    lines.append(f"{'overall':8s} {'':16s} {'':16s} {overall.mean():8.4f} ({overall.std():.4f})")
    pm = pd.DataFrame(params).groupby("source")[["start", "spacing", "f1"]].median()
    lines.append("comb parameters, median over folds: " + "; ".join(
        f"{s} start {r.start:.2f} m spacing {r.spacing:.2f} m" for s, r in pm.iterrows()))
    if a.stem_run:
        sp = pd.read_csv(f"results/oof/{a.stem_run}/stem_official_grid.csv", dtype={"TreeID": str})
        reps = []
        for seed in sorted(sp.repeat.unique()):
            p = {t: (g.Z.to_numpy(), g.D.to_numpy()) for t, g in sp[sp.repeat == seed].groupby("TreeID")}
            reps.append({"all": scoring.stem_rmse(p, stem, list(trees.TreeID)),
                         **{s: scoring.stem_rmse(p, stem, list(trees.TreeID[trees.source == s]))
                            for s in scoring.SOURCES}})
        r = pd.DataFrame(reps)
        lines.append("stem RMSE pooled over evaluation heights: " + ", ".join(
            f"{c} {r[c].mean():.4f} ({r[c].std():.4f})" for c in ("all", *scoring.SOURCES)))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    with open(a.out, "a") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
