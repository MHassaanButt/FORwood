"""Cross validation table of the entry's configuration, from the saved held out rows of the
ensemble runs (scripts/ensemble.py whorl, no and stem write them to cache/tmp/t41).

usage: python scripts/cv_summary.py [--rows cache/tmp/t41] [--no_rows cache/tmp/no28/t41_nocv_rows.csv]
                                   [--out results/review/cv_ens2.txt]

Whorls, standard split (5 folds, repeats 0 to 2; FI grouped by tree, SE by site, NO by plot): FI the
final model settings with the threshold fixed at 0.37 (variant base), SE the member blend (variant
ens), NO the context decoder (context_matched@1). Official F1 at 0.05 m per tree after the branch file
round trip, precision and recall, the comb F1 (start and spacing tuned on the fold's training trees of
the source; NO rows carry it from scripts/no_cv.py) and Skill = (F1 - comb) / (1 - comb) from the source means, as the leaderboard computes
it; mean and standard deviation over repeats. Stem, standard split repeats 0 to 9, the official rule
(evaluation heights within each reference profile, no extension) with the training trees weighted to
the test heights: FI the member average with weights tuned on inner folds, SE and NO c6.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import cv, dataversion, ensemble, io, scoring, stemcand

CONFIG = Path("configs/whorl_v10c.yaml")
VARIANT = {"FI": "base", "SE": "ens"}
NO_DECODER = "context_matched@1"


def whorl_rows(rows: Path, no_rows: Path, trees, branch) -> pd.DataFrame:
    cfg = yaml.safe_load(CONFIG.read_text())
    w = pd.read_csv(rows / "whorl_rows.csv", dtype={"TreeID": str})
    w = w[(w.split == "std")]
    labels = {t: np.sort(g.Z.to_numpy()) for t, g in branch.groupby("TreeID")}
    hh = dict(zip(trees.TreeID, trees.height))
    out, combs = [], {}
    for s, v in VARIANT.items():
        sub = w[(w.variant == v) & (w.source == s)]
        sc = pd.DataFrame(ensemble.tree_scores(sub.assign(variant=v), labels, hh))
        rs = cv.rescore(sub[["repeat", "TreeID", "Z"]].dropna(), trees, branch,
                        {**cfg, "split": "standard"}, combs=combs)
        rs = rs[rs.source == s][["repeat", "TreeID", "f1_comb"]]
        sc = sc.merge(rs, on=["repeat", "TreeID"], how="left")
        if sc.f1_comb.isna().any():
            raise RuntimeError(f"{s}: trees without a comb score")
        out.append(sc.assign(source=s))
    no = pd.read_csv(no_rows, dtype={"TreeID": str})
    no = no[no.decoder == NO_DECODER]
    if no.empty:
        raise RuntimeError(f"no {NO_DECODER} rows in {no_rows}")
    out.append(pd.DataFrame({"repeat": no.repeat, "TreeID": no.TreeID, "source": "NO",
                             "f1_0.05": no.f1, "f1_comb": no.f1_comb, "tp": np.nan,
                             "fp": np.nan, "fn": np.nan}))
    return pd.concat(out, ignore_index=True)


def whorl_table(d: pd.DataFrame) -> list:
    lines = ["WHORLS  standard split, repeats 0 to 2, official F1 at 0.05 m (mean over trees)",
             (f"{'source':6} {'trees':>5} {'F1':>7} {'P':>7} {'R':>7} {'comb F1':>8} {'Skill':>7} "
              f"{'Skill sd':>8}  per repeat Skill")]
    skills = {}
    for s in ("FI", "SE", "NO"):
        g = d[d.source == s]
        per = []
        for _, r in g.groupby("repeat"):
            per.append(scoring.skill(r["f1_0.05"].mean(), r.f1_comb.mean()))
        skills[s] = per
        f1, comb = g.groupby("repeat")["f1_0.05"].mean().mean(), g.groupby("repeat").f1_comb.mean().mean()
        if g.tp.notna().all():
            tp, fp, fn = (g.groupby("repeat")[c].sum() for c in ("tp", "fp", "fn"))
            p, r_ = float((tp / (tp + fp)).mean()), float((tp / (tp + fn)).mean())
            pr = f"{p:7.4f} {r_:7.4f}"
        else:
            pr = f"{'':>7} {'':>7}"
        lines.append(f"{s:6} {g.TreeID.nunique():5d} {f1:7.4f} {pr} {comb:8.4f} {np.mean(per):7.4f} "
                     f"{np.std(per):8.4f}  " + " ".join(f"{x:.4f}" for x in per))
    overall = np.mean([np.mean(v) for v in skills.values()])
    per_rep = np.mean(np.array(list(skills.values())), axis=0)
    lines.append(f"Skill, mean of the three sources: {overall:.4f} (sd over repeats {np.std(per_rep):.4f})")
    lines.append("P and R are pooled over the trees of a repeat (sum of matches); NO rows were saved "
                 "with F1 only.")
    return lines


def stem_table(rows: Path, trees) -> list:
    r = pd.read_csv(rows / "stem_rows.csv", dtype={"TreeID": str})
    wts = pd.read_csv(rows / "stem_weights.csv")
    var = ensemble.stem_variants(r, wts)
    laz = Path("dataset/test/laz")
    test = pd.DataFrame({"TreeID": [p.stem for p in sorted(laz.glob("*.laz"))]})
    test["source"] = test.TreeID.map(io.source_from_name)
    test["height"] = [io.tree_height(laz / f"{t}.laz") for t in test.TreeID]
    w = scoring.test_weights(trees, test)
    tabs = {v: stemcand.group_table(e, w) for v, e in var.items()}
    entry = stemcand.swap(tabs["c6"], tabs["ens"], "FI")
    lines = ["", ("STEM  standard split, repeats 0 to 9, official rule, training trees weighted to the "
                  "test heights; RMSE in m"),
             f"{'model':28} {'pooled':>8} {'FI':>8} {'SE':>8} {'NO':>8}"]
    for name, tab in (("entry (FI average, SE/NO c6)", entry), ("c6 alone", tabs["c6"])):
        vals = [stemcand.pooled_rmse(tab)] + [
            stemcand.pooled_rmse(tab.xs(s, level="source", drop_level=False)) for s in ("FI", "SE", "NO")]
        lines.append(f"{name:28} " + " ".join(f"{x:8.5f}" for x in vals))
    e = pd.concat([var["ens"][var["ens"].source == "FI"], var["c6"][var["c6"].source != "FI"]])
    ww = e.TreeID.map(w).to_numpy(float)
    per = [float(np.sqrt(np.sum(ww[m] * e.e.to_numpy()[m] ** 2) / np.sum(ww[m])))
           for m in (e.repeat == k for k in sorted(e.repeat.unique()))]
    lines.append(f"entry pooled RMSE per repeat: mean {np.mean(per):.5f}, sd {np.std(per):.5f}; bias "
                 f"{float(np.sum(ww * e.e) / np.sum(ww)):+.5f} m")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="cache/tmp/t41")
    ap.add_argument("--no_rows", default="cache/tmp/no28/t41_nocv_rows.csv",
                    help="NO rows of scripts/no_cv.py (context_matched@1)")
    ap.add_argument("--out", default="results/review/cv_ens2.txt")
    a = ap.parse_args()
    dataversion.use("dataset")
    trees, _, branch, _ = io.load_train("dataset")
    rows = Path(a.rows)
    lines = whorl_table(whorl_rows(rows, Path(a.no_rows), trees, branch)) + stem_table(rows, trees)
    text = "\n".join(lines)
    Path(a.out).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n")
    Path(a.out).chmod(0o600)
    print(text)


if __name__ == "__main__":
    main()
