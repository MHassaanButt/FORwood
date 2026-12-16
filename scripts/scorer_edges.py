"""The edges of the official scorer through the serialized scoring path (Task 42 part A).

usage: python scripts/scorer_edges.py [--out results/audit/task42_scorer.txt]

Runs the edge cases (a prediction 5 cm below the sole or the lowest label, +5 and +6 cm above the
top label, a two label rematch, an uncovered stem height) through submit.serialized_whorls and
scoring.tree_f1 (stem: scoring.tree_errors) under our reading and the strict bottom reading
(scoring.tree_f1_strict_below), quotes the rule text, and counts the CV predictions within 5 cm
below the lowest label of their tree: FI p34fi_thr37 and SE g29base (standard repeats 0 to 2, the
saved runs in cache/tmp/se_runs), NO context_matched@1 (the Task 42 tooth cache).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, io, scoring, submit

RULES = Path("notes/lb/evaluation_v2.txt")
QUOTES = (
    ("A prediction counts as correct (a true positive) if it lies within ±5 cm of a reference whorl; "
    "the matching finds the largest possible number of such pairs."),
    ("When several pairings are possible, the scorer first finds the largest number of pairs within ±5 "
    "cm, and among those the one with the smallest total height error, so adding or removing one "
    "prediction cannot shift the other pairs."),
    ("Above the tree's top label: predictions more than 5 cm above a tree's highest reference whorl are "
    "ignored, because the trees are only labelled up to that height."),
    ("Below: there is no lower limit, so predictions below the lowest reference whorl count as false "
    "positives."),
    ("at an evaluation height your profile doesn't cover, your diameter counts as 0, so the error is the "
    "full reference diameter."),
)
RUNS = {"FI": "p34fi_thr37", "SE": "g29base"}


def f1(pred, lab, strict=False, top=30.0):
    z = submit.serialized_whorls({"t": np.asarray(pred, float)}, {"t": top})["t"]
    return (scoring.tree_f1_strict_below if strict else scoring.tree_f1)(z, lab)


def cases() -> list:
    out = []
    for name, pred, lab in (
            ("5 cm below the sole label", [4.95], [5.0]),
            ("6 cm below the sole label", [4.94], [5.0]),
            ("5 cm below the lowest of 3 labels", [4.95, 5.3, 5.6], [5.0, 5.3, 5.6]),
            ("+5 cm above the top label, top label free", [5.0, 5.35], [5.0, 5.3]),
            ("+5 cm above the top label, top label taken", [5.0, 5.3, 5.35], [5.0, 5.3]),
            ("+6 cm above the top label", [5.0, 5.3, 5.36], [5.0, 5.3]),
            ("rematch: one prediction 5.03, labels 5.00 and 5.07", [5.03], [5.0, 5.07]),
            ("rematch: 4.98 added, 5.03 moves to 5.07", [4.98, 5.03], [5.0, 5.07])):
        err = scoring.match_whorls(submit.serialized_whorls({"t": np.array(pred)}, {"t": 30.0})["t"],
                                   np.array(lab), scoring.TOL)
        out.append(f"  {name:52s} pred {pred} labels {lab}: F1 ours {f1(pred, lab):.4f}, strict "
                   f"{f1(pred, lab, True):.4f}; matched errors {np.round(np.sort(err), 4).tolist()}")
    ref = pd.DataFrame({"Z": [0.3, 10.2], "D": [0.30, 0.10]})
    z = np.array([1.0, 9.5])
    e = scoring.tree_errors(z, np.interp(z, ref.Z, ref.D), ref)
    out.append("  stem, reference 0.3 to 10.2 m, profile 1.0 to 9.5 m: errors at "
               + ", ".join(f"{a:g} m {b:+.4f}" for a, b in zip(e.z, e.e) if abs(b) > 1e-4)
               + " (the full reference D; every covered height 0)")
    return out


def lowest_below(z, lab) -> tuple:
    """Predictions within 5 cm below the lowest label (L1 - 0.05 <= z < L1), how many of those the
    official matching pairs, and the matched count of the tree."""
    z, lab = np.asarray(z, float), np.sort(np.asarray(lab, float))
    near = (z < lab[0]) & scoring.within(lab[0] - z, scoring.TOL)
    i, _, kind = scoring.pairs(z, lab)
    tp = i[kind == "tp"]
    return int(near.sum()), int(near[tp].sum()), len(tp)


def cv_counts() -> pd.DataFrame:
    trees, _, branch, _ = io.load_train("dataset")
    hh = dict(zip(trees.TreeID, trees.height))
    labs = {t: np.sort(g.Z.to_numpy()) for t, g in branch.groupby("TreeID")}
    rows = []
    for source, tag in RUNS.items():
        ids = trees.TreeID[trees.source == source].tolist()
        for r in (0, 1, 2):
            run = pd.read_csv(Path("cache/tmp/se_runs") / f"{tag}_std_s{r}.csv", dtype={"TreeID": str})
            got = {t: g.Z.dropna().to_numpy() for t, g in run.groupby("TreeID")}
            for t in ids:
                z = submit.serialized_whorls({t: got.get(t, np.empty(0))}, {t: hh[t]})[t]
                rows.append(_rec(source, r, t, z, labs[t]))
    teeth = pd.read_csv("cache/tmp/t42/no_teeth.csv", dtype={"TreeID": str})
    thr = pd.read_csv("cache/tmp/t42/no_folds.csv").set_index(["repeat", "fold"]).thr
    for (r, k, t), g in teeth[teeth.role == "test"].groupby(["repeat", "fold", "TreeID"]):
        z = g.z.to_numpy()[g.p.to_numpy() > thr[(r, k)]]
        z = submit.serialized_whorls({t: z}, {t: hh[t]})[t]
        rows.append(_rec("NO", r, t, z, labs[t]))
    return pd.DataFrame(rows)


def _rec(source, r, t, z, lab) -> dict:
    n, m, tp = lowest_below(z, lab)
    return {"source": source, "repeat": r, "TreeID": t, "n_pred": len(z), "tp": tp, "below5": n,
            "below5_matched": m, "f1": scoring.tree_f1(z, lab),
            "f1_strict": scoring.tree_f1_strict_below(z, lab)}


def uncovered() -> tuple:
    """Evaluation heights of the training references outside [0, top of our written profile]."""
    trees, stem, _, _ = io.load_train("dataset")
    n, out = 0, 0
    for t, h in zip(trees.TreeID, trees.height):
        ref = stem[stem.TreeID == t].sort_values("Z")
        ev = scoring.eval_heights(ref.Z.iloc[0], ref.Z.iloc[-1])
        sz = submit.official_profile(np.array([0.0, h]), np.array([0.3, 0.01]), h)[0]
        n += len(ev)
        out += int(np.sum((ev < sz.min() - 1e-9) | (ev > round(float(sz.max()), 4) + 1e-9)))
    return n, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/audit/task42_scorer.txt")
    a = ap.parse_args()
    dataversion.use("dataset")
    text = RULES.read_text()
    lines = ["Task 42 part A: the edges of the official scorer through the serialized scoring path", "",
             "Rule text (notes/lb/evaluation_v2.txt, quoted):"]
    for q in QUOTES:
        if q not in text:
            raise RuntimeError(f"quote not found in the rule text: {q[:40]}")
        lines.append(f'  "{q}"')
    lines += ["", "Cases (predictions through the branch file round trip, then the scorer; strict = a",
              "prediction below the lowest label cannot match):"] + cases()
    c = cv_counts()
    lines += ["", "CV predictions within 5 cm below the lowest label of their tree (standard repeats 0 to 2,",
              "FI p34fi_thr37, SE g29base, NO context_matched@1; after the branch file round trip):"]
    tab = c.groupby("source").agg(trees=("TreeID", "size"), predictions=("n_pred", "sum"),
                                  matched=("tp", "sum"), within_5cm_below=("below5", "sum"),
                                  of_which_matched=("below5_matched", "sum"), f1_ours=("f1", "mean"),
                                  f1_strict=("f1_strict", "mean"))
    tab["f1 change"] = tab.f1_strict - tab.f1_ours
    lines.append(tab.round(4).to_string())
    lines.append("  trees with such a prediction (tree x repeat): "
                 + ", ".join(f"{s} {int((g.below5 > 0).sum())} of {len(g)}" for s, g in c.groupby("source")))
    n, out = uncovered()
    lines += ["", (f"Stem: evaluation heights of the 189 training references outside the span our stem file "
              f"writes (0 m to the cloud top plus up to 0.5 m): {out} of {n}.")]
    Path(a.out).write_text("\n".join(lines) + "\n")
    Path(a.out).chmod(0o600)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
