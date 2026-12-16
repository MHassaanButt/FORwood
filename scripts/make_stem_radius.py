"""Stem submission with the FI and SE stem rows from the stem model on another radius (pcw.inner),
everything else taken unchanged from an earlier submission.

usage: python scripts/make_stem_radius.py --name stem_c6 --radius q30 [--base stem_c4]
                                          [--whorls full_v10] [--no_candidate c4_offset]
                                          [--check_only]

The stem model (stem_v4 settings, v1 labels, as in full_safe) is fitted on all training trees twice:
with the tracked radius, whose FI and SE lines must reproduce the base stem file (same trees and heights,
D within 1e-5, the last rounded digit; the check that the pipeline is the one that made it), and with --radius, whose dense profiles (carried
0.5 m above the top) replace the FI and SE lines. Without --no_candidate the NO lines stay those of
--base; with it (pcw.nostem candidate, c4_offset for task 22) the NO lines are that candidate fitted on
all training trees, after the same reproduction check for c4 (the candidate the base was built with:
its NO lines must equal those of --base). The header is that of --base, the whorl file that of
--whorls; all are checked byte for byte before and after writing and nothing is kept when a check
fails. --check_only runs the reproduction checks and writes nothing.
"""
import argparse
import io as _io
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, io, nostem, scoring, submit
from pcw import stem as stem_mod

STEM = {"stage": "gtc", "correction": "ratio", "hidden": "lgbm", "guard": True, "clip": "minmax",
        "guard_sources": ["SE"]}


def lines_of(text, no: bool):
    return [r for r in text.splitlines()[1:] if (io.source_from_name(r.split(",")[0]) == "NO") == no]


def no_lines(candidate, heights, trees, labels, weights=None, offset_folds=3):
    """NO stem lines of a pcw.nostem candidate fitted on all training trees, and the fitted models."""
    fitted = nostem.fit_candidates(trees, labels, weights, offset_folds)
    prof = {t: scoring.extend_above_top(*nostem.profile(fitted, candidate, t, h), h)
            for t, h in heights.items() if io.source_from_name(t) == "NO"}
    return lines_of(submit.format_stem(prof).to_csv(index=False), True), fitted


def fise_lines(model, heights):
    names = [t for t in heights if io.source_from_name(t) != "NO"]
    _, dense, _ = submit.predict_trees(model, names, heights)
    return lines_of(submit.format_stem(dense).to_csv(index=False), False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--radius", required=True)
    ap.add_argument("--base", default="stem_c4")
    ap.add_argument("--whorls", default="full_v10")
    ap.add_argument("--no_candidate", default="", choices=["", *nostem.CANDIDATES])
    ap.add_argument("--offset_folds", type=int, default=3,
                    help="inner folds of the c4_offset fit (3 is the rule validated in task 21)")
    ap.add_argument("--check_only", action="store_true")
    a = ap.parse_args()
    dataversion.use("dataset")
    trees, _, _, _ = io.load_train("dataset")
    _, st1, br1, _ = io.load_train("dataset_v0")
    sub = submit.SUBMISSIONS
    base = (sub / a.base / submit.STEM_NAME).read_text()
    laz = Path("dataset/test/laz")
    heights = {p.stem: io.tree_height(p) for p in sorted(laz.glob("*.laz"))}
    order = list(dict.fromkeys(r.split(",")[0] for r in base.splitlines()[1:]))
    track = fise_lines(stem_mod.StemModel(**STEM).fit(trees, st1, br1), heights)
    ref = lines_of(base, False)
    if len(track) != len(ref):
        raise ValueError("the tracked radius model gives other FI and SE rows than the base")
    split = [(x.split(","), y.split(",")) for x, y in zip(track, ref)]
    if any(x[:2] != y[:2] or abs(float(x[2]) - float(y[2])) > 1.01e-5 for x, y in split):
        raise ValueError("the tracked radius model does not reproduce the FI and SE lines of the base")
    print(f"tracked radius model reproduces the {len(track)} FI and SE lines of {a.base}: same trees "
          f"and heights, {sum(x != y for x, y in zip(track, ref))} D values differ by 1e-5 in the last "
          "rounded digit, none by more")
    no_new = lines_of(base, True)
    if a.no_candidate:
        for t in trees.TreeID[trees.source == "NO"]:  # crown and stem class data of the NO clouds
            stem_mod.crown_data(t, Path("dataset/train/laz") / f"{t}.laz")
        for t in heights:
            if io.source_from_name(t) == "NO":
                stem_mod.crown_data(t, laz / f"{t}.laz")
        _, st2, br2, _ = io.load_train("dataset")
        labels = {"v2": (st2, br2), "v1": (st1, br1)}
        test = pd.DataFrame({"TreeID": list(heights)})
        test["source"] = test.TreeID.map(io.source_from_name)
        test["height"] = list(heights.values())
        weights = scoring.test_weights(trees, test)
        same, _ = no_lines("c4", heights, trees, labels)
        if same != lines_of(base, True):
            raise ValueError("the c4 candidate does not reproduce the NO lines of the base")
        print(f"c4 reproduces the {len(same)} NO lines of {a.base} byte for byte")
        no_new, fitted = no_lines(a.no_candidate, heights, trees, labels, weights, a.offset_folds)
        if "c4_offset_b" in fitted:
            print(f"offset fitted on the {int((trees.source == 'NO').sum())} NO training trees: "
                  f"{fitted['c4_offset_b']:+.5f} m")
    if a.check_only:
        return
    new = fise_lines(stem_mod.StemModel(**STEM, radius=a.radius).fit(trees, st1, br1), heights)
    by_tree = {}
    for r in new + no_new:
        by_tree.setdefault(r.split(",")[0], []).append(r)
    text = "\n".join([base.splitlines()[0]] + [r for t in order for r in by_tree[t]]) + "\n"
    s = pd.read_csv(_io.StringIO(text), dtype={"TreeID": str})
    w_src = (sub / a.whorls / submit.BRANCH_NAME).read_bytes()
    b = pd.read_csv(sub / a.whorls / submit.BRANCH_NAME, dtype={"TreeID": str})
    folder = sub / a.name
    out = submit.write_upload(b, s, heights, folder)
    try:
        with zipfile.ZipFile(out) as z:
            w_zip, s_zip = z.read(submit.BRANCH_NAME), z.read(submit.STEM_NAME).decode()
        for got in (s_zip, (folder / submit.STEM_NAME).read_text()):
            if lines_of(got, True) != no_new or lines_of(got, False) != new:
                raise ValueError("stem lines differ from their sources")
        if w_zip != w_src or (folder / submit.BRANCH_NAME).read_bytes() != w_src:
            raise ValueError("whorl file differs from its source")
    except ValueError:
        for f in (out, folder / submit.BRANCH_NAME, folder / submit.STEM_NAME):
            f.unlink(missing_ok=True)
        raise
    bb, ss = submit.read_zip(out)
    n = ss.TreeID.map(io.source_from_name).value_counts()
    print(f"{out}: valid. trees {len(heights)}, whorl rows {len(bb)} from {a.whorls} (identical), stem rows "
          f"{len(ss)}: FI {n['FI']} and SE {n['SE']} from radius {a.radius}, NO {n['NO']} from "
          + (f"{a.no_candidate}" if a.no_candidate else f"{a.base} (identical)"))


if __name__ == "__main__":
    main()
