"""Compare two dataset folders: what did the re-annotation change?

usage: python scripts/diff_labels.py <old_root> <new_root> [--out results/audit]

Per source: trees added or removed, trees with changed whorl labels (labels added, removed, moved
more than 5 cm, mean shift of matched labels), trees with changed stem labels (rows changed, RMSE
between versions), and the cloud file lists. Summary only. Writes label_diff.txt.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, io, labeldiff


def load(root: Path):
    train = root / "train"
    stem = pd.read_csv(train / "stem_references.csv", dtype={"TreeID": str})
    branch = pd.read_csv(train / "branch_references.csv", dtype={"TreeID": str})
    stem, branch, report = io.clean_labels(stem, branch)
    return stem, branch, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--out", default="results/audit")
    a = ap.parse_args()
    old, new = Path(a.old), Path(a.new)
    so, bo, ro = load(old)
    sn, bn, rn = load(new)
    trees, whorls, stems = labeldiff.diff_labels(so, bo, sn, bn)
    tab = labeldiff.summarise(trees, whorls, stems)
    do, dn = dataversion.describe(old), dataversion.describe(new)
    pd.set_option("display.width", 220)
    drops = (f"cleaning drops (negative Z, missing D): {ro['dropped_negative_z']} and "
             f"{ro['dropped_missing_d']} rows in {old.name}, {rn['dropped_negative_z']} and "
             f"{rn['dropped_missing_d']} in {new.name}")
    lines = [f"label diff {old.name} ({do['version']}) to {new.name} ({dn['version']})", drops, ""]
    if do["version"] == dn["version"]:
        lines += ["the two versions are identical", ""]
    cols = [["trees_added", "trees_removed", "trees_compared"],
            ["whorl_trees_changed", "whorl_labels_old", "whorl_added", "whorl_removed",
             "whorl_moved_gt5cm"], ["shift_mean", "shift_mean_abs"],
            ["stem_trees_changed", "stem_rows_changed", "stem_rows_added", "stem_rows_removed"],
            ["stem_rmse_pooled", "stem_rmse_per_tree"]]
    titles = ["trees", "whorl labels (matched within 0.25 m, moved above 0.05 m)",
              "matched whorl label shift in metres, new minus old",
              "stem rows (matched by height)", "stem RMSE between versions in metres"]
    for title, c in zip(titles, cols):
        lines += [title, tab[c].round(4).to_string(), ""]
    lc = []
    for split in ("train", "test"):
        fo = {p.name: p.stat().st_size for p in (old / split / "laz").glob("*.laz")}
        fn = {p.name: p.stat().st_size for p in (new / split / "laz").glob("*.laz")}
        for src in sorted({io.source_from_name(Path(n).stem) for n in set(fo) | set(fn)}):
            sel = lambda d, src=src: {n for n in d if io.source_from_name(Path(n).stem) == src}
            lc.append({"split": split, "source": src, "files_added": len(sel(fn) - sel(fo)),
                       "files_removed": len(sel(fo) - sel(fn)),
                       "size_changed": sum(1 for n in sel(fo) & sel(fn) if fo[n] != fn[n])})
    lines += ["cloud files", pd.DataFrame(lc).to_string(index=False)]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "label_diff.txt").write_text(text)


if __name__ == "__main__":
    main()
