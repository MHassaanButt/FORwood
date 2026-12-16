"""Build one upload zip from the whorl file of one earlier submission and the stem file of another.

usage: python scripts/combine_submission.py --name full_safe --branch full_v5/dense
                                            --stem full_v3/dense

Both sources are folders under results/submissions. The files are taken unchanged, validated
against the test cloud heights (read from the file headers only) and written to
results/submissions/<name>/upload.zip with the two csv files. --extend_stem carries stem profiles
that end at the tree top 0.5 m higher (scoring.extend_above_top, as every zip since Task 8); rows at
or below the top are unchanged.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import io, scoring, submit

SUB = Path("results/submissions")


def inside(rel: str, name: str) -> Path:
    p = (SUB / rel / name).resolve()
    if SUB.resolve() not in p.parents or not p.is_file():
        raise ValueError(f"not a submission file: {rel}/{name}")
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--branch", required=True, help="folder under results/submissions")
    ap.add_argument("--stem", required=True, help="folder under results/submissions")
    ap.add_argument("--data_root", default="dataset")
    ap.add_argument("--extend_stem", action="store_true")
    a = ap.parse_args()
    if not a.name.replace("_", "").isalnum():
        raise ValueError("name must be letters, digits and underscores")
    b = pd.read_csv(inside(a.branch, submit.BRANCH_NAME), dtype={"TreeID": str})
    s = pd.read_csv(inside(a.stem, submit.STEM_NAME), dtype={"TreeID": str})
    laz = Path(a.data_root) / "test" / "laz"
    heights = {p.stem: io.tree_height(p) for p in sorted(laz.glob("*.laz"))}
    if a.extend_stem:
        s = submit.format_stem({t: scoring.extend_above_top(g.Z.to_numpy(), g.D.to_numpy(),
                                                            heights[t])
                                for t, g in s.groupby("TreeID", sort=False)})
    out = submit.write_upload(b, s, heights, SUB / a.name)
    bb, ss = submit.read_zip(out)
    print(f"{out.name}: valid. trees {len(heights)}, whorl rows {len(bb)} from {a.branch}, "
          f"stem rows {len(ss)} from {a.stem}")


if __name__ == "__main__":
    main()
