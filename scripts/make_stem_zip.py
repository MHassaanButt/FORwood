"""Stem only submission: new NO stem rows, everything else taken unchanged from earlier zips.

usage: python scripts/make_stem_zip.py --name stem_a --candidate b [--whorls full_v10]
                                       [--stem_base full_safe]

The NO candidate (pcw.nostem: current, a, b, c, d, current_centroid or c4) is fitted on all training
trees and its dense profiles for the NO test trees, carried 0.5 m above the top, replace the NO rows
of the stem file of --stem_base. The whorl file of --whorls and the FI and SE stem rows of
--stem_base are written unchanged; both are checked byte for byte against their sources before and
after writing, and nothing is kept when a check fails. Reads the height of each test cloud from its
header and, for the centroid and c4 candidates, the crown and stem class data of the NO clouds (c4
prints the trees that take the fallback).
"""
import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, io, nostem, scoring, submit
from pcw import stem as stem_mod

ROOT, ROOT_V1 = "dataset", "dataset_v0"


def non_no_lines(text: str) -> list:
    rows = text.splitlines()
    return [rows[0]] + [r for r in rows[1:] if io.source_from_name(r.split(",")[0]) != "NO"]


def check(folder: Path, whorls: str, base: str) -> None:
    """The whorl file equals the source bytes; FI and SE stem lines equal the base stem file."""
    sub = submit.SUBMISSIONS
    w_src = (sub / whorls / submit.BRANCH_NAME).read_bytes()
    s_src = (sub / base / submit.STEM_NAME).read_text()
    with zipfile.ZipFile(folder / submit.UPLOAD_NAME) as z:
        w_zip, s_zip = z.read(submit.BRANCH_NAME), z.read(submit.STEM_NAME).decode()
    if w_zip != w_src or (folder / submit.BRANCH_NAME).read_bytes() != w_src:
        raise ValueError("whorl file differs from its source")
    for s in (s_zip, (folder / submit.STEM_NAME).read_text()):
        if non_no_lines(s) != non_no_lines(s_src):
            raise ValueError("FI or SE stem rows differ from the base stem file")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--candidate", required=True, choices=nostem.CANDIDATES)
    ap.add_argument("--whorls", default="full_v10")
    ap.add_argument("--stem_base", default="full_safe")
    a = ap.parse_args()
    if not a.name.replace("_", "").isalnum():
        raise ValueError("name must be letters, digits and underscores")
    dataversion.use(ROOT)
    trees, stem, branch, _ = io.load_train(ROOT)
    _, stem1, branch1, _ = io.load_train(ROOT_V1)
    laz = Path(ROOT) / "test" / "laz"
    for t in trees.TreeID[trees.source == "NO"]:  # crown and stem class data of the NO clouds
        stem_mod.crown_data(t, Path(ROOT) / "train" / "laz" / f"{t}.laz")
    for p in laz.glob("plot*.laz"):
        stem_mod.crown_data(p.stem, p)
    weights = None
    if a.candidate == "c4_offset":  # the offset is fitted with the test weights of the NO trees
        test = pd.DataFrame({"TreeID": [p.stem for p in laz.glob("*.laz")]})
        test["source"] = test.TreeID.map(io.source_from_name)
        test["height"] = [io.tree_height(laz / f"{t}.laz") for t in test.TreeID]
        weights = scoring.test_weights(trees, test)
    fitted = nostem.fit_candidates(trees, {"v2": (stem, branch), "v1": (stem1, branch1)}, weights)
    if weights is not None:
        print(f"c4_offset: offset {fitted['c4_offset_b']:+.5f} m fitted on {int((trees.source == 'NO').sum())} "
              "NO training trees")

    heights = {p.stem: io.tree_height(p) for p in sorted(laz.glob("*.laz"))}
    prof = {}
    for t, h in heights.items():
        if io.source_from_name(t) == "NO":
            z, d = nostem.profile(fitted, a.candidate, t, h)
            prof[t] = scoring.extend_above_top(z, d, h)
    if a.candidate == "c4":
        n = {t: nostem.n4_low(t) for t in prof}
        fb = [t for t in prof if nostem.c4_fallback(fitted, t)]
        print(f"c4: minimum stem class points below 6 m in training {fitted['c4_min_n4']:.0f}; test "
              f"trees {', '.join(f'{t} {v:.0f}' for t, v in n.items())}; fallback to "
              f"current_centroid: {', '.join(fb) if fb else 'none'}")
    s = nostem.replace_no_rows(submit.stem_of(a.stem_base), submit.format_stem(prof))
    b = pd.read_csv(submit.SUBMISSIONS / a.whorls / submit.BRANCH_NAME, dtype={"TreeID": str})
    if non_no_lines(s.to_csv(index=False)) != non_no_lines(
            (submit.SUBMISSIONS / a.stem_base / submit.STEM_NAME).read_text()):
        raise ValueError("FI or SE stem rows would change")
    folder = submit.SUBMISSIONS / a.name
    out = submit.write_upload(b, s, heights, folder)
    try:
        check(folder, a.whorls, a.stem_base)
    except ValueError:
        for f in (out, folder / submit.BRANCH_NAME, folder / submit.STEM_NAME):
            f.unlink(missing_ok=True)
        raise
    bb, ss = submit.read_zip(out)
    print(f"{out}: valid. candidate {a.candidate}, trees {len(heights)}, whorl rows {len(bb)} "
          f"from {a.whorls} (identical), stem rows {len(ss)}, FI and SE stem rows identical to "
          f"{a.stem_base}")


if __name__ == "__main__":
    main()
