"""Build the final upload from the pool, one candidate per source.

usage: python scripts/combine_best.py --FI FI_cur --SE SE_thr31 --NO NO_avg [--out final]
           [--stem stem_c6] [--check-out results/audit/task34_final.txt]

The candidates are named as in results/submissions/pool/plan.csv. The whorl rows of a source are taken
unchanged from the first pool zip that carries its candidate (read from the zip), the stem file from the
stem folder. Writes results/submissions/<out>/upload.zip and the two csv files behind it. Checks: each
source's rows byte identical to its pool zip, the pool zip files against the sha256 of the plan, stem csv
and zip member sha256 against the stem folder, row counts, validator, 64 trees (pcw.pool.combine).
Nothing is uploaded.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import io, pool


def main() -> None:
    ap = argparse.ArgumentParser()
    for s in pool.SOURCES:
        ap.add_argument(f"--{s}", required=True, help=f"{s} candidate of the plan")
    ap.add_argument("--out", default="final")
    ap.add_argument("--stem", default="stem_c6")
    ap.add_argument("--check-out", default="")
    ap.add_argument("--root", default=str(pool.POOL))
    a = ap.parse_args()
    root = Path(a.root)
    plan = pd.read_csv(root / "pool" / "plan.csv")
    heights = {p.stem: io.tree_height(p) for p in sorted(Path("dataset/test/laz").glob("*.laz"))}
    if len(heights) != 64:
        raise ValueError(f"expected 64 test trees, found {len(heights)}")
    lines, ok = pool.combine(plan, {s: getattr(a, s) for s in pool.SOURCES}, heights, root, a.out, a.stem)
    print("\n".join(lines))
    if a.check_out:
        Path(a.check_out).write_text("\n".join(lines) + "\n")
        Path(a.check_out).chmod(0o600)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
