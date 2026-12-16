"""Build the stem file from the chosen variant per source and predict its pooled RMSE.

usage: python scripts/combine_stem.py --FI base --SE S1 --NO S2 [--out combined] [--whorls final]
           [--column official_rmse] [--check-out results/audit/task38_combined.txt]

The variants are the ids of results/submissions/stem_pool/plan.csv (base is stem_c6). Each probe changes
the rows of one source only (checked), so the squared error adds over sources: the predicted pooled RMSE is
sqrt(RMSE_base^2 + the sum over the chosen probes of RMSE_probe^2 - RMSE_base^2), from the scores in the
column (official_rmse, filled by hand after the uploads; cv_rmse gives the cross validation prediction).
Writes results/submissions/stem_pool/<out>/upload.zip with the whorl file of the folder --whorls and the
combined stem file; nothing is uploaded.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import io, stempool


def main() -> None:
    ap = argparse.ArgumentParser()
    for s in stempool.SOURCES:
        ap.add_argument(f"--{s}", default=stempool.BASE, help=f"id of the {s} variant in the plan")
    ap.add_argument("--out", default="combined")
    ap.add_argument("--whorls", default="results/submissions/final")
    ap.add_argument("--column", default="official_rmse", choices=["official_rmse", "cv_rmse"])
    ap.add_argument("--root", default=str(stempool.POOL))
    ap.add_argument("--check-out", default="")
    a = ap.parse_args()
    root = Path(a.root)
    plan = pd.read_csv(root / "plan.csv")
    heights = {p.stem: io.tree_height(p) for p in sorted(Path("dataset/test/laz").glob("*.laz"))}
    if len(heights) != 64:
        raise ValueError(f"expected 64 test trees, found {len(heights)}")
    lines, ok, _ = stempool.combine(plan, {s: getattr(a, s) for s in stempool.SOURCES}, heights, root,
                                    a.out, Path(a.whorls), a.column)
    print("\n".join(lines))
    if a.check_out:
        Path(a.check_out).write_text("\n".join(lines) + "\n")
        Path(a.check_out).chmod(0o600)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
