"""CV of the NO decoder (pcw.no): the first stage (current or matched), the context second stage on
it and the shipped base current@1.1, standard repeats, NO trees grouped by plot.

usage: python scripts/no_cv.py [--variant matched] [--seeds 0,1,2] [--rows cache/tmp/no28/x.csv]
                               [--out results/audit/<file>.txt]

Decision rule (pcw.no.cv_table) against the base: plots resampled, gain at least +0.005, at least 80
percent of resamples favour it, the gain at least +0.005 after removing the most favourable plot. Scores are taken after the branch file round trip.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import no


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="matched", choices=("current", "matched"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--prof", default="1", help="tooth profile version (no_cal: 1)")
    ap.add_argument("--rows", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    d = no.Data(prof_version=a.prof)
    rows, _ = no.cv_rows(d, [int(s) for s in a.seeds.split(",")], a.variant)
    if a.rows:
        rows.to_csv(a.rows, index=False)
        Path(a.rows).chmod(0o600)
    pd.set_option("display.width", 250)
    text = (f"NO CV, standard repeats {a.seeds}, official F1 at 0.05 m, base current@1.1\n"
            + no.cv_table(rows, "current@1.1").round(4).to_string())
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
        Path(a.out).chmod(0o600)


if __name__ == "__main__":
    main()
