"""Cache the inner radius variants (pcw.inner) of every FI and SE cloud, train and test.

usage: python scripts/run_inner_data.py [--workers 8]
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, inner, io
from pcw import stem as stem_mod


def one(path: Path) -> str:
    dataversion.use("dataset")
    geo = stem_mod.tree_data(path.stem, path)["geo"]
    d = inner.inner_data(path.stem, path, geo=geo)
    return f"{path.stem} {int(np.isfinite(d['fit']).sum())} slices"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    paths = [p for split in ("train", "test") for p in sorted(Path(f"dataset/{split}/laz").glob("*.laz"))
             if io.source_from_name(p.stem) != "NO"]
    with Pool(a.workers) as pool:
        for k, msg in enumerate(pool.imap_unordered(one, paths), 1):
            if k % 20 == 0 or k == len(paths):
                print(f"{k}/{len(paths)} {msg}", flush=True)


if __name__ == "__main__":
    main()
