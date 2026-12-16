"""Cache the height by azimuth images and the axis shifted views (pcw.whorl.cache_views) for every
train and test cloud.

usage: python scripts/run_view_data.py <data_root> [--workers N]

Needs the stem cache from run_stem_data. Test clouds are read only to predict from them.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, whorl


def one(path):
    return whorl.cache_views(Path(path).stem, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    root = Path(a.root)
    dataversion.use(root)
    paths = sorted((root / "train" / "laz").glob("*.laz")) + sorted((root / "test" / "laz").glob("*.laz"))
    with Pool(max(1, a.workers)) as pool:
        n = sum(pool.map(one, paths, chunksize=2))
    print(f"{len(paths)} trees, {n} files written")


if __name__ == "__main__":
    main()
