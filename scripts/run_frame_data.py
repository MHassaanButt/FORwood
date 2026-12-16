"""Cache the stretched frames (pcw.whorl.cache_frames) of the train clouds, and of the test clouds
with --test.

usage: python scripts/run_frame_data.py <data_root> --spec SE:1.4,SE:1.6,SE:period,all:1.0
                                        [--workers N] [--test]

Each spec item is source:scale; the source all means every source, the scale period the tree's own
scale from its estimated whorl period (whorl.tree_scale). Needs the stem and whorl caches. Test
clouds are read only to predict from them.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, io, whorl


def scales_for(tid: str, spec) -> list:
    src = io.source_from_name(tid)
    out = set()
    for s, v in spec:
        if s in ("all", src):
            out.add(whorl.tree_scale(tid, src, {src: v if v == "period" else float(v)}))
    return sorted(out)


def one(job):
    path, spec = job
    tid = Path(path).stem
    return whorl.cache_frames(tid, path, scales_for(tid, spec))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    dataversion.use(root)
    spec = [tuple(item.split(":")) for item in a.spec.split(",")]
    paths = sorted((root / "train" / "laz").glob("*.laz"))
    if a.test:
        paths += sorted((root / "test" / "laz").glob("*.laz"))
    with Pool(max(1, a.workers)) as pool:
        n = sum(pool.map(one, [(p, spec) for p in paths], chunksize=2))
    print(f"{len(paths)} trees, {n} files written")


if __name__ == "__main__":
    main()
