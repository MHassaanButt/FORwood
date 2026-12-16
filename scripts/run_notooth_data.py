"""Cache the per centimetre crown profiles (pcw.notooth.cache_profiles) of the airborne (NO) clouds:
the training clouds, and the test clouds with --with_test (read only to predict from them).

usage: python scripts/run_notooth_data.py <data_root> [--with_test] [--version 1|2]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, io, notooth


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--with_test", action="store_true")
    ap.add_argument("--version", default=notooth.VERSION, choices=notooth.VERSIONS)
    a = ap.parse_args()
    root = Path(a.root)
    dataversion.use(root)
    paths = sorted((root / "train" / "laz").glob("*.laz"))
    if a.with_test:
        paths += sorted((root / "test" / "laz").glob("*.laz"))
    paths = [p for p in paths if io.source_from_name(p.stem) == "NO"]
    n = sum(notooth.cache_profiles(p.stem, p, version=a.version) for p in paths)
    print(f"{len(paths)} NO clouds, {n} written")


if __name__ == "__main__":
    main()
