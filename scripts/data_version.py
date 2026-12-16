"""Write the data version of a dataset folder.

usage: python scripts/data_version.py [data_root] [--out results/audit]

Writes data_version.txt (or data_version_<folder>.txt for any folder not named dataset).
Only checksums, counts and the folder name are written.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, io


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="dataset")
    ap.add_argument("--out", default="results/audit")
    a = ap.parse_args()
    root = Path(a.root)
    d = dataversion.describe(root)
    per = {}
    for split, name, _ in d["clouds"]:
        key = (split, io.source_from_name(Path(name).stem))
        per[key] = per.get(key, 0) + 1
    lines = [f"data version {d['version']}", f"folder {root.name}",
             "label file checksums (sha256)"]
    lines += [f"  {n} {h}" for n, h in d["labels"].items()]
    lines += [f"cloud list checksum (names and sizes) {d['cloud_list']}",
              f"clouds: train {d['n_train']}, test {d['n_test']}"]
    lines += [f"  {split} {src}: {n}" for (split, src), n in sorted(per.items())]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = "data_version.txt" if root.name == "dataset" else f"data_version_{root.name}.txt"
    (out / name).write_text(text)


if __name__ == "__main__":
    main()
