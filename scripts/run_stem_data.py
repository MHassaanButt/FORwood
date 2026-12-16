"""Cache geometry and cloud features for every train and test cloud, and compare the structure
of train and test clouds (no labels).

usage: python scripts/run_stem_data.py <data_root> [--workers N] [--out results/audit]

Test clouds are read only to predict from them. The comparison uses extents, point counts, heights
and the tracked stem axis against the box centre.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import laspy
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, geometry, io, stem


def one(job):
    split, path = job
    tid = Path(path).stem
    td = stem.tree_data(tid, path)
    with laspy.open(path) as f:
        hd = f.header
        ext = (hd.maxs[0] - hd.mins[0], hd.maxs[1] - hd.mins[1], hd.mins[0], hd.mins[1],
               hd.mins[2], hd.maxs[2], hd.point_count)
        box = ((hd.maxs[0] + hd.mins[0]) / 2, (hd.maxs[1] + hd.mins[1]) / 2)
    geo = td["geo"]
    ax, ay, _ = geometry.axis_radius_at(geo, np.array([1.3, 0.5 * ext[5]]))
    ok = geo["ok"]
    return {"split": split, "TreeID": tid, "source": io.source_from_name(tid),
            "bbox_x": ext[0], "bbox_y": ext[1], "x_min": ext[2], "y_min": ext[3], "z_min": ext[4],
            "height": ext[5], "n_points": ext[6],
            "axis_to_box_1.3": float(np.hypot(ax[0] - box[0], ay[0] - box[1])),
            "axis_to_box_mid": float(np.hypot(ax[1] - box[0], ay[1] - box[1])),
            "reliable": bool(geo["reliable"]), "ok_share": float(ok.mean()),
            "vis_top_rel": float(geo["z"][ok].max() / ext[5]) if ok.any() else np.nan}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results/audit")
    a = ap.parse_args()
    root = Path(a.root)
    dataversion.use(root)
    tr = sorted((root / "train" / "laz").glob("*.laz"))
    te = sorted((root / "test" / "laz").glob("*.laz"))
    if {p.stem for p in tr} & {p.stem for p in te}:
        raise ValueError("train and test share tree names")
    jobs = [("train", p) for p in tr] + [("test", p) for p in te]
    with Pool(max(1, a.workers)) as pool:
        rows = pool.map(one, jobs, chunksize=2)
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "train_test_structure.csv", index=False)
    pd.set_option("display.width", 200)
    cols = ["bbox_x", "bbox_y", "x_min", "y_min", "z_min", "height", "n_points",
            "axis_to_box_1.3", "axis_to_box_mid", "ok_share", "vis_top_rel"]
    lines = ["train against test structure, median (90th percentile)"]
    for s in io.SOURCES:
        lines.append(f"\n{s}: train {int(df[(df.split == 'train') & (df.source == s)].shape[0])} "
                     f"trees, test {int(df[(df.split == 'test') & (df.source == s)].shape[0])} trees")
        rows_ = {}
        for c in cols:
            row = {}
            for sp in ("train", "test"):
                v = df[(df.split == sp) & (df.source == s)][c].dropna()
                row[sp] = f"{v.median():.3g} ({v.quantile(0.9):.3g})" if len(v) else "n/a"
            rows_[c] = row
        lines.append(pd.DataFrame(rows_).T.to_string())
        rel = df[df.source == s].groupby("split")["reliable"].mean().round(2).to_dict()
        lines.append(f"  share of trees with a reliable stem track: {rel}")
    text = "\n".join(lines)
    print(text)
    (out / "train_test_structure.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
