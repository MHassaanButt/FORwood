"""Compute and cache stem geometry for every train cloud, then compare it with the labels.

usage: python scripts/run_geometry.py <data_root> [--workers N] [--out results/audit]

Reports per source: reliable stem tracks, axis distance to the labelled stem centre and
diameter error at labelled heights where the fit is good. Only train clouds are read.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, geometry, io


def one(job):
    path, tid, stem = job
    geo = geometry.cached_geometry(path, tid)
    z = stem["Z"].to_numpy()
    ax, ay, r = geometry.axis_radius_at(geo, z)
    dist = np.hypot(ax - stem["X"].to_numpy(), ay - stem["Y"].to_numpy())
    derr = 2 * r - stem["D"].to_numpy()
    ok = (np.interp(z, geo["z"], geo["ok"].astype(float)) > 0.99) & ~np.isnan(derr)
    return {
        "TreeID": tid,
        "reliable": bool(geo["reliable"]),
        "ok_share": float(geo["ok"].mean()),
        "axis_med": float(np.median(dist)),
        "axis_p90": float(np.percentile(dist, 90)),
        "n_fit_labels": int(ok.sum()),
        "d_mae_fit": float(np.mean(np.abs(derr[ok]))) if ok.any() else np.nan,
        "d_bias_fit": float(np.mean(derr[ok])) if ok.any() else np.nan,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results/audit")
    a = ap.parse_args()
    dataversion.use(a.root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    trees, stem, _, _ = io.load_train(a.root)
    jobs = [(Path(a.root) / "train" / "laz" / f"{t}.laz", t, stem[stem.TreeID == t])
            for t in trees.TreeID]
    if a.workers > 1:
        with Pool(a.workers) as pool:
            rows = pool.map(one, jobs, chunksize=2)
    else:
        rows = [one(j) for j in jobs]
    df = pd.DataFrame(rows).merge(trees[["TreeID", "source"]], on="TreeID")
    df.to_csv(out / "geometry_vs_labels.csv", index=False)
    pd.set_option("display.width", 200)
    g = df.groupby("source").agg(
        trees=("TreeID", "size"), reliable=("reliable", "sum"), ok_share=("ok_share", "median"),
        axis_med=("axis_med", "median"), axis_p90=("axis_p90", "median"),
        axis_med_max=("axis_med", "max"), d_mae_fit=("d_mae_fit", "median"),
        d_bias_fit=("d_bias_fit", "median"))
    print("geometry against labels, medians over trees (metres)")
    print(g.round(3).to_string())
    off = df[df.axis_med > 0.15]
    print(f"trees with median axis distance above 0.15 m: {len(off)}")
    print(off[["TreeID", "source", "reliable", "axis_med", "axis_p90"]].round(3).to_string(index=False))
    t630 = df[df.TreeID == "630"]
    print("FI tree 630, two stems:")
    print(t630.round(3).to_string(index=False))
    (out / "geometry_summary.txt").write_text(
        g.round(3).to_string() + "\n\n" + off[["TreeID", "source", "reliable", "axis_med"]]
        .round(3).to_string(index=False) + "\n\ntree 630\n" + t630.round(3).to_string(index=False)
        + "\n")


if __name__ == "__main__":
    main()
