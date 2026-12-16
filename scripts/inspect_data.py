"""Audit the training data.

usage: python scripts/inspect_data.py <data_root> [out_dir] [--workers N]

Reads only <data_root>/train. Test clouds are counted from file names and
never opened. Writes csv tables, side view plots and summary.txt to out_dir
(default results/audit).
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import laspy
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import audit

SEED = 0
N_PLOT = 10
N_NOISE = 5  # trees per terrestrial source for the label noise check


def analyse(job):
    """Read one train cloud and measure it against its labels."""
    path, stem, branch, keep_thin = job
    las = laspy.read(path)
    x, y, z = (np.asarray(a, dtype=float) for a in (las.x, las.y, las.z))
    height = float(z.max())
    ax, ay, r = audit.axis_at(stem, z)
    d = np.hypot(x - ax, y - ay)
    _, vis = audit.stem_visibility(x, y, z, stem)
    zl = stem["Z"].to_numpy()
    inten = np.asarray(las.intensity, dtype=float)
    a13, b13, _ = audit.axis_at(stem, np.array([1.3]))
    near = np.abs(z - 1.3) < 0.2
    off_cloud = np.nan
    if near.sum() > 20:
        off_cloud = float(np.hypot(np.median(x[near]) - a13[0], np.median(y[near]) - b13[0]))
    row = {
        "TreeID": Path(path).stem,
        "n_points": len(z),
        "z_min": float(z.min()),
        "z_max": height,
        "x_min": float(x.min()),
        "y_min": float(y.min()),
        "bbox_x": float(x.max() - x.min()),
        "bbox_y": float(y.max() - y.min()),
        "axis_off_bbox_centre": float(
            np.hypot(a13[0] - (x.min() + x.max()) / 2, b13[0] - (y.min() + y.max()) / 2)
        ),
        "axis_off_cloud_median": off_cloud,
        "frac_below_0.3m": float(np.mean(z < 0.3)),
        "frac_r_gt_3m": float(np.mean(d > 3.0)),
        "r_p95": float(np.percentile(d, 95)),
        "r_max": float(d.max()),
        "int_min": float(inten.min()),
        "int_max": float(inten.max()),
        "int_nonzero": float(np.mean(inten > 0)),
        "classes": ",".join(str(c) for c in np.unique(las.classification)),
        "max_returns": int(np.max(las.number_of_returns)),
        "dims": ",".join(las.point_format.dimension_names),
        "stem_visible_frac": float(vis.mean()),
        "stem_visible_z_lo": float(zl[vis].min()) if vis.any() else np.nan,
        "stem_visible_z_hi": float(zl[vis].max()) if vis.any() else np.nan,
        "label_z_gt_height": int(np.sum(branch["Z"] > height)),
    }
    edges = audit.BANDS
    for (lo, hi), v in zip(zip(edges[:-1], edges[1:]), audit.band_density(z)):
        row[f"dens_{lo:g}_{hi:g}m"] = v
    rel = np.histogram(z / height, bins=10, range=(0, 1))[0] / len(z)
    for i, v in enumerate(rel):
        row[f"share_decile_{i}"] = float(v)
    row.update({f"whorl_{k}": v for k, v in audit.whorl_tree_stats(branch, height).items()})
    row.update({f"stem_{k}": v for k, v in audit.stem_tree_stats(stem, height).items()})
    bx, by, _ = audit.axis_at(stem, branch["Z"].to_numpy())
    row["whorl_xy_dist_to_axis"] = float(
        np.median(np.hypot(branch["X"].to_numpy() - bx, branch["Y"].to_numpy() - by))
    )
    extra = {}
    if keep_thin:
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(z), size=min(25000, len(z)), replace=False)
        extra["thin"] = (x[idx] - ax[idx], z[idx])
        c, sig = audit.attachment_signal(z, d, r, height)
        off = audit.label_offsets(c, sig, np.sort(branch["Z"].to_numpy()))
        lz = np.sort(branch["Z"].to_numpy())
        half_gap = float(np.median(np.diff(lz))) / 2 if len(lz) > 1 else 0.1
        off["ctrl_peak_ratio"] = audit.label_offsets(c, sig, lz + half_gap)["peak_ratio"]
        off["TreeID"] = row["TreeID"]
        extra["offsets"] = off
    return row, extra


def side_views(source, ids, thin, stem, branch, out):
    fig, axes = plt.subplots(1, len(ids), figsize=(2.2 * len(ids), 7))
    for ax, tid in zip(np.atleast_1d(axes), ids):
        px, pz = thin[tid]
        ax.scatter(px, pz, s=0.3, c="0.6", alpha=0.4, linewidths=0)
        for zw in branch.loc[branch.TreeID == tid, "Z"]:
            ax.axhline(zw, color="r", lw=0.5, alpha=0.7)
        s = stem[stem.TreeID == tid]
        ax.plot(s["D"] / 2, s["Z"], "b.", ms=2)
        ax.plot(-s["D"] / 2, s["Z"], "b.", ms=2)
        ax.set_title(str(tid), fontsize=7)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
    fig.suptitle(f"{source}: grey points, red whorl labels, blue stem radius", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"side_{source}.png", dpi=70)
    plt.close(fig)


def pick(ids, n, rng):
    ids = sorted(ids)
    return sorted(rng.choice(ids, size=min(n, len(ids)), replace=False).tolist())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out", nargs="?", default="results/audit")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train = root / "train"
    log = []

    def say(s=""):
        print(s)
        log.append(s)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 50)
    stem = pd.read_csv(train / "stem_references.csv", dtype={"TreeID": str})
    branch = pd.read_csv(train / "branch_references.csv", dtype={"TreeID": str})
    clouds = {p.stem: p for p in sorted((train / "laz").glob("*.laz"))}

    # linkage and source mapping
    joined = lambda s: ",".join(sorted(set(s)))
    src_b = branch.groupby("TreeID")["source"].agg(joined)
    src_s = stem.groupby("TreeID")["source"].agg(joined)
    src = src_s.combine_first(src_b)
    ids_all = sorted(set(clouds) | set(stem.TreeID) | set(branch.TreeID))
    link = pd.DataFrame({"TreeID": ids_all})
    link["has_cloud"] = link.TreeID.isin(clouds)
    link["has_stem"] = link.TreeID.isin(stem.TreeID)
    link["has_whorl"] = link.TreeID.isin(branch.TreeID)
    link["source"] = link.TreeID.map(src)
    both = link.TreeID.map(src_b).notna() & link.TreeID.map(src_s).notna()
    link["src_conflict"] = both & (link.TreeID.map(src_b) != link.TreeID.map(src_s))
    link["name_pattern"] = link.TreeID.map(audit.name_pattern)
    link.to_csv(out / "linkage.csv", index=False)
    say("Q1 linkage")
    say(f"train clouds {len(clouds)}, trees with stem labels {stem.TreeID.nunique()}, "
        f"trees with whorl labels {branch.TreeID.nunique()}, union {len(ids_all)}")
    say(f"missing a cloud: {int((~link.has_cloud).sum())}, missing stem labels: "
        f"{int((~link.has_stem).sum())}, missing whorl labels: {int((~link.has_whorl).sum())}, "
        f"source conflicts between the two label files: {int(link.src_conflict.sum())}")
    mapping = pd.crosstab(link.name_pattern, link.source)
    mapping.to_csv(out / "name_to_source.csv")
    say("file name pattern against the label source column (train):")
    say(mapping.to_string())

    # test clouds: names only, files are never opened
    names = sorted(p.stem for p in (root / "test" / "laz").glob("*.laz"))
    pat2src = link.groupby("name_pattern")["source"].agg(lambda s: s.mode().iat[0])
    tdf = pd.DataFrame({"name": names})
    tdf["name_pattern"] = tdf.name.map(audit.name_pattern)
    tdf["source"] = tdf.name_pattern.map(pat2src).fillna("unknown")
    tcount = tdf.groupby(["source", "name_pattern"]).size().rename("n_test").reset_index()
    tcount.to_csv(out / "test_counts.csv", index=False)
    say(f"test clouds counted from file names only: {len(names)} total")
    say(tcount.to_string(index=False))
    say(tdf.groupby("source").size().rename("n_test").to_string())

    # per cloud analysis
    rng = np.random.default_rng(SEED)
    have = set(stem.TreeID) & set(branch.TreeID)
    plot_ids = {}
    for s in sorted(link.source.dropna().unique()):
        plot_ids[s] = pick(link[(link.source == s) & link.has_cloud].TreeID, N_PLOT, rng)
    keep = {t for v in plot_ids.values() for t in v}
    noise_ids = {t for s in ("FI", "SE") for t in plot_ids.get(s, [])[:N_NOISE]}
    jobs = [
        (str(p), stem[stem.TreeID == t].sort_values("Z"), branch[branch.TreeID == t], t in keep)
        for t, p in clouds.items() if t in have
    ]
    if a.workers > 1:
        with Pool(a.workers) as pool:
            res = pool.map(analyse, jobs, chunksize=2)
    else:
        res = [analyse(j) for j in jobs]
    trees = pd.DataFrame([r[0] for r in res])
    trees["source"] = trees.TreeID.map(src)
    trees["name_pattern"] = trees.TreeID.map(audit.name_pattern)
    trees.to_csv(out / "trees.csv", index=False)
    thin = {r[0]["TreeID"]: r[1]["thin"] for r in res if "thin" in r[1]}
    offs = pd.concat([r[1]["offsets"] for r in res
                      if "offsets" in r[1] and r[0]["TreeID"] in noise_ids])
    offs["source"] = offs.TreeID.map(src)
    offs.to_csv(out / "label_noise.csv", index=False)
    for s, ids in plot_ids.items():
        side_views(s, ids, thin, stem, branch, out)

    def per_source(cols, fn="median"):
        g = trees.groupby("source")[cols].agg(fn)
        g.loc["ALL"] = trees[cols].agg(fn)
        return g

    say("\nQ3 clouds per source")
    say(trees.groupby("source").agg(
        trees=("TreeID", "size"), pts_median=("n_points", "median"),
        pts_min=("n_points", "min"), pts_max=("n_points", "max"),
        h_min=("z_max", "min"), h_median=("z_max", "median"), h_max=("z_max", "max"),
    ).round(2).to_string())
    say("points per metre of height, median, by height band (m)")
    say(per_source([c for c in trees.columns if c.startswith("dens_")]).round(0).to_string())
    say("share of points per tenth of tree height (0 = base), median")
    say(per_source([c for c in trees.columns if c.startswith("share_decile")]).round(3)
        .to_string())
    say("intensity and dimensions")
    say(trees.groupby("source").agg(
        int_min=("int_min", "min"), int_max=("int_max", "max"),
        int_nonzero=("int_nonzero", "median"), max_returns=("max_returns", "max"),
        classes=("classes", lambda s: "|".join(sorted(set(s)))),
        n_dim_sets=("dims", "nunique")).to_string())
    say("stem visibility: share of stem label heights with 20+ points in a ring "
        "around the stem, and lowest and highest visible label height (m), median")
    say(per_source(["stem_visible_frac", "stem_visible_z_lo", "stem_visible_z_hi"]).round(2)
        .to_string())

    say("\nQ2 frame (metres), median per source")
    say(per_source(["z_min", "frac_below_0.3m", "x_min", "y_min", "axis_off_bbox_centre",
                    "axis_off_cloud_median", "r_p95", "r_max", "frac_r_gt_3m",
                    "whorl_xy_dist_to_axis", "label_z_gt_height"]).round(3).to_string())
    say(f"trees with a whorl label above the cloud top: {int((trees.label_z_gt_height > 0).sum())}")

    suffix = ("n_whorls", "z_lowest", "rel_lowest", "rel_highest", "n_top25", "gap_mean",
              "gap_std", "gap_min", "gap_max", "gap_cv", "n_big_gaps", "n_dup_z")
    wc = [c for c in trees.columns if c.startswith("whorl_") and c.endswith(suffix)]
    say("\nQ4 whorl labels, per tree median")
    say(per_source(wc).round(3).to_string())
    height = trees.set_index("TreeID").z_max
    gaps = []
    for t, b in branch.groupby("TreeID"):
        zz = np.sort(b.Z.to_numpy())
        gaps.append(pd.DataFrame({"source": src[t], "gap": np.diff(zz),
                                  "rel_z": zz[:-1] / height[t]}))
    gaps = pd.concat(gaps)
    gaps.to_csv(out / "whorl_gaps.csv", index=False)
    q = [0.05, 0.5, 0.95]
    g = gaps.groupby("source")["gap"].describe(percentiles=q)
    all_g = gaps["gap"].describe(percentiles=q).rename("ALL").to_frame().T
    say("all consecutive gaps in metres, per source and pooled")
    say(pd.concat([g, all_g]).round(3).to_string())
    gaps["rel_band"] = pd.cut(gaps.rel_z, [0, 0.25, 0.5, 0.75, 1.0])
    say("median gap by relative height of the lower whorl")
    say(gaps.pivot_table(index="source", columns="rel_band", values="gap", aggfunc="median",
                         observed=False).round(3).to_string())
    say(f"gaps under 0.10 m: {int((gaps.gap < 0.10).sum())} of {len(gaps)}; "
        f"under 0.25 m: {int((gaps.gap < 0.25).sum())}; whorl_number not in Z order "
        f"for {int((~trees.whorl_number_matches_z_order).sum())} trees")
    say("label noise check: offset of the branch attachment peak from the label (m), "
        f"{len(noise_ids)} terrestrial trees, search window plus or minus 0.3 m")
    for s, gq in list(offs.dropna().groupby("source")) + [("ALL", offs.dropna())]:
        mad = np.median(np.abs(gq.offset - gq.offset.median()))
        say(f"  {s}: labels {len(gq)}, median offset {gq.offset.median():.3f}, "
            f"MAD {mad:.3f}, within 0.05 m {np.mean(gq.offset.abs() <= 0.05):.2f}, "
            f"within 0.10 m {np.mean(gq.offset.abs() <= 0.10):.2f}, "
            f"median peak ratio {gq.peak_ratio.median():.2f} "
            f"(control, labels moved half a gap: {gq.ctrl_peak_ratio.median():.2f})")

    suffix = ("n_stem", "z_lo", "z_hi", "hi_rel", "step_median", "d_min", "d_max", "d_13",
              "d_06", "flare_06_13", "n_d_increases")
    sc = [c for c in trees.columns if c.startswith("stem_") and c.endswith(suffix)]
    say("\nQ5 stem labels, per tree median")
    say(per_source(sc).round(3).to_string())
    say("D at 1.3 m by source: min, median, max")
    say(trees.groupby("source")["stem_d_13"].agg(["min", "median", "max"]).round(3).to_string())
    bad = trees[~trees.stem_monotone]
    say(f"trees with D increasing up the stem by more than 5 mm: {len(bad)} of {len(trees)}; "
        f"by source {bad.groupby('source').size().to_dict()}")
    say(f"stem rows with missing D: {int(stem.D.isna().sum())}")
    say("first stem label heights seen per source (all trees)")
    say(stem.groupby("source")["Z"].apply(lambda s: sorted(s.round(2).unique())[:8]).to_string())

    say("\nQ6 trees with only one label type or no cloud")
    odd = link[~(link.has_cloud & link.has_stem & link.has_whorl)]
    say(f"{len(odd)}" + ("" if odd.empty else "\n" + odd.to_string(index=False)))
    (out / "summary.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
