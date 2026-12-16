"""Figures of the README (docs/*.png) from held out cross validation predictions of training trees.

usage: python scripts/figures.py [--rows cache/tmp/t41] [--no_rows cache/tmp/no28/t41_nocv_rows.csv]
                                 [--out docs]

Every prediction shown comes from a fold in which the tree was held out: standard split, repeat 0.
For each source the tree shown is the one with the median whorl F1 of repeat 0 (not the best tree).
Whorls: FI the final model with threshold 0.37 (variant base), NO the context decoder
(context_matched@1); the NO teeth of the held out fold are decoded again here and their F1 must equal
the saved row. Stem: the entry's CV profiles (FI the member average, SE and NO c6), predicted D =
reference D + saved error at the evaluation heights; reference D from the v2 stem labels.
  whorls_stem_fi.png  side view of the cloud with labelled and predicted whorls, and the stem profile
  whorls_stem_no.png  the same for the NO tree
  stem_scatter.png    predicted against reference D of all training trees, by source, with RMSE
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, ensemble, io, no, scoring, submit

REPEAT = 0
COLOR = {"FI": "#257de0", "SE": "#f47230", "NO": "#00b894"}
LAB, PRED = "#257de0", "#f47230"
INK, MUTED = "#1f1f1f", "#6b6b6b"
NAME = {"FI": "FI terrestrial", "SE": "SE terrestrial", "NO": "NO airborne"}


def median_tree(scores: pd.DataFrame) -> str:
    """The tree at the middle of the F1 order (ties by name); odd counts give the exact median."""
    s = scores.sort_values(["f1", "TreeID"]).reset_index(drop=True)
    return str(s.TreeID.iloc[(len(s) - 1) // 2])


def fi_whorls(rows: Path, labels: dict, heights: dict) -> tuple:
    w = pd.read_csv(rows / "whorl_rows.csv", dtype={"TreeID": str})
    w = w[(w.split == "std") & (w.repeat == REPEAT) & (w.variant == "base") & (w.source == "FI")]
    sc = pd.DataFrame(ensemble.tree_scores(w, labels, heights)).rename(columns={"f1_0.05": "f1"})
    t = median_tree(sc)
    z = submit.serialized_whorls({t: w.Z[w.TreeID == t].dropna().to_numpy()}, {t: heights[t]})[t]
    return t, z, float(sc.f1[sc.TreeID == t].iloc[0]), len(sc)


def no_whorls(no_rows: Path) -> tuple:
    """The median NO tree of the saved rows and its kept teeth, decoded again in its held out fold."""
    r = pd.read_csv(no_rows, dtype={"TreeID": str})
    r = r[(r.decoder == "context_matched@1") & (r.repeat == REPEAT)]
    t = median_tree(r[["TreeID", "f1"]])
    f1_saved = float(r.f1[r.TreeID == t].iloc[0])
    d = no.Data(prof_version="1")
    fold = d.split(REPEAT)
    k = fold[t]
    sc = no.load_cv(REPEAT, fold)
    ntr = [x for x in d.ids if fold[x] != k]
    nte = [x for x in d.ids if fold[x] == k]
    dec = no.fit_decoders(d, ntr)
    teeth = {x: no.teeth_cm(dec, d.hh[x]) for x in ntr + nte}
    droop = no.droop_probs(d, ntr, nte, dec, teeth)
    fs = no.first_stage(d, sc, k, ntr, nte, dec, droop, "matched")
    raw_tr, raw_te = no.second_stage(d, fs, ntr, nte)
    r2 = no.decode_fold(ntr, nte, d, dec, raw_tr, raw_te)
    z, p = r2["te"][t]
    kept = submit.serialized_whorls({t: z[p > r2["thr"]]}, {t: d.hh[t]})[t]
    f1 = scoring.tree_f1(kept, d.labs[t])
    if abs(f1 - f1_saved) > 1e-12:
        raise RuntimeError(f"{t}: decoded F1 {f1} differs from the saved row {f1_saved}")
    return t, kept, f1, len(r)


def stem_rows(rows: Path, stem: pd.DataFrame) -> pd.DataFrame:
    """Held out stem rows of the entry with reference and predicted D (repeat 0)."""
    var = ensemble.stem_variants(pd.read_csv(rows / "stem_rows.csv", dtype={"TreeID": str}),
                                 pd.read_csv(rows / "stem_weights.csv"))
    e = pd.concat([var["ens"][var["ens"].source == "FI"], var["c6"][var["c6"].source != "FI"]])
    e = e[e.repeat == REPEAT].copy()
    ref = {t: (g.Z.to_numpy(), g.D.to_numpy()) for t, g in stem.groupby("TreeID")}
    e["d_ref"] = [float(np.interp(z, *ref[t])) for t, z in zip(e.TreeID, e.z)]
    e["d_pred"] = e.d_ref + e.e
    return e


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def tree_figure(t: str, source: str, pred_z, f1: float, n: int, branch, stem, srows, out: Path):
    x, _, z = io.load_cloud(Path("dataset/train/laz") / f"{t}.laz")
    rng = np.random.default_rng(0)
    keep = rng.choice(len(x), size=min(len(x), 60000), replace=False)
    lab = np.sort(branch.Z[branch.TreeID == t].to_numpy())
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 6.4), gridspec_kw={"width_ratios": [1.1, 1]},
                               sharey=True)
    xc = x[keep] - np.median(x[z < 2]) if (z < 2).any() else x[keep] - np.median(x)
    a.scatter(xc, z[keep], s=0.3, c="#9a9a9a", alpha=0.5, linewidths=0, rasterized=True)
    lo, hi = np.percentile(xc, [1, 99])
    span = max(abs(lo), abs(hi))
    for zz in lab:
        a.plot([-span * 1.15, -span * 1.02], [zz, zz], color=LAB, lw=1.2)
    for zz in pred_z:
        a.plot([span * 1.02, span * 1.15], [zz, zz], color=PRED, lw=1.2)
    a.set_xlim(-span * 1.2, span * 1.2)
    a.set_xlabel("x (m)", color=INK, fontsize=9)
    a.set_ylabel("height above ground (m)", color=INK, fontsize=9)
    a.set_title(f"whorls: labelled (left, {len(lab)}) and predicted (right, {len(pred_z)})",
                fontsize=9.5, color=INK, loc="left")
    style(a)
    ref = stem[stem.TreeID == t].sort_values("Z")
    p = srows[srows.TreeID == t].sort_values("z")
    b.plot(ref.D * 100, ref.Z, color=LAB, lw=2, label="reference")
    b.plot(p.d_pred * 100, p.z, color=PRED, lw=2, marker="o", ms=4, label="predicted (held out)")
    rmse = float(np.sqrt(np.mean(p.e ** 2)))
    b.set_xlabel("stem diameter (cm)", color=INK, fontsize=9)
    b.set_title(f"stem profile, RMSE {rmse * 100:.2f} cm", fontsize=9.5, color=INK, loc="left")
    b.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    b.set_xlim(left=0)
    style(b)
    fig.suptitle(f"{NAME[source]} training tree {t}: median whorl F1 of {n} {source} trees "
                 f"(F1 {f1:.3f}), held out CV predictions", fontsize=10.5, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def scatter_figure(e: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 6))
    m = float(max(e.d_ref.max(), e.d_pred.max())) * 100 * 1.03
    ax.plot([0, m], [0, m], color=MUTED, lw=1, ls="--")
    for s in ("FI", "SE", "NO"):
        g = e[e.source == s]
        rmse = float(np.sqrt(np.mean(g.e ** 2)))
        ax.scatter(g.d_ref * 100, g.d_pred * 100, s=8, c=COLOR[s], alpha=0.5, linewidths=0,
                   label=f"{NAME[s]}: {g.TreeID.nunique()} trees, RMSE {rmse * 100:.2f} cm",
                   rasterized=True, zorder={"FI": 2, "NO": 2.5, "SE": 3}[s])
    all_rmse = float(np.sqrt(np.mean(e.e ** 2)))
    ax.set_xlim(0, m)
    ax.set_ylim(0, m)
    ax.set_aspect("equal")
    ax.set_xlabel("reference diameter (cm)", color=INK, fontsize=9)
    ax.set_ylabel("predicted diameter, held out (cm)", color=INK, fontsize=9)
    ax.set_title(f"stem diameter, all training trees, CV repeat 0 (RMSE {all_rmse * 100:.2f} cm, "
                 "unweighted)", fontsize=9.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK, markerscale=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="cache/tmp/t41")
    ap.add_argument("--no_rows", default="cache/tmp/no28/t41_nocv_rows.csv")
    ap.add_argument("--out", default="docs")
    a = ap.parse_args()
    dataversion.use("dataset")
    trees, stem, branch, _ = io.load_train("dataset")
    heights = dict(zip(trees.TreeID, trees.height))
    labels = {t: np.sort(g.Z.to_numpy()) for t, g in branch.groupby("TreeID")}
    rows, out = Path(a.rows), Path(a.out)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    srows = stem_rows(rows, stem)
    fi = fi_whorls(rows, labels, heights)
    nw = no_whorls(Path(a.no_rows))
    for (t, z, f1, n), s in ((fi, "FI"), (nw, "NO")):
        tree_figure(t, s, z, f1, n, branch, stem, srows, out / f"whorls_stem_{s.lower()}.png")
        print(f"{s}: tree {t}, F1 {f1:.4f}, {len(z)} predicted whorls", flush=True)
    scatter_figure(srows, out / "stem_scatter.png")
    for f in sorted(out.glob("*.png")):
        f.chmod(0o600)
        print(f"{f}: {f.stat().st_size / 1e3:.0f} KB", flush=True)


if __name__ == "__main__":
    main()
