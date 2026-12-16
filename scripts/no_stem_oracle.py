"""Two mode oracle on the NO stem residuals (Task 42 part D).

usage: python scripts/no_stem_oracle.py [--out results/audit/task42_no_stem.txt]

The c6 NO errors of the Task 41 stem CV (cache/tmp/t41/stem_rows.csv: standard split, repeats 0 to 9,
NO by plot, v2 labels, evaluation heights) projected per tree and repeat on two modes
(pcw.nostem.mode_basis: scale, lower against mid taper). The SSE removable is test weighted as the
stem score (scoring.test_weights). The ridge step runs only when at least 10 percent is removable:
per outer fold of the same rows a ridge from the tree features (pcw.nostem.mode_features: class 4
opposing sector width over 2 to 10 m, its spread, live crown base, envelope slope) to the two oracle
coefficients of the training trees, the penalty chosen by 3 inner folds grouped by plot (test
weighted SSE after the correction); the held out trees get D minus the predicted modes. Rule: NO SSE
(test weighted) at least 10 percent lower, and lower still without the most favourable plot.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, io, nostem, scoring

ROWS = Path("cache/tmp/t41/stem_rows.csv")
GATE = 0.10


ALPHAS = (0.1, 1.0, 10.0, 100.0)
FEATS = ["w4", "w4_sd", "lcb", "env"]
CACHE = Path("cache/tmp/t42/no_mode_feats.csv")


def _feat(item):
    import laspy
    t, p = item
    las = laspy.read(p)
    return {"TreeID": t, **nostem.mode_features(las.x, las.y, las.z, las.classification)}


def features() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_csv(CACHE, dtype={"TreeID": str})
    items = [(p.stem, p) for split in ("train", "test")
             for p in sorted((Path("dataset") / split / "laz").glob("plot*.laz"))]
    with Pool(4) as pool:
        f = pd.DataFrame(pool.map(_feat, items))
    f.to_csv(CACHE, index=False)
    CACHE.chmod(0o600)
    return f


def _fit(x, y, alpha):
    from sklearn.linear_model import Ridge
    mu, sd = np.nanmedian(x, axis=0), np.nanstd(x, axis=0) + 1e-9
    xs = np.nan_to_num((x - mu) / sd)
    m = Ridge(alpha=alpha).fit(xs, y)
    return lambda q: m.predict(np.nan_to_num((q - mu) / sd))


def corrected(g, coef, refs) -> np.ndarray:
    """Errors of one tree after removing the predicted modes."""
    rz = refs[g.TreeID.iloc[0]]
    ref = np.interp(g.z, rz.Z, rz.D)
    d = ref + g.e.to_numpy()
    return nostem.apply_modes(g.z.to_numpy(), d, float(g.H.iloc[0]), coef) - ref


def ridge_rows(rows, o, feats, refs, w, plot) -> pd.DataFrame:
    """Per outer fold: the ridge on the training trees, the held out errors before and after."""
    from sklearn.model_selection import GroupKFold
    fx = feats.set_index("TreeID")[FEATS]
    out = []
    for (r, k), g in rows.groupby(["repeat", "fold"]):
        ore = o[o.repeat == r].set_index("TreeID")
        test_ids = sorted(g.TreeID.unique())
        train_ids = sorted(set(ore.index) - set(test_ids))
        x_tr, y_tr = fx.loc[train_ids].to_numpy(float), ore.loc[train_ids, ["scale", "tilt"]].to_numpy()
        grp = np.array([plot[t] for t in train_ids])
        best, best_sse = ALPHAS[0], np.inf
        rr = rows[rows.repeat == r]
        for a in ALPHAS:
            sse = 0.0
            for i, j in GroupKFold(3).split(x_tr, groups=grp):
                f = _fit(x_tr[i], y_tr[i], a)
                for t in np.array(train_ids)[j]:
                    gt = rr[rr.TreeID == t]
                    e = corrected(gt, f(fx.loc[[t]].to_numpy(float))[0], refs)
                    sse += w[t] * float(e @ e)
            if sse < best_sse:
                best, best_sse = a, sse
        f = _fit(x_tr, y_tr, best)
        for t, gt in g.groupby("TreeID"):
            c = f(fx.loc[[t]].to_numpy(float))[0]
            e1 = corrected(gt, c, refs)
            e0 = gt.e.to_numpy()
            out.append({"repeat": r, "fold": k, "TreeID": t, "plot": plot[t], "w": w[t], "n": len(e0),
                        "sse": float(e0 @ e0), "sse_ridge": float(e1 @ e1), "alpha": best,
                        "scale": c[0], "tilt": c[1]})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/audit/task42_no_stem.txt")
    a = ap.parse_args()
    dataversion.use("dataset")
    trees, stem, _, _ = io.load_train("dataset")
    laz = Path("dataset/test/laz")
    test = pd.DataFrame({"TreeID": [p.stem for p in sorted(laz.glob("*.laz"))]})
    test["source"] = test.TreeID.map(io.source_from_name)
    test["height"] = [io.tree_height(laz / f"{t}.laz") for t in test.TreeID]
    w = scoring.test_weights(trees, test)
    rows = pd.read_csv(ROWS, dtype={"TreeID": str})
    rows = rows[(rows.member == "c6") & (rows.source == "NO")]
    o = nostem.mode_oracle(rows, stem)
    o["w"] = o.TreeID.map(w)
    tot = float((o.w * o.sse).sum())
    left = float((o.w * o.sse_left).sum())
    scale_only = []
    for (r, t), g in rows.groupby(["repeat", "TreeID"]):  # scale mode alone, for the record
        rz = stem[stem.TreeID == t].sort_values("Z")
        d_pred = np.interp(g.z, rz.Z, rz.D) + g.e.to_numpy()
        x = nostem.mode_basis(g.z.to_numpy(), d_pred, float(g.H.iloc[0]))[:, :1]
        e = g.e.to_numpy()
        res = e - x @ np.linalg.lstsq(x, e, rcond=None)[0]
        scale_only.append(w[t] * float(res @ res))
    share = 1 - left / tot
    per_rep = o.groupby("repeat").apply(lambda g: 1 - (g.w * g.sse_left).sum() / (g.w * g.sse).sum(),
                                        include_groups=False)
    n_rows = int(o.n.sum())
    lines = ["Task 42 part D: NO stem oracle, two modes per tree (scale; lower against mid taper)",
             "c6 NO errors of the Task 41 stem CV (standard split, repeats 0 to 9, NO grouped by plot, v2 labels,",
             f"{rows.TreeID.nunique()} trees, {n_rows} evaluation heights), test weights", "",
             (f"NO RMSE (test weighted) {np.sqrt(tot / float((o.w * o.n).sum())):.5f} m; after the oracle "
             f"{np.sqrt(left / float((o.w * o.n).sum())):.5f} m"),
             (f"SSE removable by the two modes: {share:.1%} (per repeat {per_rep.min():.1%} to {per_rep.max():.1%}); "
             f"scale mode alone {1 - sum(scale_only) / tot:.1%}"),
             (f"fitted per tree: scale median {o.scale.median():+.3f} (IQR {o.scale.quantile(.25):+.3f} to "
             f"{o.scale.quantile(.75):+.3f}), tilt median {o.tilt.median():+.3f} (IQR {o.tilt.quantile(.25):+.3f} "
             f"to {o.tilt.quantile(.75):+.3f})"),
             "note: an upper bound, 2 coefficients fitted per tree on its own 16 to 32 heights", "",
             (f"Gate: at least {GATE:.0%} of NO SSE removable before a ridge on crown features is tried: "
             f"{'OPEN' if share >= GATE else 'CLOSED'}")]
    if share >= GATE:
        refs = {t: g.sort_values("Z") for t, g in stem.groupby("TreeID")}
        plot = {t: io.group_of(t) for t in o.TreeID.unique()}
        rr = ridge_rows(rows, o, features(), refs, w, plot)
        tot0, tot1 = float((rr.w * rr.sse).sum()), float((rr.w * rr.sse_ridge).sum())
        gain = 1 - tot1 / tot0
        by = rr.assign(a=rr.w * rr.sse, b=rr.w * rr.sse_ridge).groupby("plot")[["a", "b"]].sum()
        drops = {p: 1 - (tot1 - by.loc[p, "b"]) / (tot0 - by.loc[p, "a"]) for p in by.index}
        worst = min(drops, key=drops.get)
        per_rep = rr.groupby("repeat").apply(lambda g: 1 - (g.w * g.sse_ridge).sum() / (g.w * g.sse).sum(),
                                             include_groups=False)
        nn = float((rr.w * rr.n).sum())
        passed = gain >= GATE and drops[worst] > 0
        lines += ["", "Ridge on the tree features (fitted per outer fold, penalty by 3 inner folds grouped by plot):",
                  (f"  NO RMSE {np.sqrt(tot0 / nn):.5f} m -> {np.sqrt(tot1 / nn):.5f} m; SSE reduction {gain:+.1%} "
                  f"(per repeat {per_rep.min():+.1%} to {per_rep.max():+.1%}; negative = higher SSE); without the "
                  f"best plot ({worst}) {drops[worst]:+.1%}"),
                  "  penalty chosen: " + ", ".join(f"{a:g} x{n}" for a, n in rr.drop_duplicates(["repeat", "fold"])
                                                   .alpha.value_counts().sort_index().items()),
                  f"  plots better / worse: {int((by.b < by.a).sum())} / {int((by.b > by.a).sum())} of {len(by)}",
                  "  caveat: the coefficients of a training tree come from its own c6 CV errors, whose model saw",
                  "  the held out trees (one level of stacking, not nested)",
                  (f"Rule: NO SSE at least 10 percent lower and lower without the best plot. VERDICT D: "
                  f"{'PASS' if passed else 'fail'}")]
    else:
        lines += ["VERDICT D: gate closed, no ridge"]
    Path(a.out).write_text("\n".join(lines) + "\n")
    Path(a.out).chmod(0o600)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
