"""NO crown shell features in the tooth classifier (pcw.noshell), Task 42 part C.

usage: python scripts/no_shell.py cache [--workers 8]
       python scripts/no_shell.py cv [--seeds 0,1,2]
       python scripts/no_shell.py report [--out results/audit/task42_no_shell.txt]

cache   shell profiles of the NO training and test clouds (cached per tree)
cv      pcw.no.cv_teeth with the shell features of every tooth beside the context features of the
        second stage (the first stage, its heat and droop members, and the context features frozen as
        shipped); standard repeats, NO trees grouped by plot; rows to cache/tmp/t42/no_shell_teeth.csv
report  tooth AUC on the held out scored teeth (raw second stage scores, base against plus), per repeat,
        height quarter and plot; official F1 of both decoded at their own F* / 2; the rule
Rule: incremental AUC at least +0.015, F1 gain at least +0.005 with 80 percent of plot resamples and
at least +0.005 without the most favourable plot, and an AUC gain in every height quarter.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, no, noshell, notooth

OUT = Path("cache/tmp/t42")
NO_COMB = {"comb": {"start": 0.0, "spacing": 0.3}}  # row() needs a comb for f1_comb, unused here
AUC_BAR, F1_BAR = 0.015, 0.005


def clouds() -> dict:
    out = {}
    for split in ("train", "test"):
        for p in sorted((Path("dataset") / split / "laz").glob("plot*.laz")):
            out[p.stem] = p
    return out


def _one(item):
    dataversion.use("dataset")
    t, p = item
    return t, noshell.cache_profile(t, p)


def stage_cache(workers: int) -> None:
    with Pool(workers) as pool:
        for t, w in pool.imap_unordered(_one, sorted(clouds().items())):
            print(f"{t}: {'written' if w else 'cached'}", flush=True)


def stage_cv(seeds) -> None:
    d = no.Data(prof_version="1")
    prof = {t: noshell.load_profile(t) for t in d.ids}
    memo = {}

    def feats(t, z):
        key = (t, z[0] if len(z) else 0.0, len(z), round(float(np.diff(z[:2]).sum()), 4))
        if key not in memo:
            memo[key] = noshell.tooth_features(prof[t], z)
        return memo[key]

    def extra(seed, k, ntr, nte, fs):
        return {t: feats(t, fs["teeth"][t]) for t in ntr + nte}

    teeth, _, folds = no.cv_teeth(d, seeds, add_features=extra)
    for df, name in ((teeth, "no_shell_teeth.csv"), (folds, "no_shell_folds.csv")):
        df.to_csv(OUT / name, index=False)
        (OUT / name).chmod(0o600)
    print("done", flush=True)


def stage_report(out: str) -> None:
    from pcw import nodecode
    d = no.Data(prof_version="1")
    teeth = pd.read_csv(OUT / "no_shell_teeth.csv", dtype={"TreeID": str})
    folds = pd.read_csv(OUT / "no_shell_folds.csv").set_index(["repeat", "fold"])
    te = teeth[teeth.role == "test"]
    # the base of this run is the shipped decoder: it must equal the Task 42 cache
    ref = pd.read_csv(OUT / "no_teeth.csv", dtype={"TreeID": str})
    ref = ref[ref.role == "test"]
    if len(ref) != len(te) or not np.allclose(ref.p.to_numpy(), te.p_base.to_numpy(), atol=1e-12):
        raise RuntimeError("the base of the shell run is not the cached context_matched")
    a = te[te.scored].copy()
    a["quarter"] = np.minimum((4 * a.z / a.H).astype(int), 3) + 1
    lines = ["Task 42 part C: NO crown shell features (pcw.noshell) in the tooth classifier (second stage, the",
             "first stage and the context features as shipped); standard repeats 0 to 2, 33 NO trees grouped by",
             "plot, held out scored comb_cm teeth, raw second stage scores", ""]

    def aucs(g):
        return pd.Series({"base": notooth.auc(g.y, g.s_base), "plus": notooth.auc(g.y, g.s),
                          "teeth": len(g), "hit rate": g.y.mean()})

    per = a.groupby("repeat").apply(aucs, include_groups=False)
    per["plus - base"] = per.plus - per.base
    lines += ["Tooth AUC per repeat:", per.round(4).to_string()]
    inc = float(per["plus - base"].mean())
    lines.append(f"incremental AUC (mean over repeats) {inc:+.4f}; bar {AUC_BAR:+.3f}")
    q = a.groupby(["quarter", "repeat"]).apply(aucs, include_groups=False).groupby("quarter").mean()
    q["plus - base"] = q.plus - q.base
    lines += ["", "by height quarter (mean over repeats):", q.round(4).to_string()]
    pl = a.groupby(["plot", "repeat"]).apply(aucs, include_groups=False).groupby("plot").mean()
    pl["plus - base"] = pl.plus - pl.base
    lines += ["", "by plot (mean over repeats):", pl.round(4).to_string(),
              f"plots with plus above base: {int((pl['plus - base'] > 0).sum())} of {len(pl)}"]
    # each shell feature alone on the held out scored teeth of repeat 0 (a view, nothing is tuned)
    r0 = te[(te.repeat == 0) & te.scored]
    fx = pd.concat([noshell.tooth_features(noshell.load_profile(t), g.z.to_numpy())
                    for t, g in r0.groupby("TreeID", sort=False)], ignore_index=True)
    y0 = np.concatenate([g.y.to_numpy() for _, g in r0.groupby("TreeID", sort=False)])
    single = pd.Series({c: notooth.auc(y0, fx[c].fillna(fx[c].median()).to_numpy()) for c in fx.columns})
    dev = (single - 0.5).abs().sort_values(ascending=False)
    lines += ["", f"each shell feature alone (held out scored teeth, repeat 0, {len(y0)} teeth): largest |AUC - 0.5| "
              + ", ".join(f"{c} {single[c]:.3f}" for c in dev.index[:6])
              + f"; median |AUC - 0.5| {dev.median():.3f}"]
    rows = []
    for (r, k, t), g in te.groupby(["repeat", "fold", "TreeID"]):
        f = folds.loc[(r, k)]
        z = g.z.to_numpy()
        for name, keep in (("base", g.p_base.to_numpy() > f.thr_base), ("shell", g.p.to_numpy() > f.thr)):
            rows.append(no.row(r, k, t, name, z[keep], d, NO_COMB, plot=d.plot[t], n_lab=len(d.labs[t])))
    rows = pd.DataFrame(rows)
    rr = nodecode.rule(rows, "base", "shell", F1_BAR, F1_BAR)
    base_f1 = rows[rows.decoder == "base"].f1.mean()
    lines += ["", f"NO F1 at F* / 2: base {base_f1:.4f} (Task 39 part D 0.4330), shell "
              f"{rows[rows.decoder == 'shell'].f1.mean():.4f}; gain {rr['gain']:+.4f} (per repeat "
              + ", ".join(f"{v:+.4f}" for v in rr["per_repeat"].values())
              + f"), share {rr['share']:.3f}, without the best plot ({rr['drop_group']}) {rr['drop_gain']:+.4f}"]
    passed = inc >= AUC_BAR and rr["pass_gain"] and rr["pass_share"] and rr["pass_drop"] \
        and bool((q["plus - base"] > 0).all())
    lines += ["", "Rule: incremental tooth AUC at least +0.015, NO F1 gain at least +0.005 (80 percent of plot",
              "resamples, at least +0.005 without the best plot), the AUC gain present in every height quarter.",
              f"VERDICT C: {'PASS' if passed else 'fail'}"]
    Path(out).write_text("\n".join(lines) + "\n")
    Path(out).chmod(0o600)
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("cache", "cv", "report"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results/audit/task42_no_shell.txt")
    a = ap.parse_args()
    dataversion.use("dataset")
    if a.stage == "cache":
        stage_cache(a.workers)
    elif a.stage == "cv":
        stage_cv([int(s) for s in a.seeds.split(",")])
    else:
        stage_report(a.out)


if __name__ == "__main__":
    main()
