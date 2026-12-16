"""Tables and the decision rule for the stem candidates, from the row errors that
scripts/stem_cv.py wrote.

usage: python scripts/stem_report.py [--out results/audit/task38_stem.txt]
       python scripts/stem_report.py --a5 --out results/audit/task40_stem_a5.txt
           --decisions results/audit/task40_decisions.csv      (Task 40: adds A5, rows t40_fise_a5_*)

Base is stem_c6: FI and SE from the q30 radius model, NO from c4 plus the offset of 3 inner folds.
Candidates, each changing the rows of one source (the others stay at the base, so the squared errors
add): A1 ramp radius, A2 blend radius with the anchored taper, A3 mean of the c4 (track) and c6 (q30)
profiles, each for FI and for SE; A4 joint NO fit; probes S1 (SE from the tracked radius, stem_c4) and
S2 (NO offset of 5 inner folds). Rule (pcw.stemcand.paired_test): pooled RMSE gain at least 0.00010 m,
at least 80 percent of the resamples favour it, and the gain stays at least 0.00010 m without the group
of the source that helps most. Resampling is within each source over its groups (FI hundreds digit, SE
site, NO plot), the per group sums averaged over the repeats.
A5 (Task 40): q30 radius below s H and the tracked radius above, s fitted on inner folds of the outer
training trees (pcw.stemcand.choose_switch); with --a5 the decisions file holds the A5 rows only.
Regions fixed before the runs: tall FI = trees of 27 m and more, upper stem = z at least 0.6 H; short SE =
trees under 15 m.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, io, scoring, stemcand

TMP = Path("cache/tmp")
TALL, UPPER, SHORT = 27.0, 0.6, 15.0


def load(part, v, prefix="t38"):
    fs = sorted(TMP.glob(f"{prefix}_{part}_{v}_*_*.csv"))
    fs = [f for f in fs if not f.name.startswith(f"{prefix}_{part}_fits")]
    if not fs:
        raise FileNotFoundError(f"no {prefix}_{part}_{v} files in cache/tmp")
    d = pd.concat([pd.read_csv(f, dtype={"TreeID": str}) for f in fs], ignore_index=True)
    if d.duplicated(["repeat", "TreeID", "z"]).any():
        raise ValueError(f"duplicate rows in {part} {v}")
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/audit/task38_stem.txt")
    ap.add_argument("--decisions", default="results/audit/task38_decisions.csv")
    ap.add_argument("--boot", type=int, default=stemcand.N_BOOT)
    ap.add_argument("--a5", action="store_true", help="add A5 (Task 40) from the t40 rows")
    a = ap.parse_args()
    dataversion.use("dataset")
    trees, _, _, _ = io.load_train("dataset")
    laz = Path("dataset/test/laz")
    test = pd.DataFrame({"TreeID": [p.stem for p in sorted(laz.glob("*.laz"))]})
    test["source"] = test.TreeID.map(io.source_from_name)
    test["height"] = [io.tree_height(laz / f"{t}.laz") for t in test.TreeID]
    w = scoring.test_weights(trees, test)
    lines = []

    def say(x=""):
        print(x, flush=True)
        lines.append(str(x))

    pd.set_option("display.width", 250)
    fise = {v: load("fise", v) for v in ("track", "q30", "a1", "a2")}
    if a.a5:
        fise["a5"] = load("fise", "a5", "t40")
    no = {v: load("no", v) for v in ("c4", "c6", "s2", "a4")}
    for v in fise:  # same rows in every variant
        key = fise["q30"][["repeat", "TreeID", "z"]]
        if not key.equals(fise[v][["repeat", "TreeID", "z"]]):
            raise ValueError(f"{v} rows differ from q30 rows")
    a3 = fise["q30"].copy()
    a3["e"] = (fise["q30"].e.to_numpy() + fise["track"].e.to_numpy()) / 2
    fise["a3"] = a3
    reps = sorted(fise["q30"].repeat.unique())
    say(f"Task {'40' if a.a5 else '38'} stem candidates: {len(reps)} repeats, FI and SE {fise['q30'].TreeID.nunique()} trees, "
        f"NO {no['c6'].TreeID.nunique()} trees, v2 labels, test weights, official rule")

    def src(d, s):
        return d[d.source == s]

    def combo(fi="q30", se="q30", n="c6"):
        return pd.concat([src(fise[fi], "FI"), src(fise[se], "SE"), no[n]], ignore_index=True)

    base_err = combo()
    base_tab = stemcand.group_table(base_err, w)
    per_rep = scoring.score_by(base_err, w, "repeat")
    say(f"\nBase stem_c6 pooled RMSE {per_rep.mean():.5f} (sd over repeats {per_rep.std():.5f}); on the "
        f"group table {stemcand.pooled_rmse(base_tab):.5f}")
    t21 = TMP / "t21_err_q30.csv"
    if t21.exists():
        old = pd.read_csv(t21, dtype={"TreeID": str})
        m = old.merge(fise["q30"], on=["repeat", "TreeID", "z"], suffixes=("_t21", ""))
        say(f"check: q30 errors against the Task 21 run on {len(m)} shared rows: max abs difference "
            f"{np.abs(m.e_t21 - m.e).max():.2e}")
    no_w = scoring.score_by(no["c6"], w, "repeat")
    say(f"check: NO c6 RMSE {no_w.mean():.5f} (sd {no_w.std():.5f}); Task 21 offset by plot, 10 repeats: 0.01460")

    # ------------------------------------------------------------ per source and pooled
    names = {"c6 (base)": ("q30", "q30", "c6"), "c4 (track, no offset)": ("track", "track", "c4"),
             "S1 SE from c4": ("q30", "track", "c6"), "S2 NO offset 5 folds": ("q30", "q30", "s2"),
             "A1 ramp FI": ("a1", "q30", "c6"), "A1 ramp SE": ("q30", "a1", "c6"),
             "A2 blend FI": ("a2", "q30", "c6"), "A2 blend SE": ("q30", "a2", "c6"),
             "A3 mean c4,c6 FI": ("a3", "q30", "c6"), "A3 mean c4,c6 SE": ("q30", "a3", "c6"),
             "A4 joint NO": ("q30", "q30", "a4")}
    if a.a5:
        names["A5 switch FI"] = ("a5", "q30", "c6")  # s is chosen on the FI error: FI only
    rows = []
    for name, (fi, se, n) in names.items():
        e = combo(fi, se, n)
        r = {"candidate": name}
        for s in ("FI", "SE", "NO"):
            sc = scoring.score_by(src(e, s), w, "repeat")
            r[s] = f"{sc.mean():.5f} ({sc.std():.5f})"
        sc = scoring.score_by(e, w, "repeat")
        r["pooled"] = f"{sc.mean():.5f} ({sc.std():.5f})"
        r["pooled diff"] = f"{(sc - per_rep).mean():+.5f}"
        rows.append(r)
    say("\nRMSE by source and pooled, mean over repeats (sd), test weighted:")
    say(pd.DataFrame(rows).to_string(index=False))

    # ------------------------------------------------------------ regions
    def region(d, s, mask):
        g = src(d, s)
        g = g[mask(g)]
        ww = g.TreeID.map(w).to_numpy()
        return np.sqrt(np.average(g.e**2, weights=ww)), np.average(g.e, weights=ww), g.TreeID.nunique()

    fi_up = lambda g: (g.H >= TALL) & (g.z >= UPPER * g.H)
    se_sh = lambda g: g.H < SHORT
    say(f"\nTall FI upper stems (trees of {TALL:.0f} m and more, z at least {UPPER} H) and short SE trees "
        f"(under {SHORT:.0f} m): RMSE and bias (m), weighted, all repeats")
    reg = []
    for name, d in (("track (c4)", fise["track"]), ("q30 (c6)", fise["q30"]), ("A1 ramp", fise["a1"]),
                    ("A2 blend", fise["a2"]), ("A3 mean c4,c6", fise["a3"]),
                    *((("A5 switch", fise["a5"]),) if a.a5 else ())):
        r1, b1, n1 = region(d, "FI", fi_up)
        r2, b2, n2 = region(d, "SE", se_sh)
        r3, b3, _ = region(d, "FI", lambda g: g.z >= 0)
        r4, b4, _ = region(d, "SE", lambda g: g.z >= 0)
        reg.append({"model": name, f"FI tall upper ({n1})": f"{r1:.5f} / {b1:+.5f}",
                    f"SE short ({n2})": f"{r2:.5f} / {b2:+.5f}", "FI all": f"{r3:.5f} / {b3:+.5f}",
                    "SE all": f"{r4:.5f} / {b4:+.5f}"})
    say(pd.DataFrame(reg).to_string(index=False))

    # ------------------------------------------------------------ decisions
    cases = [("S1 SE from c4", "SE", "SE", "track"), ("S2 NO offset 5 folds", "NO", "NO", "s2"),
             ("A1 ramp FI", "FI", "FI", "a1"), ("A1 ramp SE", "SE", "SE", "a1"),
             ("A2 blend FI", "FI", "FI", "a2"), ("A2 blend SE", "SE", "SE", "a2"),
             ("A3 mean c4,c6 FI", "FI", "FI", "a3"), ("A3 mean c4,c6 SE", "SE", "SE", "a3"),
             ("A4 joint NO", "NO", "NO", "a4")]
    if a.a5:
        cases += [("A5 switch FI", "FI", "FI", "a5")]
    dec = []
    for name, s, _, v in cases:
        cand_err = no[v] if s == "NO" else fise[v]
        cand = stemcand.group_table(pd.concat([base_err[base_err.source != s], src(cand_err, s)],
                                              ignore_index=True), w)
        r = stemcand.paired_test(base_tab, cand, s, n_boot=a.boot)
        dec.append({"candidate": name, "source": s, **r})
    d = pd.DataFrame(dec)
    d["base_rmse"] = stemcand.pooled_rmse(base_tab)
    d["decision"] = np.where(d["pass"], "PROMOTE", "no")
    show = d.assign(gain=d.gain.map("{:+.5f}".format), boot=[f"{m:+.5f} ({s:.5f})" for m, s in
                                                           zip(d.boot_mean, d.boot_sd)],
                    share=d.share.map("{:.3f}".format),
                    drop=[f"{g:+.5f} ({k})" for g, k in zip(d.drop_gain, d.drop_group)])
    say(f"\nDecision rule (gain >= {stemcand.MIN_GAIN:.5f} m, share >= {stemcand.MIN_SHARE}, gain without the "
        f"best group >= {stemcand.MIN_GAIN:.5f} m; {a.boot} resamples). Gain = base minus candidate pooled RMSE, "
        "positive is better.")
    say(show[["candidate", "source", "gain", "boot", "share", "drop", "pass_gain", "pass_share", "pass_drop",
              "decision"]].to_string(index=False))
    say("A candidate that is worse than the base shows a negative gain. S1 and S2 are probes, the rule is "
        "shown for them but they are built whatever it says.")
    # ------------------------------------------------------------ group detail for the promoted and the probes
    say("\nPer group change of the weighted squared error (candidate minus base, in units of 1e-6 m2 of the "
        "pooled mean square error; negative is better):")
    tot = base_tab.wn.sum()
    for name, s, _, v in cases:
        cand_err = no[v] if s == "NO" else fise[v]
        ct = stemcand.group_table(src(cand_err, s), w)
        bt = base_tab.xs(s, level="source")
        diff = ((ct.sse - bt.sse) / tot * 1e6).round(2)
        say(f"  {name}: " + ", ".join(f"{g} {x:+.2f}" for g, x in diff.items()))

    # ------------------------------------------------------------ fitted parameters
    say("\nFitted parameters over the outer folds (mean, sd):")
    fit_files = sorted(TMP.glob("t38_fise_fits_*.csv")) + (sorted(TMP.glob("t40_fise_fits_a5_*.csv")) if a.a5 else [])
    fp = pd.concat([pd.read_csv(f) for f in fit_files if f.stat().st_size >= 2], ignore_index=True)
    for v, g in fp.groupby("variant"):  # runs without a fitted radius write an empty file
        cols = [c for c in g.columns if c not in ("variant", "repeat", "fold") and g[c].notna().any()]
        if v == "a5_inner":
            say("  a5 inner test weighted FI mse by switch height (mean over outer folds, 1e-4 m2): "
                + "; ".join(f"{c[4:]} {g[c].mean() * 1e4:.4f}" for c in cols))
            continue
        say(f"  {v}: " + "; ".join(f"{c} {g[c].mean():.3f} ({g[c].std():.3f})" for c in cols))
        if v == "a5":
            say("  a5 switch chosen: " + ", ".join(f"{k:.2f} x{n}" for k, n in
                                                  g.switch.value_counts().sort_index().items()))
    nf = pd.concat([pd.read_csv(f) for f in sorted(TMP.glob("t38_no_fits_*.csv"))], ignore_index=True)
    cols = [c for c in nf.columns if c not in ("repeat", "fold", "lam")]
    say("  NO: " + "; ".join(f"{c} {nf[c].mean():+.4f} ({nf[c].std():.4f})" for c in cols))
    say("  NO lam chosen: " + ", ".join(f"{k} x{v}" for k, v in nf.lam.value_counts().sort_index().items()))
    Path(a.out).write_text("\n".join(lines) + "\n")
    Path(a.out).chmod(0o600)
    if a.a5:
        d = d[d.candidate.str.startswith("A5")]
    d.drop(columns=["drop_group"]).assign(drop_group=d.drop_group).to_csv(a.decisions, index=False)
    Path(a.decisions).chmod(0o600)


if __name__ == "__main__":
    main()
