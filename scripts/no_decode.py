"""NO decoding on the cached context_matched tooth probabilities (pcw.nodecode).

usage: python scripts/no_decode.py cache [--seeds 0,1,2]
       python scripts/no_decode.py report [--out results/audit/task42_no_decode.txt]

cache   pcw.no.cv_teeth on the standard repeats (NO trees grouped by plot): every comb tooth of the
        training and held out trees of every fold with its first stage and context probability, the
        matched 1 cm heat of the held out trees, the fold thresholds and comb; checks that keeping
        p > F* / 2 reproduces the context_matched@1 rows of no_cal (cache/tmp/no28/t41_nocv_rows.csv)
report  B1 (interval scheduling of the tooth mass) and B2 (endpoint rules) against the shipped comb,
        the paired rule per plot, per repeat, and without the best plot
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import decode, no, nodecode

OUT = Path("cache/tmp/t42")
NO_COMB = {"comb": {"start": 0.0, "spacing": 0.3}}  # row() needs a comb for f1_comb, unused here
BASE_ROWS = Path("cache/tmp/no28/t41_nocv_rows.csv")


def save(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    df.to_csv(OUT / name, index=False)
    (OUT / name).chmod(0o600)


def load_cache():
    teeth = pd.read_csv(OUT / "no_teeth.csv", dtype={"TreeID": str})
    folds = pd.read_csv(OUT / "no_folds.csv")
    with np.load(OUT / "no_heat.npz", allow_pickle=False) as f:
        heat = {tuple(k.split("|")): f[k] for k in f.files}
    heat = {(int(a), int(b), t): v for (a, b, t), v in heat.items()}
    return teeth, heat, folds


def base_check(teeth: pd.DataFrame, folds: pd.DataFrame, d) -> pd.DataFrame:
    """Rows of the shipped decoder (p > F* / 2) from the cache, checked against no_cal's CV rows."""
    thr = folds.set_index(["repeat", "fold"]).thr
    rows = []
    for (r, k, t), g in teeth[teeth.role == "test"].groupby(["repeat", "fold", "TreeID"]):
        z, p = g.z.to_numpy(), g.p.to_numpy()
        rows.append(no.row(r, k, t, "base", z[p > thr[(r, k)]], d, NO_COMB, plot=d.plot[t],
                           n_lab=len(d.labs[t])))
    got = pd.DataFrame(rows)
    ref = pd.read_csv(BASE_ROWS, dtype={"TreeID": str})
    ref = ref[ref.decoder == "context_matched@1"]
    m = got.merge(ref, on=["repeat", "TreeID"], suffixes=("", "_ref"))
    if len(m) != len(ref) or not np.allclose(m.f1, m.f1_ref, atol=1e-12) or not (m.n == m.n_ref).all():
        raise RuntimeError("the cached teeth do not reproduce context_matched@1")
    return got


def stage_cache(seeds) -> None:
    d = no.Data(prof_version="1")
    teeth, heat, folds = no.cv_teeth(d, seeds)
    save(teeth, "no_teeth.csv")
    save(folds, "no_folds.csv")
    np.savez_compressed(OUT / "no_heat.npz", **{f"{r}|{k}|{t}": v for (r, k, t), v in heat.items()})
    (OUT / "no_heat.npz").chmod(0o600)
    got = base_check(teeth, folds, d)
    print(f"cache written: {len(teeth)} teeth, {len(heat)} held out trees; base reproduces "
          f"context_matched@1 (F1 {got.f1.mean():.4f})", flush=True)


def fold_rows(teeth, heat, folds, d) -> tuple:
    """Held out rows of the shipped decoder, B1 (uniform, heat) and B2 (with and without shifts)."""
    rows, info = [], []
    for (r, k), g in teeth.groupby(["repeat", "fold"]):
        f = folds[(folds.repeat == r) & (folds.fold == k)].iloc[0]
        thr = f.thr

        def start(h, f=f):
            return decode.start_height((f.a, f.b), h)

        tr = g[g.role == "train"]
        samples = nodecode.end_samples([(t, d.hh[t], d.labs[t]) for t in tr.TreeID.unique()], start)
        ps, bs, ts, ys = [], [], [], []
        for t, x in tr.groupby("TreeID"):
            x = x[x.scored]
            pb, pt = nodecode.end_probs(x.z.to_numpy(), d.hh[t], start(d.hh[t]), samples, leave=t)
            ps.append(x.p.to_numpy())
            bs.append(pb)
            ts.append(pt)
            ys.append(x.y.to_numpy())
        model = nodecode.fit_end_map(*(np.concatenate(v) for v in (ps, bs, ts, ys)))
        info.append({"repeat": r, "fold": k, "coef_logit_p": model.coef_[0][0], "coef_log_pb": model.coef_[0][1],
                     "coef_log_pt": model.coef_[0][2], "intercept": model.intercept_[0]})
        for t, x in g[g.role == "test"].groupby("TreeID"):
            z, p, h = x.z.to_numpy(), x.p.to_numpy(), d.hh[t]
            keep = p > thr
            ht = heat[(r, k, t)]
            pb, pt = nodecode.end_probs(z, h, start(h), samples)
            q = nodecode.end_q(model, p, pb, pt)
            rows_ = int(np.floor(h * 100 + 1e-6)) + 1
            wh = nodecode.window_mass(nodecode.tooth_mass(z, p, rows_, ht))

            def qshift(c, wh=wh, h=h, model=model, samples=samples, start=start):
                b, u = nodecode.end_probs(np.asarray(c) / 100.0, h, start(h), samples)
                return nodecode.end_q(model, wh[np.clip(c, 0, len(wh) - 1)], b, u)

            out = {"base": z[keep],
                   "b1_uniform": nodecode.b1_centres(z, p, keep, h),
                   "b1_heat": nodecode.b1_centres(z, p, keep, h, ht),
                   "b2": nodecode.b2_decode(z, p, keep, thr, q, qshift),
                   "b2_no_shift": nodecode.b2_decode(z, p, keep, thr, q)}
            for name, zz in out.items():
                rows.append(no.row(r, k, t, name, zz, d, NO_COMB, plot=d.plot[t], n_lab=len(d.labs[t]),
                                   changed=not np.array_equal(np.round(zz, 2), np.round(z[keep], 2))))
    return pd.DataFrame(rows), pd.DataFrame(info)


def stage_report(out: str) -> None:
    d = no.Data(prof_version="1")
    teeth, heat, folds = load_cache()
    base = base_check(teeth, folds, d)
    rows, info = fold_rows(teeth, heat, folds, d)
    if not np.allclose(rows[rows.decoder == "base"].f1.to_numpy(), base.sort_values(["repeat", "fold", "TreeID"]).f1):
        raise RuntimeError("base rows differ from the cache check")
    save(rows, "no_decode_rows.csv")
    pd.set_option("display.width", 250)
    lines = ["Task 42 part B: NO decoders on the cached context_matched tooth probabilities",
             "standard repeats 0 to 2, 33 NO trees grouped by plot (16 plots), official F1 at 0.05 m after the",
             "branch file round trip; base = the shipped comb (context_matched@1, keep p > F* / 2), reproduced",
             f"from the cache (F1 {base.f1.mean():.4f}, Task 39 part D 0.4330)", ""]
    tab = no.cv_table(rows, "base")
    tab["predictions"] = rows.groupby("decoder").n.sum()
    tab["trees changed"] = rows.groupby("decoder").changed.mean()
    lines.append(tab.drop(columns=["PASS"]).round(4).to_string())
    lines.append("")
    verdict = {}
    for cand, drop in (("b1_uniform", 0.005), ("b1_heat", 0.005), ("b2", 0.004), ("b2_no_shift", 0.004)):
        r = nodecode.rule(rows, "base", cand, 0.005, drop)
        verdict[cand] = r["pass"]
        lines.append(f"{cand}: gain {r['gain']:+.4f} (per repeat " + ", ".join(f"{v:+.4f}" for v in r["per_repeat"].values())
                     + f"), share {r['share']:.3f}, without the best plot ({r['drop_group']}) {r['drop_gain']:+.4f}"
                     f" (bar {drop:+.3f}); {'PASS' if r['pass'] else 'fail'}")
    lines += ["", "B2 end map per fold (logistic on the scored training teeth), mean (min, max):"]
    for c in ("coef_logit_p", "coef_log_pb", "coef_log_pt", "intercept"):
        lines.append(f"  {c:14s} {info[c].mean():+.3f} ({info[c].min():+.3f}, {info[c].max():+.3f})")
    by = rows.pivot_table(index=["repeat", "TreeID"], columns="decoder", values="f1")
    lines += ["", "trees (tree x repeat) better / worse than base:"]
    for c in ("b1_uniform", "b1_heat", "b2", "b2_no_shift"):
        lines.append(f"  {c:12s} {int((by[c] > by.base + 1e-12).sum())} / {int((by[c] < by.base - 1e-12).sum())}")
    lines += ["", "Rule: gain at least +0.005, 80 percent of plot resamples, positive in each of the 3 repeats, and",
              "without the most favourable plot at least +0.005 (B1) or +0.004 (B2). B2 is decided on b2 (additions,",
              "deletions and shifts); b1_uniform, b1_heat and b2_no_shift are shown for the record.",
              (f"VERDICT B1: {'PASS' if verdict['b1_uniform'] or verdict['b1_heat'] else 'fail'} "
              f"(uniform {'PASS' if verdict['b1_uniform'] else 'fail'}, heat {'PASS' if verdict['b1_heat'] else 'fail'}); "
              f"B2: {'PASS' if verdict['b2'] else 'fail'}")]
    Path(out).write_text("\n".join(lines) + "\n")
    Path(out).chmod(0o600)
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("cache", "report"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results/audit/task42_no_decode.txt")
    a = ap.parse_args()
    if a.stage == "cache":
        stage_cache([int(s) for s in a.seeds.split(",")])
    else:
        stage_report(a.out)


if __name__ == "__main__":
    main()
