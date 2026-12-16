"""FI joint stem fit (pcw.jointstem), Task 42 part E.

usage: python scripts/stem_joint.py cache [--workers 8]
       python scripts/stem_joint.py pilot
       python scripts/stem_joint.py cv [--repeats 0:10] [--workers 8]
       python scripts/stem_joint.py report [--out results/audit/task42_fi_stem.txt]
       python scripts/stem_joint.py build

cache   joint radii of every FI training and test cloud (label free, cached per tree)
pilot   slice radii against the label radius (v2) on the tall FI trees (27 m and more) and on all FI
        trees: tracked (stem_c4), q30 (stem_c6), joint_raw and joint (shrunk), bias and RMSE by
        relative height band on the slices where all four exist; coverage of each
cv      the stem model of stem_c6 (stemcand.STEM_KW, v1 labels) with the q30 radius (the check against
        the Task 41 c6 rows), the joint and the joint_raw radius for FI trees, standard split, repeats
        0 to 9 (FI by tree, SE by site, NO by plot), errors of the held out FI trees at the evaluation
        heights (v2 labels); rows to cache/tmp/t42/fi_joint_rows.csv
report  FI SSE (test weighted, pooled CV) of joint against c6 and against the ens FI average (Task 41
        rows), the paired rule per FI group, and the predicted official pooled RMSE of joint and of
        the ens average with joint in place of c6
build   results/uploads/ens2_fi_joint.zip = ens2 with the FI stem rows of the ens average whose c6 member
        uses the joint radius (weights kept, pcw.ensemble.stem_lines swap_radius); the same call
        reproduces the ens2 FI rows with the q30 member; whorl file and SE and NO stem rows byte
        identical to ens2; validator, sha256, README line
Rule: FI SSE at least 5 percent lower than c6 and still lower without the most favourable FI group.
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

if len(sys.argv) > 1 and sys.argv[1] in ("cache", "cv"):  # one thread per pool worker
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import cv, dataversion, ensemble, inner, io, jointstem, scoring, stemcand
from pcw import stem as stem_mod

OUT = Path("cache/tmp/t42")
CFG = {"split": "standard", "n_folds": 5, "fi_group": "tree"}
VARIANTS = ("q30", "joint", "joint_raw")
T41 = Path("cache/tmp/t41")
BASE_OFF = 0.011329260888591111  # official RMSE of stem_c6 (stem_whorl_final), as in Task 41
SSE_BAR = 0.05
ENS = "ens (ens2: FI ens, SE and NO c6)"
TALL = 27.0


def fi_clouds() -> list:
    return [(p.stem, p) for split in ("train", "test")
            for p in sorted((Path("dataset") / split / "laz").glob("*.laz"))
            if io.source_from_name(p.stem) == "FI"]


def _cache_one(item):
    dataversion.use("dataset")
    t, p = item
    td = stem_mod.tree_data(t, path=p)
    jointstem.joint_data(t, path=p, geo=td["geo"], h=td["feat"]["H"])
    return t


def stage_cache(workers: int) -> None:
    items = fi_clouds()
    with Pool(workers) as pool:
        for i, t in enumerate(pool.imap_unordered(_cache_one, items), 1):
            print(f"[{i}/{len(items)}] {t}", flush=True)


def slice_rows(trees, st2) -> pd.DataFrame:
    out = []
    for t, h in zip(trees.TreeID, trees.height):
        td = stem_mod.tree_data(t)
        g = td["geo"]
        q = inner.inner_data(t)
        j = jointstem.joint_data(t)
        y = stemcand.label_radius(g["z"], st2[st2.TreeID == t])
        ok = np.asarray(g["ok"], bool) & np.isfinite(y)
        out.append(pd.DataFrame({"TreeID": t, "H": h, "z": g["z"][ok], "u": g["z"][ok] / h, "y": y[ok],
                                 "track": g["r_raw"][ok], "q30": q["q30"][ok], "joint_raw": j["joint_raw"][ok],
                                 "joint": j["joint"][ok], "s": j["s"][ok], "clean": j["clean"][ok]}))
    return pd.concat(out, ignore_index=True)


def pilot_table(r: pd.DataFrame) -> pd.DataFrame:
    cols = ["track", "q30", "joint_raw", "joint"]
    both = r[np.isfinite(r[cols]).all(axis=1)]
    band = pd.cut(both.u, [0, 0.3, 0.6, 1.01], right=False, labels=["u < 0.3", "0.3 to 0.6", "0.6 up"])
    rows = []
    for b, g in both.groupby(band, observed=True):
        rec = {"band": b, "slices": len(g), "trees": g.TreeID.nunique()}
        for c in cols:
            e = g[c] - g.y
            rec[f"{c} bias"] = 1000 * e.mean()
            rec[f"{c} rmse"] = 1000 * np.sqrt(np.mean(e ** 2))
        rows.append(rec)
    return pd.DataFrame(rows).set_index("band")


def stage_pilot(out_rows: Path) -> list:
    trees, st2, _, _ = io.load_train("dataset")
    fi = trees[trees.source == "FI"]
    r = slice_rows(fi, st2)
    r.to_csv(out_rows, index=False)
    out_rows.chmod(0o600)
    lines = []
    for name, sel in ((f"tall FI trees ({TALL:g} m and more)", r.H >= TALL), ("all FI trees", r.H > 0)):
        g = r[sel]
        lines += [f"Pilot, {name}: {g.TreeID.nunique()} trees, {len(g)} accepted slices with a label radius",
                  "  coverage (share of those slices with a radius): " + ", ".join(
                      f"{c} {np.isfinite(g[c]).mean():.3f}" for c in ("track", "q30", "joint_raw", "joint")),
                  f"  clean lower slices per tree (median) {g.groupby('TreeID').clean.sum().median():.0f}",
                  "  radius minus label radius on the slices where all four exist (mm):",
                  pilot_table(g).round(2).to_string(), ""]
    return lines


def _cv_one(item):
    dataversion.use("dataset")
    r, k = item
    trees, st2, _, _ = io.load_train("dataset")
    _, st1, br1, _ = io.load_train("dataset_v0")
    fold = cv.folds_for(trees, CFG, r)
    tr, te = trees[fold != k], trees[fold == k]
    ids = set(tr.TreeID)
    out = []
    for v in VARIANTS:
        m = stem_mod.StemModel(**stemcand.STEM_KW, radius=v).fit(
            tr, st1[st1.TreeID.isin(ids)], br1[br1.TreeID.isin(ids)])
        for t, s, h in zip(te.TreeID, te.source, te.height):
            if s != "FI":
                continue
            _, z, d = m.predict(s, h, tree_id=t)
            e = ensemble._errors(z, d, h, st2[st2.TreeID == t])
            out.append(e.assign(variant=v, repeat=r, fold=k, TreeID=t, source=s, H=h))
    return pd.concat(out, ignore_index=True)


def stage_cv(repeats, workers: int) -> None:
    items = [(r, k) for r in repeats for k in range(5)]
    parts = []
    with Pool(workers) as pool:
        for i, p in enumerate(pool.imap_unordered(_cv_one, items), 1):
            parts.append(p)
            print(f"[{i}/{len(items)}] fold done", flush=True)
    rows = pd.concat(parts, ignore_index=True)
    rows.to_csv(OUT / "fi_joint_rows.csv", index=False)
    (OUT / "fi_joint_rows.csv").chmod(0o600)


def test_frame():
    laz = Path("dataset/test/laz")
    test = pd.DataFrame({"TreeID": [p.stem for p in sorted(laz.glob("*.laz"))]})
    test["source"] = test.TreeID.map(io.source_from_name)
    test["height"] = [io.tree_height(laz / f"{t}.laz") for t in test.TreeID]
    return test


def with_fi(base: pd.DataFrame, fi: pd.DataFrame) -> pd.DataFrame:
    """base error rows with the FI errors replaced by fi (same repeat, TreeID and z)."""
    key = ["repeat", "TreeID", "z"]
    b = base.merge(fi[key + ["e"]], on=key, how="left", suffixes=("", "_new"))
    isfi = b.source == "FI"
    if b.loc[isfi, "e_new"].isna().any():
        raise RuntimeError("FI rows without a candidate error")
    b.loc[isfi, "e"] = b.loc[isfi, "e_new"]
    return b.drop(columns="e_new")


def stage_report(out: str) -> None:
    trees, _, _, _ = io.load_train("dataset")
    w = scoring.test_weights(trees, test_frame())
    lines = ["Task 42 part E: FI joint stem fit (pcw.jointstem), centreline and radius jointly over stacks of",
             "slices, sectors weighted equally, outward clutter downweighted, leave one sector out spread",
             "shrinking toward a taper anchored in clean lower slices (settings fixed before any label check)", ""]
    lines += stage_pilot(OUT / "fi_joint_slices.csv")
    rows = pd.read_csv(OUT / "fi_joint_rows.csv", dtype={"TreeID": str})
    srows = pd.read_csv(T41 / "stem_rows.csv", dtype={"TreeID": str})
    var = ensemble.stem_variants(srows, pd.read_csv(T41 / "stem_weights.csv"))
    c6 = var["c6"]
    key = ["repeat", "TreeID", "z"]
    chk = rows[rows.variant == "q30"].merge(c6[c6.source == "FI"], on=key, suffixes=("", "_c6"))
    diff = float(np.abs(chk.e - chk.e_c6).max())
    n_fi = int((c6.source == "FI").sum())
    lines.append(f"check: q30 FI rows against the Task 41 c6 rows: {len(chk)} of {n_fi} matched, largest "
                 f"difference {diff:.2e} m")
    if len(chk) != n_fi or diff > 2e-5:
        raise RuntimeError("the q30 run does not reproduce c6")
    joint = {v: rows[rows.variant == v] for v in ("joint", "joint_raw")}
    ens = var["ens"]
    wide = ens[key + ["source", "fold"]].merge(srows.pivot_table(index=key, columns="member", values="e")
                                               .reset_index(), on=key)
    wts = pd.read_csv(T41 / "stem_weights.csv")
    wide = wide.merge(wts, on=["repeat", "fold", "source"])
    cands = {"c6": c6, "ens (ens2: FI ens, SE and NO c6)": with_fi(c6, ens[ens.source == "FI"])}
    for v, jr in joint.items():
        cands[v] = with_fi(c6, jr)
        m = wide.merge(jr[key + ["e"]].rename(columns={"e": "e_joint"}), on=key, how="left")
        e = m.w_c6 * m.e_joint.fillna(m.c6) + m.w_c4 * m.c4 + m.w_jk * m.jk
        cands[f"ens with {v} for c6"] = with_fi(c6, m[key].assign(e=e.to_numpy()))
        cands[f"mean of {v} and ens"] = with_fi(c6, m[key].assign(e=(0.5 * m.e_joint.fillna(m.c6) + 0.5 * (
            m.w_c6 * m.c6 + m.w_c4 * m.c4 + m.w_jk * m.jk)).to_numpy()))
    tabs = {n: stemcand.group_table(e, w) for n, e in cands.items()}
    fi_sse = {n: float(t.xs("FI", level="source").sse.sum()) for n, t in tabs.items()}
    cv_b = stemcand.pooled_rmse(tabs["c6"])
    lines += ["FI stem errors, standard split, repeats 0 to 9, v2 labels, official rule, test weights; FI SSE is the",
              "test weighted sum of squares (mean over repeats); predicted official = the official c6 RMSE plus the",
              "CV change in mean square error over all sources (SE and NO rows from c6)"]
    recs = []
    for n, t in tabs.items():
        fi = t.xs("FI", level="source")
        e = cands[n]
        sel = (e.source == "FI") & (e.H >= TALL) & (e.z >= 0.6 * e.H)
        ww = e.TreeID.map(w).to_numpy(float)
        recs.append({"variant": n, "FI RMSE": float(np.sqrt(fi.sse.sum() / fi.wn.sum())),
                     "FI SSE vs c6": fi_sse[n] / fi_sse["c6"] - 1,
                     "FI tall upper RMSE": float(np.sqrt(np.sum(ww[sel] * e.e.to_numpy()[sel] ** 2) / np.sum(ww[sel]))),
                     "FI bias": float(np.sum(ww[e.source == "FI"] * e.e[e.source == "FI"]) / np.sum(ww[e.source == "FI"])),
                     "pooled CV": stemcand.pooled_rmse(t),
                     "predicted official": float(np.sqrt(max(BASE_OFF**2 + stemcand.pooled_rmse(t)**2 - cv_b**2, 0)))})
    lines.append(pd.DataFrame(recs).set_index("variant").round(5).to_string())
    lines.append("")
    verdict = {}
    for n in ("joint", "joint_raw"):
        g = tabs["c6"].xs("FI", level="source")
        c = tabs[n].xs("FI", level="source")
        red = 1 - c.sse.sum() / g.sse.sum()
        drops = {p: 1 - (c.sse.sum() - c.loc[p, "sse"]) / (g.sse.sum() - g.loc[p, "sse"]) for p in g.index}
        worst = min(drops, key=drops.get)
        pt = stemcand.paired_test(tabs["c6"], tabs[n], "FI")
        verdict[n] = red >= SSE_BAR and drops[worst] > 0
        lines.append(f"{n} against c6: FI SSE reduction {red:+.1%}, without the best FI group ({worst}) "
                     f"{drops[worst]:+.1%}; pooled RMSE gain {pt['gain']:+.5f} m, share {pt['share']:.3f}; "
                     f"rule {'PASS' if verdict[n] else 'fail'}")
        e_ = tabs[ENS].xs("FI", level="source")
        lines.append(f"  against the ens FI average: FI SSE {1 - c.sse.sum() / e_.sse.sum():+.1%} (positive = joint lower)")
    lines += ["", "Combined with the ens FI average, against ens2 (FI from ens), for the record (no rule was set for these):"]
    for n in ("ens with joint for c6", "mean of joint and ens"):
        g = tabs[ENS].xs("FI", level="source")
        c = tabs[n].xs("FI", level="source")
        drops = {p: 1 - (c.sse.sum() - c.loc[p, "sse"]) / (g.sse.sum() - g.loc[p, "sse"]) for p in g.index}
        worst = min(drops, key=drops.get)
        pt = stemcand.paired_test(tabs[ENS], tabs[n], "FI")
        lines.append(f"  {n}: FI SSE reduction {1 - c.sse.sum() / g.sse.sum():+.1%}, without the best FI group ({worst}) "
                     f"{drops[worst]:+.1%}; pooled RMSE gain {pt['gain']:+.5f} m, share {pt['share']:.3f}, "
                     f"drop gain {pt['drop_gain']:+.5f}")
    lines += ["", "Rule: FI SSE (pooled CV) at least 5 percent lower than c6 and lower without the best FI group.",
              (f"VERDICT E: {'PASS' if verdict['joint'] else 'fail'} (decided on joint, the shrunk radius; joint_raw "
              f"{'PASS' if verdict['joint_raw'] else 'fail'}, for the record)")]
    Path(out).write_text("\n".join(lines) + "\n")
    Path(out).chmod(0o600)
    print("\n".join(lines))


def stage_build() -> None:
    import datetime
    import hashlib
    import io as _io
    import shutil
    import zipfile

    from pcw import stempool, submit
    sub = submit.SUBMISSIONS
    base, name = sub / "ens2", "ens2_fi_joint"
    trees, st2, br2, _ = io.load_train("dataset")
    _, st1, br1, _ = io.load_train("dataset_v0")
    laz = Path("dataset/test/laz")
    heights = {p.stem: io.tree_height(p) for p in sorted(laz.glob("*.laz"))}
    w = scoring.test_weights(trees, test_frame())
    base_text = (base / submit.STEM_NAME).read_text()
    ens_fi, wt, _, joint_fi = ensemble.stem_lines("FI", trees, {"v1": (st1, br1), "v2": (st2, br2)}, heights, w,
                                                  swap_radius="joint")
    if ens_fi != stempool.lines_of(base_text, "FI"):
        raise RuntimeError("the q30 member average does not reproduce the FI rows of ens2")
    text = stempool.replace_source(base_text, joint_fi, "FI")
    for s in ("SE", "NO"):
        if stempool.lines_of(text, s) != stempool.lines_of(base_text, s):
            raise RuntimeError(f"{s} stem rows changed")
    changed = sum(a != b for a, b in zip(stempool.lines_of(text, "FI"), stempool.lines_of(base_text, "FI")))
    branch = pd.read_csv(base / submit.BRANCH_NAME, dtype={"TreeID": str})
    stem = pd.read_csv(_io.StringIO(text), dtype={"TreeID": str})
    out = sub / name
    zp = submit.write_upload(branch, stem, heights, out)
    for f in (submit.BRANCH_NAME,):
        if (out / f).read_bytes() != (base / f).read_bytes():
            raise RuntimeError(f"{f} differs from ens2")
    if (out / submit.STEM_NAME).read_text() != text:
        raise RuntimeError("the stem file written differs from the text built")
    with zipfile.ZipFile(zp) as z:
        for f in (submit.BRANCH_NAME, submit.STEM_NAME):
            if z.read(f) != (out / f).read_bytes():
                raise RuntimeError(f"zip member {f} differs from the folder")
    b, st = submit.read_zip(zp)
    probs = submit.validate(b, st, heights)
    if probs or len(heights) != 64:
        raise RuntimeError(f"validator: {probs[:3]}")
    sha = hashlib.sha256(zp.read_bytes()).hexdigest()
    up = Path("results/uploads")
    shutil.copyfile(zp, up / f"{name}.zip")
    (up / f"{name}.zip").chmod(0o600)
    readme = up / "README.txt"
    keep = [x for x in readme.read_text().splitlines() if not x.startswith(f"{name}.zip ")]
    keep.append(f"{name}.zip {sha} {out} {datetime.date.today().isoformat()}")
    readme.write_text("\n".join(keep) + "\n")
    print(f"{name}.zip: ens2 with the FI stem rows of the ens average with the joint radius c6 member (weights "
          f"c6 {wt[0]:g}, c4 {wt[1]:g}, jk {wt[2]:g}); the q30 average reproduces the ens2 FI rows; {changed} of "
          f"{len(joint_fi)} FI rows changed; whorl file and SE and NO stem rows byte identical to ens2; validator 0 "
          f"problems on 64 trees; sha256 {sha}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("cache", "pilot", "cv", "report", "build"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--repeats", default="0:10")
    ap.add_argument("--out", default="results/audit/task42_fi_stem.txt")
    a = ap.parse_args()
    dataversion.use("dataset")
    if a.stage == "cache":
        stage_cache(a.workers)
    elif a.stage == "pilot":
        print("\n".join(stage_pilot(OUT / "fi_joint_slices.csv")))
    elif a.stage == "cv":
        lo, hi = (int(x) for x in a.repeats.split(":"))
        stage_cv(range(lo, hi), a.workers)
    elif a.stage == "build":
        stage_build()
    else:
        stage_report(a.out)


if __name__ == "__main__":
    main()
