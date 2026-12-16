"""Stem probe zips: the final whorl file with stem_c6 changed in the rows of one source.

usage: python scripts/stem_probes.py --ids S1 S2 [A1_SE ...] | --promoted
           [--base stem_c6] [--whorls final] [--decisions results/audit/task38_decisions.csv ...]
       python scripts/stem_probes.py --whorls no_cal --ids P1=A3_FI P2=A1_FI P3=A5_FI P4=A2_SE P5=S2
           --decisions results/audit/task38_decisions.csv results/audit/task40_decisions.csv   (Task 40)

S1   SE rows from the tracked radius model (stem_c4)
S2   NO rows with the offset of 5 inner folds instead of 3
A1_*, A2_*, A3_*, A5_* (FI or SE rows) and A4_NO: the candidates of scripts/stem_cv.py, fitted on all
training trees (A5: the switch height picked on 3 inner folds of all training trees, seed 0). NAME=KIND
gives a probe its own name (Task 40: P1 to P5, copied as results/uploads/stem_p1.zip and so on). --promoted builds the candidates that passed the rule in the decisions file (at most 4, the largest
gains first). Reproduction checks before anything is written: the pipeline refits the FI, SE and NO lines
of the base byte for byte (q30 model; the c4 offset of 3 folds up to rounding flips of the last D digit,
which are printed: the NO rows of a probe for another source are copied from the base file). Each probe is checked to differ from
the base in the rows of its source only, validated, written to results/submissions/stem_pool/<id>/ and
listed in plan.csv with its sha256 hashes and the CV numbers. The base row of plan.csv (the scored base
zip, with its official score) is kept as it is once it exists. Zips are copied to results/uploads with a line in
README.txt. Nothing is uploaded.
"""
import argparse
import datetime
import io as _io
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import make_stem_radius as msr
from pcw import dataversion, io, nostem, scoring, stemcand, stempool, submit
from pcw import stem as stem_mod

MAX_PROBES = 6
VARIANT = {"A1": {"radius": "ramp"}, "A2": {"radius": "blend", "anchor": 2.0}}
DESC = {"S1": "SE rows from the tracked radius model (stem_c4)",
        "S2": "NO offset from 5 inner folds instead of 3",
        "A1": "radius quantile falling with height", "A2": "tracked and q30 radius blend, anchored taper",
        "A3": "mean of the c4 and c6 profiles", "A4": "NO joint fit of scale and taper term",
        "A5": "q30 radius below the switch height, tracked radius above (switch fitted in folds)"}


def only(lines, source):
    return [x for x in lines if io.source_from_name(x.split(",")[0]) == source]


def last_digit_flips(got, want, unit=1e-5):
    """Lines of got that differ from want only by one unit of the last D decimal (a value at a
    rounding edge, Task 40: one NO line of 1881 between machines). Raises on any other difference."""
    if len(got) != len(want):
        raise ValueError(f"{len(got)} lines against {len(want)}")
    out = []
    for g, w in zip(got, want):
        if g == w:
            continue
        tg, zg, dg = g.split(",")
        tw, zw, dw = w.split(",")
        if tg != tw or zg != zw or abs(float(dg) - float(dw)) > unit * 1.0001:
            raise ValueError(f"line differs beyond a rounding flip: {g} against {w}")
        out.append(g)
    return out


def dec_row(dec, kind, source):
    """The decision row of a candidate kind (S1, S2, A1 to A4) for a source, None without one."""
    if not len(dec):
        return None
    hit = dec[(dec.candidate.str.split().str[0] == kind) & (dec.source == source)]
    return hit.iloc[0] if len(hit) else None


def avg_lines(models, heights):
    names = [t for t in heights if io.source_from_name(t) != "NO"]
    dense = [submit.predict_trees(m, names, heights)[1] for m in models]
    prof = {}
    for t in names:
        if not all(np.allclose(d[t][0], dense[0][t][0]) for d in dense):
            raise ValueError("profiles on different grids")
        prof[t] = (dense[0][t][0], np.mean([d[t][1] for d in dense], axis=0))
    return msr.lines_of(submit.format_stem(prof).to_csv(index=False), False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=[])
    ap.add_argument("--promoted", action="store_true")
    ap.add_argument("--base", default="stem_c6")
    ap.add_argument("--whorls", default="final")
    ap.add_argument("--decisions", nargs="+", default=["results/audit/task38_decisions.csv"])
    a = ap.parse_args()
    dataversion.use("dataset")
    sub = submit.SUBMISSIONS
    decs = [pd.read_csv(f, float_precision="round_trip") for f in a.decisions if Path(f).exists()]
    dec = pd.concat(decs, ignore_index=True) if decs else pd.DataFrame()
    if len(dec) and dec.base_rmse.nunique() > 1:
        raise ValueError("decision files with different base RMSE")
    ids = list(a.ids)
    if a.promoted:
        p = dec[dec["pass"] & dec.candidate.str.startswith("A")].sort_values("gain", ascending=False)
        ids += [f"{c.split()[0]}_{s}" for c, s in zip(p.candidate, p.source)][:MAX_PROBES - len(ids)]
    ids = list(dict.fromkeys(ids))
    if not ids or len(ids) > MAX_PROBES:
        raise ValueError(f"1 to {MAX_PROBES} probes, got {ids}")
    names = {}
    for x in ids:
        name, _, kind = x.partition("=")
        names[name] = kind or name
    trees, _, _, _ = io.load_train("dataset")
    _, st1, br1, _ = io.load_train("dataset_v0")
    _, st2, br2, _ = io.load_train("dataset")
    labels = {"v1": (st1, br1), "v2": (st2, br2)}
    laz = Path("dataset/test/laz")
    heights = {p.stem: io.tree_height(p) for p in sorted(laz.glob("*.laz"))}
    base_text = (sub / a.base / submit.STEM_NAME).read_text()
    base_sha = stempool.sha256((sub / a.base / submit.STEM_NAME).read_bytes())
    w_bytes = (sub / a.whorls / submit.BRANCH_NAME).read_bytes()
    branch = pd.read_csv(sub / a.whorls / submit.BRANCH_NAME, dtype={"TreeID": str})
    for t in trees.TreeID[trees.source == "NO"]:
        stem_mod.crown_data(t, Path("dataset/train/laz") / f"{t}.laz")
    for t in heights:
        if io.source_from_name(t) == "NO":
            stem_mod.crown_data(t, laz / f"{t}.laz")
    test = pd.DataFrame({"TreeID": list(heights)})
    test["source"] = test.TreeID.map(io.source_from_name)
    test["height"] = list(heights.values())
    weights = scoring.test_weights(trees, test)

    # reproduction of the base rows by this pipeline
    q30 = stem_mod.StemModel(**msr.STEM, radius="q30").fit(trees, st1, br1)
    q30_lines = msr.fise_lines(q30, heights)
    if q30_lines != msr.lines_of(base_text, False):
        raise ValueError("the q30 model does not reproduce the FI and SE lines of the base")
    no3, _ = msr.no_lines("c4_offset", heights, trees, labels, weights, 3)
    flips = last_digit_flips(no3, msr.lines_of(base_text, True))
    print(f"pipeline reproduces the {len(q30_lines)} FI and SE lines of {a.base} byte for byte and its "
          f"{len(no3)} NO lines up to {len(flips)} rounding flips of the last D digit (1e-5 m): {flips}")

    out, rows = {}, []
    for pid, spec in names.items():
        kind, _, s = spec.partition("_")
        if spec == "S1":
            new = only(msr.lines_of((sub / "stem_c4" / submit.STEM_NAME).read_text(), False), "SE")
            s = "SE"
        elif spec == "S2":
            new, fitted = msr.no_lines("c4_offset", heights, trees, labels, weights, 5)
            s = "NO"
            print(f"S2 offset {fitted['c4_offset_b']:+.5f} m (3 folds: see base)")
            s2_old = stempool.POOL / "S2" / submit.STEM_NAME
            if pid != "S2" and s2_old.exists():
                f2 = last_digit_flips(new, msr.lines_of(s2_old.read_text(), True))
                print(f"{pid}: NO lines against the Task 38 S2 file: {len(f2)} rounding flips {f2}")
        elif kind in VARIANT and s in ("FI", "SE"):
            m = stem_mod.StemModel(**msr.STEM, **VARIANT[kind]).fit(trees, st1, br1)
            new = only(msr.fise_lines(m, heights), s)
        elif kind == "A5" and s in ("FI", "SE"):
            sw, mse = stemcand.choose_switch(trees, st1, br1, st2, weights, msr.STEM, seed=0, source=s)
            print(f"A5 switch {sw:.2f} H; inner mse " + ", ".join(f"{k:.2f} {v:.3e}" for k, v in mse.items()))
            m = stem_mod.StemModel(**msr.STEM, radius="switch", radius_cfg={"s": sw}).fit(trees, st1, br1)
            new = only(msr.fise_lines(m, heights), s)
        elif kind == "A3" and s in ("FI", "SE"):
            track = stem_mod.StemModel(**msr.STEM).fit(trees, st1, br1)
            new = only(avg_lines([track, q30], heights), s)
        elif spec == "A4_NO":
            f = nostem.c4_fit(trees, labels)
            joint = stemcand.fit_no_joint(f, trees, st2, weights)
            print("A4 fit", joint.params())
            prof = {}
            for t, h in heights.items():
                if io.source_from_name(t) == "NO":
                    z, d = stemcand.no_joint_profile(f, joint, t, h)
                    prof[t] = scoring.extend_above_top(z, np.maximum(d, stem_mod.D_FLOOR), h)
            new = msr.lines_of(submit.format_stem(prof).to_csv(index=False), True)
            s = "NO"
        else:
            raise ValueError(f"unknown probe {spec}")
        text = stempool.replace_source(base_text, new, s)
        if not stempool.changes_only(base_text, text, s):
            raise ValueError(f"{pid} changes more than the {s} rows")
        stem = pd.read_csv(_io.StringIO(text), dtype={"TreeID": str})
        folder = stempool.POOL / pid
        zp = submit.write_upload(branch, stem, heights, folder)
        if (folder / submit.BRANCH_NAME).read_bytes() != w_bytes:
            raise ValueError(f"{pid}: whorl file differs from {a.whorls}")
        n_changed = sum(x != y for x, y in zip(stempool.lines_of(text, s), stempool.lines_of(base_text, s)))
        b, st = submit.read_zip(zp)
        probs = submit.validate(b, st, heights)
        if probs:
            raise ValueError(f"{pid}: {probs[:3]}")
        print(f"{pid}: {s} rows changed {n_changed} of {len(new)}, valid, {zp}")
        out[pid] = (s, zp, folder)
        d = dec_row(dec, kind, s)
        rows.append({"id": pid, "source": s, "description": DESC[kind if kind in DESC else spec],
                     "folder": str(folder), "cv_rmse": float(d.base_rmse - d.gain) if d is not None else np.nan,
                     "cv_gain": float(d.gain) if d is not None else np.nan,
                     "cv_rule": ("PROMOTE" if d["pass"] else "no") if d is not None else "",
                     "stem_sha256": stempool.sha256((folder / submit.STEM_NAME).read_bytes()),
                     "zip_sha256": stempool.sha256(zp.read_bytes()), "official_rmse": np.nan})
    plan_f = stempool.PLAN
    old = pd.read_csv(plan_f, dtype={"id": str}, float_precision="round_trip") if plan_f.exists() else pd.DataFrame(columns=stempool.COLUMNS)
    base_row = {"id": stempool.BASE, "source": "", "description": f"{a.base} with the {a.whorls} whorl file (the base zip)",
                "folder": str(sub / a.base), "cv_rmse": float(dec.base_rmse.iloc[0]) if len(dec) else np.nan,
                "cv_gain": 0.0, "cv_rule": "", "stem_sha256": base_sha,
                "zip_sha256": stempool.sha256((sub / a.whorls / submit.UPLOAD_NAME).read_bytes()),
                "official_rmse": np.nan}
    keep = old[~old.id.isin([stempool.BASE, *out])]
    old_base = old[old.id == stempool.BASE]
    if len(old_base):  # the scored base zip stays the base
        if old_base.stem_sha256.iloc[0] != base_sha:
            raise ValueError("the stem file of the base row is not the stem file of --base")
        base_df = old_base
    else:
        base_df = pd.DataFrame([base_row])
    plan = pd.concat([base_df, keep, pd.DataFrame(rows)], ignore_index=True)[stempool.COLUMNS]
    plan_f.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    plan.to_csv(plan_f, index=False)
    plan_f.chmod(0o600)
    up = Path("results/uploads")
    today = datetime.date.today().isoformat()
    readme = up / "README.txt"
    lines = readme.read_text().splitlines() if readme.exists() else []
    for pid, (s, zp, folder) in out.items():
        name = f"stem_{pid.lower()}.zip" if pid.startswith("P") else f"stem_probe_{pid}.zip"
        shutil.copyfile(zp, up / name)
        (up / name).chmod(0o600)
        lines = [x for x in lines if not x.startswith(name + " ")]
        lines.append(f"{name} {stempool.sha256(zp.read_bytes())} {folder} {today}")
    readme.write_text("\n".join(lines) + "\n")
    print(f"plan.csv: {len(plan)} rows; zips copied to {up}")


if __name__ == "__main__":
    main()
