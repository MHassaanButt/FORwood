"""Out of fold row errors of the stem candidates.

usage: python scripts/stem_cv.py --part fise --variants track q30 a1 a2 [--repeats 0:10]
       python scripts/stem_cv.py --part no [--repeats 0:10]

fise: the FI and SE stem model (stem_v4 settings, v1 labels, as in stem_c6) on the standard split (5 folds,
FI by tree, SE by site), scored per evaluation height against the v2 labels as pcw.stemscore does.
  track  tracked circle radius (stem_c4)       q30  30 percent inner quantile radius (stem_c6)
  a1     quantile that falls with height       a2   tracked and q30 blended, taper anchored to the last segment
  a5     q30 below s H, tracked above; s picked from pcw.stemcand.SWITCH_GRID on 3 inner folds of the outer
         training trees by the test weighted FI error (Task 40)
no: the NO trees with whole plots held out (the standard split). c4 (stem_c4), c6 (c4 plus the offset of 3
inner folds, as stem_c6), s2 (c4 plus the offset of 5 inner folds) and a4 (joint scale and taper term,
pcw.stemcand.NoJoint, c4 fallback kept). Every offset and fit is made inside the outer training trees.
Writes cache/tmp/<prefix, t38>_<part>_<variant>_<a>_<b>.csv (rows: repeat, TreeID, source, H, z, e) and the fitted
parameters of each fold to cache/tmp/t38_<part>_fits_<variants>_<a>_<b>.csv.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import cv, dataversion, io, nostem, scoring, stemcand
from pcw import stem as stem_mod

CFG = {"split": "standard", "n_folds": 5, "fi_group": "tree"}
STEM = stemcand.STEM_KW
VARIANTS = {"track": {}, "q30": {"radius": "q30"}, "a1": {"radius": "ramp"},
            "a2": {"radius": "blend", "anchor": 2.0}, "a5": {"radius": "switch"}}
TMP = Path("cache/tmp")


def span(text: str):
    a, b = text.split(":")
    return range(int(a), int(b))


def test_frame():
    laz = Path("dataset/test/laz")
    test = pd.DataFrame({"TreeID": [p.stem for p in sorted(laz.glob("*.laz"))]})
    test["source"] = test.TreeID.map(io.source_from_name)
    test["height"] = [io.tree_height(laz / f"{t}.laz") for t in test.TreeID]
    return test


def run_fise(variants, repeats):
    trees, st2, _, _ = io.load_train("dataset")
    _, st1, br1, _ = io.load_train("dataset_v0")
    w = scoring.test_weights(trees, test_frame()) if "a5" in variants else None
    out = {v: [] for v in variants}
    fits = []
    for seed in repeats:
        fold = cv.folds_for(trees, CFG, seed)
        for k in sorted(set(fold)):
            tr, te = trees[fold != k], trees[fold == k]
            ids = set(tr.TreeID)
            for v in variants:
                kw = dict(VARIANTS[v])
                if v == "a5":
                    sw, mse = stemcand.choose_switch(tr, st1, br1, st2, w, STEM, seed=seed)
                    kw["radius_cfg"] = {"s": sw}
                    fits.append({"variant": "a5_inner", "repeat": seed, "fold": k,
                                 **{f"mse_{x:.2f}": y for x, y in mse.items()}})
                m = stem_mod.StemModel(**STEM, **kw).fit(
                    tr, st1[st1.TreeID.isin(ids)], br1[br1.TreeID.isin(ids)])
                if m.radius_fit is not None:
                    fits.append({"variant": v, "repeat": seed, "fold": k, **m.radius_fit.params()})
                for t, s, h in zip(te.TreeID, te.source, te.height):
                    if s == "NO":
                        continue
                    _, z, d = m.predict(s, h, tree_id=t)
                    z, d = scoring.extend_above_top(z, d, h)
                    e = scoring.tree_errors(z, d, st2[st2.TreeID == t])
                    out[v].append(e.assign(repeat=seed, TreeID=t, source=s, H=h))
        print(f"fise repeat {seed} done", flush=True)
    return out, fits


def run_no(repeats):
    trees, st2, br2, _ = io.load_train("dataset")
    _, st1, br1, _ = io.load_train("dataset_v0")
    labels = {"v1": (st1, br1), "v2": (st2, br2)}
    laz = Path("dataset/test/laz")
    test = test_frame()
    for t in trees.TreeID[trees.source == "NO"]:
        stem_mod.crown_data(t, Path("dataset/train/laz") / f"{t}.laz")
    for t in test.TreeID[test.source == "NO"]:
        stem_mod.crown_data(t, laz / f"{t}.laz")
    w = scoring.test_weights(trees, test)
    out = {v: [] for v in ("c4", "c6", "s2", "a4")}
    fits = []
    for seed in repeats:
        fold = cv.folds_for(trees, CFG, seed)
        for k in sorted(set(fold)):
            tr, te = trees[fold != k], trees[fold == k]
            te = te[te.source == "NO"]
            if not len(te):
                continue
            f = nostem.c4_fit(tr, labels)
            b3 = nostem.fit_offset(tr, labels, w, 3)
            b5 = nostem.fit_offset(tr, labels, w, 5)
            joint = stemcand.fit_no_joint(f, tr, st2, w)
            fits.append({"repeat": seed, "fold": k, "offset3": b3, "offset5": b5, **joint.params()})
            for t, h in zip(te.TreeID, te.height):
                ref = st2[st2.TreeID == t]
                z, d = nostem.profile(f, "c4", t, h)
                zj, dj = stemcand.no_joint_profile(f, joint, t, h)
                for name, (zz, dd) in {
                        "c4": (z, d),
                        "c6": (z, d + b3), "s2": (z, d + b5), "a4": (zj, dj)}.items():
                    dd = dd.clip(min=stem_mod.D_FLOOR)
                    zz, dd = scoring.extend_above_top(zz, dd, h)
                    e = scoring.tree_errors(zz, dd, ref)
                    out[name].append(e.assign(repeat=seed, TreeID=t, source="NO", H=h))
        print(f"no repeat {seed} done", flush=True)
    return out, fits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["fise", "no"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--repeats", default="0:10")
    ap.add_argument("--prefix", default="t38", help="file prefix (Task 39 reruns use t39)")
    a = ap.parse_args()
    dataversion.use("dataset")
    reps = span(a.repeats)
    out, fits = run_fise(a.variants, reps) if a.part == "fise" else run_no(reps)
    tag = a.repeats.replace(":", "_")
    for v, rows in out.items():
        f = TMP / f"{a.prefix}_{a.part}_{v}_{tag}.csv"
        pd.concat(rows, ignore_index=True).to_csv(f, index=False)
        f.chmod(0o600)
    ff = TMP / f"{a.prefix}_{a.part}_fits_{'-'.join(a.variants) if a.part == 'fise' else 'no'}_{tag}.csv"
    pd.DataFrame(fits).to_csv(ff, index=False)
    ff.chmod(0o600)


if __name__ == "__main__":
    main()
