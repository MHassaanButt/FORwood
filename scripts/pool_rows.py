"""Whorl rows of the candidate pool for the leaderboard selection (FI and SE decoder settings, NO
filters).

usage: python scripts/pool_rows.py cv --split std|w          variants on the saved fold models (CPU)
       python scripts/pool_rows.py final --seeds 0,1,2       final model rows of the settings variants
       python scripts/pool_rows.py final --seeds 0,1,2,3,4   the same with five net seeds
       python scripts/pool_rows.py no                        NO rows of the heat and avg filters at
                                                             0.9, 1.0 and 1.1 times F* / 2

cv       per saved fold model of the full_v15 settings with mirror views (cache/tmp/folds/g29base_*),
         the SE threshold fixed at 0.35, 0.33, 0.31, 0.29 and the SE net weight fixed at 0.50, the FI
         threshold fixed at 0.33, 0.35, 0.37 (the other settings of the source retuned on the inner
         components, then the tree shift and localisation refitted: pcw.gates). Writes
         cache/tmp/se_runs/p34<variant>_<split>_s<r>.csv with the held out whorls of that source.
final    the final model (all training trees, mirror views, nets from the cache; training one is
         refused) with the same variants applied, and the whorl rows of the 12 SE and 45 FI test
         trees written to cache/tmp/pool34/rows_<candidate>.csv with the settings in settings.json.
         The unchanged model must reproduce the FI and SE rows of full_v15.
no       the NO filters of full_v15 (avg: mean of the calibrated heat and droop probabilities) and
         heat alone, fitted on the 33 NO training trees, the keep threshold at 0.9, 1.0 and 1.1 times
         F* / 2 (pcw.no.final_filter, scores cache/tmp/no_scores/final29m.npz); rows to
         cache/tmp/pool34/rows_no_<variant>_<percent>.csv.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

os.environ["CACHED_NETS_ONLY"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, gates, io, models, no, tta

RUNS = Path("cache/tmp/se_runs")
OUT = Path("cache/tmp/pool34")
BASE = "g29base"
COLS = ["repeat", "fold", "TreeID", "source", "Z"]
CONFIG = "configs/full_v12.yaml"
PROFILES = "1"  # NO tooth profile version of full_v15 (version 2 fixed the axis knots, Task 32: no gain)
# name: (source, kind, value)
VARIANTS = {"se_thr35": ("SE", "thr", 0.35), "se_thr33": ("SE", "thr", 0.33),
            "se_thr31": ("SE", "thr", 0.31), "se_thr29": ("SE", "thr", 0.29),
            "se_w50": ("SE", "w", 0.50),
            "fi_thr33": ("FI", "thr", 0.33), "fi_thr35": ("FI", "thr", 0.35),
            "fi_thr37": ("FI", "thr", 0.37)}


def apply(st: dict, src: dict, branch, source: str, kind: str, value: float):
    """The model of st with one setting of source fixed (the others of the source retuned)."""
    if kind == "thr":
        return gates.with_fixed_thr(st, src, branch, source, value)
    return gates.with_fixed_w(st, src, branch, source, value)


def stage_cv(split: str) -> None:
    dataversion.use("dataset")
    trees, _, branch, _ = io.load_train("dataset")
    src = dict(zip(trees.TreeID, trees.source))
    rows = {}
    for f in sorted(gates.FOLDS.glob(f"{BASE}_{split}_s[0-9]_f[0-9].pkl")):
        st = gates.load_fold(f)
        for name, (source, kind, value) in VARIANTS.items():
            v = apply(st, src, branch, source, kind, value)
            rows.setdefault((name, st["repeat"]), []).extend(
                gates.predict_rows(st, v, sources=(source,)))
        print(f"{f.name} done", flush=True)
    for (name, rep), r in rows.items():
        p = RUNS / f"p34{name}_{split}_s{rep}.csv"
        pd.DataFrame(r, columns=COLS).to_csv(p, index=False)
        p.chmod(0o600)


def final_model(seeds: list):
    cfg = yaml.safe_load(Path(CONFIG).read_text())
    cfg["whorl"]["cnn"]["seeds"] = seeds
    dataversion.use(cfg["data_root"])
    trees, stem, branch, _ = io.load_train(cfg["data_root"])
    tta.install()
    m = models.get_model(cfg).fit(trees, stem, branch)
    return m, trees, branch


def test_rows(m, names_heights: dict) -> pd.DataFrame:
    rows = []
    for t, h in names_heights.items():
        rows += [(t, round(float(z), 4)) for z in m.predict_whorls(io.source_from_name(t), h, t)]
    return pd.DataFrame(rows, columns=["TreeID", "Z"])


def stage_final(seeds: list) -> None:
    m, trees, branch = final_model(seeds)
    src = dict(zip(trees.TreeID, trees.source))
    names = sorted(p.stem for p in Path("dataset/test/laz").glob("*.laz"))
    heights = {n: io.tree_height(Path("dataset/test/laz") / f"{n}.laz") for n in names}
    by = {s: {n: h for n, h in heights.items() if io.source_from_name(n) == s} for s in ("FI", "SE")}
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    tag = f"s{len(seeds)}"
    settings = {}

    def save(name, model, source):
        d = test_rows(model, by[source])
        p = OUT / f"rows_{name}.csv"
        d.to_csv(p, index=False)
        p.chmod(0o600)
        settings[name] = {k: float(x) for k, x in model.params_by_source[source].items()}
        print(f"{name}: {len(d)} rows, {settings[name]}", flush=True)

    for source in ("FI", "SE"):
        save(f"{source.lower()}_{tag}", m, source)
    if len(seeds) == 3:
        for name, (source, kind, value) in VARIANTS.items():
            save(name, apply({"model": m}, src, branch, source, kind, value), source)
    p = OUT / f"settings_{tag}.json"
    p.write_text(json.dumps(settings, indent=1))
    p.chmod(0o600)


def stage_no() -> None:
    dataversion.use("dataset")
    d = no.Data(prof_version=PROFILES)  # the profiles full_v15 was built with
    heights = {p.stem: io.tree_height(p) for p in sorted(Path("dataset/test/laz").glob("*.laz"))
               if io.source_from_name(p.stem) == "NO"}
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    settings = {}
    for variant in ("avg", "heat"):
        res, best, _ = no.final_filter(d, heights, variant, "final29m")
        for scale in (0.9, 1.0, 1.1):
            kept = no.kept_teeth(res, scale)
            name = f"no_{variant}_{round(100 * scale)}"
            rows = [(t, round(float(z), 4)) for t, zs in kept.items() for z in zs]
            p = OUT / f"rows_{name}.csv"
            pd.DataFrame(rows, columns=["TreeID", "Z"]).to_csv(p, index=False)
            p.chmod(0o600)
            settings[name] = {"fstar": float(res["fstar"]), "thr": float(scale * res["thr"]),
                              "kept": len(rows), "of": sum(len(z) for z, _ in res["te"].values()),
                              "heat_score": best}
            print(f"{name}: {settings[name]}", flush=True)
    p = OUT / "settings_no.json"
    p.write_text(json.dumps(settings, indent=1))
    p.chmod(0o600)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("cv", "final", "no"))
    ap.add_argument("--split", default="std")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    if a.stage == "cv":
        stage_cv(a.split)
    elif a.stage == "no":
        stage_no()
    else:
        stage_final([int(s) for s in a.seeds.split(",")])


if __name__ == "__main__":
    main()
