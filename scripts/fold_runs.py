"""Whorl model runs on cached nets for the SE checks (parts B, C and D of the audit).

usage: python scripts/fold_runs.py --config configs/whorl_v10c.yaml --seeds 0 --tag plain
           [--net_seeds 0,1,2,3,4] [--mirror] [--span_guard] [--dump] [--save_folds]

Fits the whorl model of the config on the training trees of every outer fold of the given repeats
(the folds, inner split and tuning of pcw.cv.collect) and predicts the held out trees, with nets
that must already be in the cache (training a net is refused). The config is read only; nothing
under results/runs or results/oof is written.
  --net_seeds  replaces the net seeds of the config (the net and prediction caches are by seed)
  --mirror     averages the azimuth mirrored views into the heat of FI and SE trees (pcw.tta)
  --span_guard (Task 32) span features clipped to the training range of the tree's source
  --dump       also saves, for every held out SE tree, the peak candidates of the final model at the
               lowest threshold with their score and the model's own threshold and gap
  --save_folds saves each fitted fold model without its detectors and nets (pcw.gates), with the
               components of its held out trees, their plain and mirror net heat per seed, and
               the inner components of its training trees, to cache/tmp/folds/<tag>_s<seed>_f<k>.pkl
Writes cache/tmp/se_runs/<tag>_s<seed>.csv: repeat, fold, TreeID, source, Z of every predicted
whorl, and with --dump <tag>_s<seed>_cand.csv: repeat, fold, TreeID, idx, Z, score, thr, gap.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

os.environ["CACHED_NETS_ONLY"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch

from pcw import cv, dataversion, gates, io, models, seqmodel, tta, whorl

OUT = Path("cache/tmp/se_runs")
PLAIN_VIEWS = seqmodel.SeqNet.cached_views  # before the mirror views are installed


def candidates(m, tid, source, height):
    """Peaks of the final model at the lowest threshold: index, position as predict_whorls puts
    it, score. Those at or above the model's threshold are its own predictions. Greedy picking
    takes higher peaks first, so the set at a higher threshold is a subset of this one. The tree
    shift (one number per tree, from the median over the peaks) is the one of the model's own
    peaks and is applied to every candidate."""
    p = m.params_by_source.get(source, m.params_by_source["all"])
    comp = m._components(m.models, tid, source)
    s = m._combine(comp, p.get("w", 0.0), p.get("a", 1.0))
    own = whorl.pick_peaks(s, p["thr"], p["gap"])
    z_own = m._positions(own, s, tid, comp)
    shift = float(np.mean(m._localise(own, s, z_own, tid, source) - z_own)) if len(own) else 0.0
    idx = whorl.pick_peaks(s, whorl.PICK_FLOOR, p["gap"])
    z = m._positions(idx, s, tid, comp) + shift
    keep = (z >= 0) & (z <= height)
    return idx[keep], z[keep], s[idx][keep], p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", required=True, help="repeats, comma separated")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--net_seeds", default="")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--span_guard", action="store_true")
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--save_folds", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.net_seeds:
        cfg["whorl"]["cnn"]["seeds"] = [int(x) for x in a.net_seeds.split(",")]
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    dataversion.use(cfg["data_root"])
    trees, stem, branch, _ = io.load_train(cfg["data_root"])
    if a.span_guard:
        cfg["whorl"]["span_guard"] = True
    if a.mirror:
        tta.install()
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    for seed in [int(s) for s in a.seeds.split(",")]:
        fold = cv.folds_for(trees, cfg, seed)
        rows, cand = [], []
        for k in sorted(set(fold) - {-1}):
            tr, te = trees[fold != k], trees[fold == k]
            m = models.get_model(cfg).fit(tr, stem[stem.TreeID.isin(tr.TreeID)],
                                          branch[branch.TreeID.isin(tr.TreeID)])
            for t, s, h in zip(te.TreeID, te.source, te.height):
                wz = m.predict_whorls(s, h, t)
                rows += [(seed, int(k), t, s, z) for z in wz]
                if a.dump and s == "SE":
                    idx, z, sc, p = candidates(m, t, s, h)
                    own = z[sc >= p["thr"]]
                    if len(own) != len(wz) or not np.allclose(np.sort(own), wz):
                        raise RuntimeError(f"candidates of {t} do not reproduce its predictions")
                    cand += [(seed, int(k), t, int(i), zz, ss, p["thr"], p["gap"])
                             for i, zz, ss in zip(idx, z, sc)]
            if a.save_folds:
                gates.save_fold(gates.FOLDS / f"{a.tag}_s{seed}_f{int(k)}.pkl", m, te, seed, int(k),
                                PLAIN_VIEWS, a.mirror)
            print(f"{a.tag} repeat {seed} fold {k} done", flush=True)
        f = OUT / f"{a.tag}_s{seed}.csv"
        pd.DataFrame(rows, columns=["repeat", "fold", "TreeID", "source", "Z"]).to_csv(
            f, index=False)
        f.chmod(0o600)
        if a.dump:
            f = OUT / f"{a.tag}_s{seed}_cand.csv"
            pd.DataFrame(cand, columns=["repeat", "fold", "TreeID", "idx", "Z", "score", "thr",
                                        "gap"]).to_csv(f, index=False)
            f.chmod(0o600)


if __name__ == "__main__":
    main()
