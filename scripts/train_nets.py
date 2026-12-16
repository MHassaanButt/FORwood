"""Fit every net a CV run of a config needs and fill the prediction cache, without the rest of
the model, so the CV run itself can read cached predictions.

usage: python scripts/train_nets.py --config configs/x.yaml [--seeds 0,1,2] [--net_seeds 3]
                                    [--units 0:1:4,2:0:3]

For every repeat (seeds, default those of the config) and fold: the net groups of the config are
fitted on the training trees of each inner split and predict that split's held out trees, then on
all training trees of the fold and predict the held out trees of the fold. Only net groups with
pred_cache: true are cached; the config must use them all. --net_seeds replaces the net seeds of
every group, so the seeds of one config can be split over several jobs. --units lists
repeat:net_seed:fold triples done one after the other instead (finer pieces for packing jobs).
"""
import argparse
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import cv, dataversion, io, models


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", default="")
    ap.add_argument("--net_seeds", default="")
    ap.add_argument("--units", default="")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    groups = cfg["whorl"].get("cnn") or []
    groups = [groups] if isinstance(groups, dict) else groups
    if not groups or not all(g.get("pred_cache") for g in groups):
        raise ValueError("every net group of the config needs pred_cache: true")
    if a.net_seeds:
        for g in groups:
            g["seeds"] = [int(s) for s in a.net_seeds.split(",")]
    dataversion.use(cfg["data_root"])
    trees, _, branch, _ = io.load_train(cfg["data_root"])
    src = dict(zip(trees.TreeID, trees.source))
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else cfg["seeds"]
    units = [tuple(int(x) for x in u.split(":")) for u in a.units.split(",")] if a.units else \
        [(seed, None, None) for seed in seeds]
    t0 = time.time()
    for seed, net_seed, only in units:
        if net_seed is not None:
            for g in groups:
                g["seeds"] = [net_seed]
        fold = cv.folds_for(trees, cfg, seed)
        for k in sorted(set(fold) - {-1}):
            if only is not None and k != only:
                continue
            m = models.get_model(cfg)
            tr, te = trees[fold != k].reset_index(drop=True), trees[fold == k]
            br = branch[branch.TreeID.isin(tr.TreeID)]
            jobs = [(tr.TreeID.iloc[i], tr.TreeID.iloc[v]) for i, v in m.inner_splits(tr, src)]
            jobs.append((tr.TreeID, te.TreeID))
            for fit_ids, pred_ids in jobs:
                nets = m.fit_nets(fit_ids, src, br)
                for t in pred_ids:
                    for ns in nets.values():
                        ns.predict(t, src[t])
            tag = "" if net_seed is None else f" net seed {net_seed}"
            print(f"repeat {seed}{tag} fold {k} done, {time.time() - t0:.0f} s", flush=True)

if __name__ == "__main__":
    main()
