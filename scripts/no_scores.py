"""Out of fold scores of the NO trees from the full_v12 settings (Task 28 part C).

usage: python scripts/no_scores.py --config configs/whorl_v10c.yaml --seeds 0 [--tag no28] [--mirror]

Per outer fold of the repeat: the whorl model of the config is fitted on the training trees (nets
must be in the cache: training one is refused) and the score components of the NO trees are saved:
the inner out of sample components of the NO training trees (nets and detector of the inner split)
and the components of the held out NO trees (the fold's own nets and detector). Plain heat unless --mirror. Components: lgb (detector), span (span
probability), cnn (net heat), off (net offset). With --mirror the net heat and offset of the NO trees
average the plain and the azimuth reversed views (pcw.tta, as for FI and SE); computed on CPU when
not cached.
Writes cache/tmp/no_scores/<tag>_s<seed>.npz with keys <fold>|tr or te|<tree>|<component> and the
meta record of pcw.scoredump (data version, fold of every tree, config hash, mirror flag).
--inner_heldout (Task 39): also <fold>|ti<j>|<tree>|<component>, the components of the held out NO
trees from the models of inner split j of the fold's model (trained on about two thirds of the
fold's training trees, like the models behind the tr keys); the record gets inner_sets and config.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import yaml

os.environ["CACHED_NETS_ONLY"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch

from pcw import cv, dataversion, io, models, scoredump, tta

OUT = Path("cache/tmp/no_scores")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--tag", default="no28")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--inner_heldout", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    dataversion.use(cfg["data_root"])
    trees, stem, branch, _ = io.load_train(cfg["data_root"])
    if a.mirror:
        tta.install(skip_sources=())
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    for seed in [int(s) for s in a.seeds.split(",")]:
        fold = cv.folds_for(trees, cfg, seed)
        arrays = {}
        for k in sorted(set(fold) - {-1}):
            tr, te = trees[fold != k], trees[fold == k]
            m = models.get_model(cfg)
            m.keep_inner = a.inner_heldout
            m.fit(tr, stem[stem.TreeID.isin(tr.TreeID)], branch[branch.TreeID.isin(tr.TreeID)])
            if a.inner_heldout:
                for t in te.TreeID[te.source == "NO"]:
                    for j, (_, inner) in enumerate(m.inner_models):
                        for name, v in m._components(inner, t, "NO").items():
                            arrays[f"{k}|ti{j}|{t}|{name}"] = np.asarray(v, np.float32)
            for part, df in (("tr", tr), ("te", te)):
                for t in df.TreeID[df.source == "NO"]:
                    comp = m.inner_comps[t] if part == "tr" else m._components(m.models, t, "NO")
                    for name, v in comp.items():
                        arrays[f"{k}|{part}|{t}|{name}"] = np.asarray(v, np.float32)
            print(f"{a.tag} repeat {seed} fold {k} done", flush=True)
        extra = {"inner_sets": len(m.inner_models), "config": Path(a.config).as_posix()} if a.inner_heldout else {}
        meta = scoredump.make_meta(cfg, dict(zip(trees.TreeID, fold)), a.mirror, repeat=seed, **extra)
        scoredump.save(OUT / f"{a.tag}_s{seed}.npz", arrays, meta)


if __name__ == "__main__":
    main()
