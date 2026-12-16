"""Score components of the final whorl model (all training trees) for the NO filter and the SE listing
(Task 29 parts A2 and B1).

usage: python scripts/final_scores.py --config configs/whorl_v10c.yaml --tag final39m --prof 1
           [--no_mirror_views]

Fits the whorl model of the config on all training trees (nets must be in the cache: training one is
refused) and saves cache/tmp/no_scores/<tag>.npz with keys tr|<tree>|<component> (the inner out of
sample components of the NO training trees: the inner nets and detector of the final model, as the
FI and SE tuning uses them) and te|<tree>|<component> (the final nets and detector on the NO and SE
test trees), and <tag>.json with the tuned settings per source. Mirror views are on for FI and SE
(as in full_v12) and for NO unless --no_mirror_views. The npz carries the pcw.scoredump meta record
(mirror: the NO flag; no folds, the model sees all training trees).
Task 39: the tag and the NO tooth profile version (--prof, the version the NO decoder reads with
this dump) are required and go into the record with the config path; the dump also holds
ti<j>|<tree>|<component>: the components of the NO test trees from the models of inner split j of
the final model (models of the inner training size, as for the training trees' tr keys).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

os.environ["CACHED_NETS_ONLY"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch

from pcw import dataversion, io, models, scoredump, tta

OUT = Path("cache/tmp/no_scores")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prof", required=True, help="NO tooth profile version the decoder reads")
    ap.add_argument("--no_mirror_views", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    root = Path(cfg["data_root"])
    dataversion.use(root)
    trees, stem, branch, _ = io.load_train(root)
    tta.install(skip_sources=("NO",) if a.no_mirror_views else ())
    m = models.get_model(cfg)
    m.keep_inner = True
    m.fit(trees, stem, branch)
    arrays = {}
    for t in trees.TreeID[trees.source == "NO"]:
        for name, v in m.inner_comps[t].items():
            arrays[f"tr|{t}|{name}"] = np.asarray(v, np.float32)
    names = sorted(p.stem for p in (root / "test" / "laz").glob("*.laz"))
    for t in names:
        s = io.source_from_name(t)
        if s in ("NO", "SE"):
            for name, v in m._components(m.models, t, s).items():
                arrays[f"te|{t}|{name}"] = np.asarray(v, np.float32)
            if s == "NO":
                for j, (_, inner) in enumerate(m.inner_models):
                    for name, v in m._components(inner, t, s).items():
                        arrays[f"ti{j}|{t}|{name}"] = np.asarray(v, np.float32)
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    scoredump.save(OUT / f"{a.tag}.npz", arrays,
                   scoredump.make_meta(cfg, {}, not a.no_mirror_views, fi_se_mirror=True,
                                       config=Path(a.config).as_posix(), prof_version=str(a.prof),
                                       inner_sets=len(m.inner_models)))
    g = OUT / f"{a.tag}.json"
    g.write_text(json.dumps(m.params_by_source, indent=1, default=float))
    g.chmod(0o600)
    print(f"{a.tag} done: {len(arrays)} arrays", flush=True)


if __name__ == "__main__":
    main()
