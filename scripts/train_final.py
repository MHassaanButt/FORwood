"""The nets of the final whorl model for extra net seeds (3 and 4), so the final model can be
fitted with seeds 0 to 4 on cached nets.

usage: python scripts/train_final.py --net_seed 3 --units 0,1
       units 0, 1, 2 are the inner splits of the final fit (nets on the inner training trees, predictions
       for the inner held out trees); unit 3 is the final nets (all training trees, predictions for the
       FI and SE test trees).

The configuration is the one of the final model (configs/full_v12.yaml, whorl_v10c settings). Nets that
are already cached are loaded, not trained. Mirror views (pcw.tta) are cached next to the plain views
for FI and SE trees, as the final model reads them. Needs a GPU for speed.
"""
import argparse
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, io, models, seqmodel, tta

CONFIG = "configs/full_v12.yaml"
FINAL = 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net_seed", type=int, required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--config", default=CONFIG)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    dataversion.use(cfg["data_root"])
    root = Path(cfg["data_root"])
    trees, _, branch, _ = io.load_train(root)
    src = dict(zip(trees.TreeID, trees.source))
    m = models.get_model(cfg)
    cnn = {k: v for k, v in cfg["whorl"]["cnn"].items() if k != "sources"}
    cnn["seeds"] = [a.net_seed]
    tta.install()
    splits = m.inner_splits(trees, src)
    test = {p.stem: io.source_from_name(p.stem) for p in sorted((root / "test" / "laz").glob("*.laz"))}
    t0 = time.time()
    for u in (int(x) for x in a.units.split(",")):
        if u == FINAL:
            fit_ids, pred = list(trees.TreeID), {t: s for t, s in test.items() if s in ("FI", "SE")}
        else:
            tr, va = splits[u]
            fit_ids = list(trees.TreeID.iloc[tr])
            pred = {t: src[t] for t in trees.TreeID.iloc[va]}
        ns = seqmodel.NetSet(**cnn).fit(fit_ids, src, branch)
        for t, s in pred.items():
            ns.predict(t, s)
        print(f"net seed {a.net_seed} unit {u}: {len(fit_ids)} training trees, {len(pred)} predicted, "
              f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
