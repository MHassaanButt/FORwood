"""Build and validate submission zips from a model fitted on all train trees.

usage: python scripts/make_submission.py --config configs/baseline.yaml

Reads only the height of each test cloud from its file header, to place the prediction.
Writes results/submissions/<run_id>/upload.zip (the dense stem profile) and the two csv files
behind it. Nothing is written when a check fails. With --stem_from the stem file of an earlier
submission is used unchanged, so only the whorls come from the model. With --mirror the net heat
and offset of FI and SE trees average the plain and azimuth reversed views (pcw.tta), as in the CV
runs of scripts/fold_runs.py --mirror; views missing from the cache are computed (CPU).
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, io, models, submit, tta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="", help="appended to the run id, for reruns on other data")
    ap.add_argument("--stem_from", default="", help="take the stem file of this earlier "
                    "submission folder unchanged instead of the model's stem profile")
    ap.add_argument("--mirror", action="store_true", help="mirror test time views (pcw.tta)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    root = Path(cfg["data_root"])
    dataversion.use(root)
    run_id = cfg["run_id"] + (f"_{a.tag}" if a.tag else "")
    trees, stem, branch, _ = io.load_train(root)
    if a.mirror:
        tta.install()
    model = models.get_model(cfg).fit(trees, stem, branch)

    names = sorted(p.stem for p in (root / "test" / "laz").glob("*.laz"))
    heights = {n: io.tree_height(root / "test" / "laz" / f"{n}.laz") for n in names}
    whorls, dense, _ = submit.predict_trees(model, names, heights)
    print("trees that fell back to the trivial profile:", getattr(model, "fallbacks", 0))
    b = submit.format_branch(whorls, heights)
    s = submit.stem_of(a.stem_from) if a.stem_from else submit.format_stem(dense)
    out = submit.write_upload(b, s, heights, Path("results/submissions") / run_id)
    bb, ss = submit.read_zip(out)
    print(f"{out.name}: valid. trees {len(heights)}, whorl rows {len(bb)}, stem rows {len(ss)}, "
          f"stem heights per tree {len(ss) / len(heights):.1f}")


if __name__ == "__main__":
    main()
