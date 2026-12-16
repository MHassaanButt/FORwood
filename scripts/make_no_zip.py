"""A submission that differs from an earlier one in its NO whorls only (pcw.no).

usage: python scripts/make_no_zip.py --base final --out no_cal --decoder context_matched
           [--scores final39m] [--prof 1] [--check-out results/audit/<file>.txt]

The FI and SE whorl rows and the stem file come unchanged from the base submission folder; the NO
rows are made by the decoder, fitted on all NO training trees and applied to the NO test trees
(their heights from the cloud headers, their points read only for the droop profile):
  heat    comb_cm teeth kept by the calibrated net heat (largest within 5.5 cm) of the final model,
          scores from cache/tmp/no_scores/<--scores>.npz (scripts/final_scores.py), above F* / 2
  avg     the mean of the calibrated heat and droop probabilities, above F* / 2
  context_matched  the avg first stage with the heat of the test trees from the three inner models
          of the final model (the dump needs the ti keys), then the neighbour context second stage,
          kept above F* / 2 (no_cal)
Checks written to the text file: stem file sha256 against the base (csv and zip member), FI and SE
rows byte identical to the base, validator, 64 trees, rows per source against the base.
"""
import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import dataversion, io, no, notooth, submit

ROOT = Path("results/submissions")


def no_rows(d: no.Data, heights: dict, decoder: str, tag: str) -> tuple:
    if decoder == "context_matched":
        return no.final_context(d, heights, tag)
    res, best, dec = no.final_filter(d, heights, decoder, tag)
    kept = no.kept_teeth(res)
    info = (f"{decoder} filter ({tag}, heat score {best}) on all {len(d.ids)} NO training trees: "
            f"comb_cm offset {dec['cm']['offset']:+.2f} m, spacing {dec['cm']['spacing']:.2f} m; F* "
            f"{res['fstar']:.4f}, threshold {res['thr']:.4f}; teeth kept "
            f"{sum(len(v) for v in kept.values())} of {sum(len(z) for z, _ in res['te'].values())}")
    return kept, info


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--decoder", required=True, choices=("heat", "avg", "context_matched"))
    ap.add_argument("--scores", default="final39m")
    ap.add_argument("--prof", default=notooth.VERSION, help="NO tooth profile version (no_cal: 1)")
    ap.add_argument("--check-out", default="")
    a = ap.parse_args()
    dataversion.use("dataset")
    d = no.Data(prof_version=a.prof)
    base = ROOT / a.base
    b_old, s_old = submit.read_zip(base / "upload.zip")
    names = sorted(s_old.TreeID.unique())
    heights = {n: io.tree_height(Path("dataset/test/laz") / f"{n}.laz") for n in names}
    no_h = {n: h for n, h in heights.items() if io.source_from_name(n) == "NO"}
    new_no, info = no_rows(d, no_h, a.decoder, a.scores)
    whorls = {n: b_old[b_old.TreeID == n].Z.to_numpy() for n in names}
    whorls.update({n: np.asarray(z, float) for n, z in new_no.items()})
    branch = submit.format_branch(whorls, heights)
    out = submit.write_upload(branch, submit.stem_of(a.base), heights, ROOT / a.out)
    lines = [f"{a.out} = {a.base} with the NO whorls of the {a.decoder} decoder", info]
    ok = True

    def check(msg, good):
        nonlocal ok
        ok &= bool(good)
        lines.append(msg + ("  PASS" if good else "  FAIL"))

    b_new, s_new = submit.read_zip(out)
    ref = (base / submit.STEM_NAME).read_bytes()
    with zipfile.ZipFile(out) as z:
        member = z.read(submit.STEM_NAME)
    check(f"stem csv sha256 {sha((ROOT / a.out / submit.STEM_NAME).read_bytes())[:16]} against "
          f"{a.base} {sha(ref)[:16]}", sha((ROOT / a.out / submit.STEM_NAME).read_bytes()) == sha(ref))
    check(f"stem zip member sha256 {sha(member)[:16]}", sha(member) == sha(ref))
    src = s_new.TreeID.map(io.source_from_name).value_counts().to_dict()
    check(f"stem rows {len(s_new)} (FI {src.get('FI')}, SE {src.get('SE')}, NO {src.get('NO')})",
          len(s_new) == 15179 and (src.get("FI"), src.get("SE"), src.get("NO")) == (11455, 1843, 1881))

    def lines_of(folder, srcs):
        txt = (folder / submit.BRANCH_NAME).read_text().splitlines()[1:]
        return [x for x in txt if io.source_from_name(x.split(",")[0]) in srcs]

    same = lines_of(ROOT / a.out, ("FI", "SE")) == lines_of(base, ("FI", "SE"))
    check(f"FI and SE whorl rows byte identical to {a.base} "
          f"({len(lines_of(base, ('FI', 'SE')))} rows, sha256 "
          f"{sha(chr(10).join(lines_of(ROOT / a.out, ('FI', 'SE'))).encode())[:16]})", same)
    problems = submit.validate(b_new, s_new, heights)
    check(f"validator: {len(problems)} problems, {len(heights)} trees", not problems and len(heights) == 64)
    n_old = b_old.TreeID.map(io.source_from_name).value_counts()
    n_new = b_new.TreeID.map(io.source_from_name).value_counts()
    lines.append("whorl rows per source (base to new): " + ", ".join(
        f"{s} {n_old[s]} to {n_new[s]}" for s in ("FI", "SE", "NO")))
    lines.append(f"zip sha256 {sha(out.read_bytes())}")
    lines.append("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    print("\n".join(lines))
    if a.check_out:
        Path(a.check_out).write_text("\n".join(lines) + "\n")
        Path(a.check_out).chmod(0o600)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
