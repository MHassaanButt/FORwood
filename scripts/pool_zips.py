"""Build the pool zips results/submissions/pool_k/upload.zip and results/submissions/pool/plan.csv.

usage: python scripts/pool_zips.py [--stem stem_c6] [--out results/audit/task34_zips.txt]

Reads the candidate lists (cache/tmp/pool34/lists.json, selected in Task 34) and the whorl rows of every
candidate (scripts/pool_rows.py: rows_<candidate>.csv in cache/tmp/pool34). Zip k carries the k-th FI, SE
and NO candidate (a shorter list repeats its current setting) and the stem file of the stem folder
unchanged. Checks per zip: stem csv and zip member sha256 against the stem folder, 64 trees, row counts,
validator. Zip 1 must equal full_v15 (the current settings of all three sources): its whorl file is
compared byte for byte. The plan holds the candidates, their CV numbers and the sha256 of every zip.
Nothing is uploaded.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcw import io, pool, submit

POOL = Path("cache/tmp/pool34")
ROWS = {  # candidate: rows file of scripts/pool_rows.py
    "FI_cur": "rows_fi_s3", "FI_thr33": "rows_fi_thr33", "FI_thr37": "rows_fi_thr37", "FI_s5": "rows_fi_s5",
    "SE_cur": "rows_se_s3", "SE_thr33": "rows_se_thr33", "SE_thr31": "rows_se_thr31",
    "SE_thr29": "rows_se_thr29", "SE_w50": "rows_se_w50", "SE_s5": "rows_se_s5",
    "NO_avg": "rows_no_avg_100", "NO_avg_90": "rows_no_avg_90", "NO_avg_110": "rows_no_avg_110",
    "NO_heat_100": "rows_no_heat_100", "NO_heat_90": "rows_no_heat_90", "NO_heat_110": "rows_no_heat_110",
}


def candidate_rows(name: str) -> dict:
    d = pd.read_csv(POOL / f"{ROWS[name]}.csv", dtype={"TreeID": str})
    return {t: g.Z.to_numpy() for t, g in d.groupby("TreeID")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="stem_c6")
    ap.add_argument("--base", default="full_v15")
    ap.add_argument("--out", required=True, help="check text, results/audit/<file>.txt")
    a = ap.parse_args()
    lists = json.loads((POOL / "lists.json").read_text())
    cv = lists["cv"]
    plan = pool.plan_table(lists["lists"], cv)
    root = pool.POOL
    stem = submit.stem_of(a.stem)
    ref = (root / a.stem / submit.STEM_NAME).read_bytes()
    names = sorted(stem.TreeID.unique())
    heights = {n: io.tree_height(Path("dataset/test/laz") / f"{n}.laz") for n in names}
    lines, ok = ["pool zips (no upload)", f"stem file of {a.stem}, sha256 {pool.sha256(ref)[:16]}"], True

    def check(msg, good):
        nonlocal ok
        ok &= bool(good)
        lines.append(f"  {msg}  " + ("PASS" if good else "FAIL"))

    cache = {}
    shas = []
    for _, row in plan.iterrows():
        k = int(row.k)
        whorls = {n: [] for n in names}
        for s in pool.SOURCES:
            if row[s] not in cache:
                cache[row[s]] = candidate_rows(row[s])
            for t, z in cache[row[s]].items():
                whorls[t] = z
        lines.append(f"zip {k}: FI {row.FI}, SE {row.SE}, NO {row.NO}")
        missing = [n for n in names if len(whorls[n]) == 0]
        check(f"every tree has whorls ({len(missing)} without)", not missing)
        folder = root / f"pool_{k}"
        out = submit.write_upload(submit.format_branch(whorls), stem, heights, folder)
        b, s_new = submit.read_zip(out)
        with zipfile.ZipFile(out) as z:
            member = z.read(submit.STEM_NAME)
        check(f"stem csv and zip member sha256 equal {a.stem} ({pool.sha256(member)[:16]})",
              pool.sha256((folder / submit.STEM_NAME).read_bytes()) == pool.sha256(ref) == pool.sha256(member))
        check(f"validator: {len(submit.validate(b, s_new, heights))} problems, {len(heights)} trees",
              not submit.validate(b, s_new, heights) and len(heights) == 64)
        n = b.TreeID.map(io.source_from_name).value_counts()
        lines.append("  whorl rows FI {FI}, SE {SE}, NO {NO}".format(**{x: int(n.get(x, 0)) for x in pool.SOURCES}))
        shas.append(pool.sha256(out.read_bytes()))
    plan["zip_sha256"] = shas
    f = pool.PLAN
    f.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    plan.to_csv(f, index=False)
    f.chmod(0o600)
    base = (root / a.base / submit.BRANCH_NAME).read_text()
    first = (root / "pool_1" / submit.BRANCH_NAME).read_text()
    lines.append(f"zip 1 against {a.base} (the current setting of every source):")
    check("whorl file byte identical", first == base)
    for s in pool.SOURCES:
        check(f"{s} rows identical", pool.source_lines(first, (s,)) == pool.source_lines(base, (s,)))
    lines.append("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    lines.append("")
    lines.append(plan.to_string(index=False))
    text = "\n".join(lines)
    print(text)
    Path(a.out).write_text(text + "\n")
    Path(a.out).chmod(0o600)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
