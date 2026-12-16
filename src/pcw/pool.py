"""The pre-registered candidate pool of Task 34: which settings enter it, how the upload zips carry them,
and how one candidate per source is combined back into one upload.

Sources are scored independently, so zip k carries one candidate of each source. A candidate enters
the pool only if its cross validation mean tree F1 is within a margin of the best setting of its
source; the current setting is always the first entry. The lists are padded to the longest one by
repeating the current setting.
"""
from __future__ import annotations

import hashlib
import io as _io
import zipfile
from pathlib import Path

import pandas as pd

MARGIN = {"FI": 0.005, "SE": 0.005, "NO": 0.008}
MAX_PER_SOURCE = 8
SOURCES = ("FI", "SE", "NO")
POOL = Path("results/submissions")
PLAN = POOL / "pool" / "plan.csv"


def in_pool(cv: dict, current: str, margin: float, best: float | None = None,
            cap: int = MAX_PER_SOURCE) -> list:
    """Candidate names in pool order. cv maps a candidate to its mean tree F1; best is the best F1
    of the source (the best of cv by default; give it when settings outside the candidates, such as
    earlier runs, count). The current setting comes first whatever its score; the others follow in
    descending F1 (ties by name) when they lose at most margin to best. At most cap names are kept,
    the lowest dropped."""
    if current not in cv:
        raise ValueError(f"the current setting {current} has no CV number")
    top = max(cv.values()) if best is None else max(best, max(cv.values()))
    rest = [k for k in cv if k != current and cv[k] >= top - margin - 1e-12]
    rest.sort(key=lambda k: (-cv[k], k))
    return [current] + rest[: cap - 1]


def pad(names: list, length: int) -> list:
    """names repeated at its first entry (the current setting) up to length."""
    if length < len(names):
        raise ValueError("the list is longer than the target length")
    return list(names) + [names[0]] * (length - len(names))


def plan_table(lists: dict, cv: dict) -> pd.DataFrame:
    """One row per zip k = 1..K, K the longest list: the candidate of each source and its CV F1."""
    k = max(len(v) for v in lists.values())
    rows = []
    for i in range(k):
        row = {"k": i + 1}
        for s in SOURCES:
            name = pad(lists[s], k)[i]
            row[s] = name
            row[f"{s}_cv_f1"] = round(float(cv[s][name]), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def zip_of(k: int, root: Path = POOL) -> Path:
    return root / f"pool_{k}" / "upload.zip"


def zip_for(plan: pd.DataFrame, source: str, name: str) -> int:
    """The first zip of the plan that carries candidate name of source."""
    hit = plan.index[plan[source] == name]
    if len(hit) == 0:
        raise ValueError(f"{name} is not a {source} candidate of the pool")
    return int(plan.loc[hit[0], "k"])


def source_lines(text: str, sources) -> list:
    """The data lines of a branch file whose tree is of one of the sources (header dropped)."""
    from pcw import io

    return [x for x in text.splitlines()[1:] if io.source_from_name(x.split(",")[0]) in sources]



EXPECT_STEM_ROWS = {"FI": 11455, "SE": 1843, "NO": 1881}


def combine(plan: pd.DataFrame, chosen: dict, heights: dict, root: Path = POOL, out: str = "final",
            stem: str = "stem_c6", expect_stem: dict | None = None) -> tuple:
    """Build root/out/upload.zip from the pool: the whorl rows of each source unchanged from the first
    pool zip that carries its chosen candidate, the stem file of root/stem unchanged. Returns
    (report lines, all checks passed). heights: the tree tops of the 64 test trees (the validator)."""
    from pcw import io, submit

    root = Path(root)
    lines, ok = ["final = " + ", ".join(f"{s} {chosen[s]}" for s in SOURCES) + f"; stem of {stem}"], True

    def check(msg: str, good: bool) -> None:
        nonlocal ok
        ok &= bool(good)
        lines.append(msg + ("  PASS" if good else "  FAIL"))

    picks = {}
    for s in SOURCES:
        k = zip_for(plan, s, chosen[s])
        with zipfile.ZipFile(zip_of(k, root)) as z:
            picks[s] = (k, z.read(submit.BRANCH_NAME).decode())
        want = plan.loc[plan.k == k, "zip_sha256"].iloc[0]
        check(f"{s}: candidate {chosen[s]} from pool_{k}, zip sha256 {want[:16]} as planned",
              sha256(zip_of(k, root).read_bytes()) == want)
    stem_df = submit.stem_of(stem, root)
    names = sorted(stem_df.TreeID.unique())
    rows = []
    for s, (_, text) in picks.items():
        rows += source_lines(text, (s,))
    branch = pd.read_csv(_io.StringIO("TreeID,Z,whorl_number\n" + "\n".join(rows)), dtype={"TreeID": str})
    branch = branch.sort_values(["TreeID", "Z"], kind="stable").set_index("TreeID").loc[names].reset_index()
    folder = root / out
    path = submit.write_upload(branch, stem_df, heights, folder)
    b_new, s_new = submit.read_zip(path)
    new_text = (folder / submit.BRANCH_NAME).read_text()
    for s, (k, text) in picks.items():
        check(f"{s} whorl rows byte identical to pool_{k}",
              source_lines(new_text, (s,)) == source_lines(text, (s,)))
    ref = sha256((root / stem / submit.STEM_NAME).read_bytes())
    with zipfile.ZipFile(path) as z:
        member = sha256(z.read(submit.STEM_NAME))
    mine = sha256((folder / submit.STEM_NAME).read_bytes())
    check(f"stem csv sha256 {mine[:16]} against {stem} {ref[:16]}", mine == ref)
    check(f"stem zip member sha256 {member[:16]}", member == ref)
    n = s_new.TreeID.map(io.source_from_name).value_counts().to_dict()
    want = EXPECT_STEM_ROWS if expect_stem is None else expect_stem
    check(f"stem rows {len(s_new)} (FI {n.get('FI')}, SE {n.get('SE')}, NO {n.get('NO')})",
          len(s_new) == sum(want.values()) and all(n.get(x) == v for x, v in want.items()))
    problems = submit.validate(b_new, s_new, heights)
    check(f"validator: {len(problems)} problems, {len(heights)} trees", not problems)
    w = b_new.TreeID.map(io.source_from_name).value_counts().to_dict()
    lines.append(f"whorl rows FI {w.get('FI')}, SE {w.get('SE')}, NO {w.get('NO')}")
    lines.append("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    return lines, ok
