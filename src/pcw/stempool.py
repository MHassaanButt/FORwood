"""Stem probe zips of Task 38 and how their scores combine.

A probe is the final whorl file with the stem file of the base (stem_c6) in which the rows of exactly one
source are replaced by a variant. The pooled stem RMSE is a square root of a sum of squared errors over
the evaluation rows of all trees, so the mean square error of a stem file is the base mean square error
plus, source by source, the change that source's rows make. A probe's official RMSE therefore gives the
change of its source exactly:  MSE(source change) = RMSE(probe)^2 - RMSE(base)^2, and a stem file that takes
one variant per source has the predicted MSE  RMSE(base)^2 + the sum of the changes of the chosen variants.
plan.csv lists the base and the probes (source changed, CV numbers, zip hashes and the official RMSE, which
the user fills in after an upload).
"""
from __future__ import annotations

import hashlib
import io as _io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from pcw import io, submit

SOURCES = ("FI", "SE", "NO")
POOL = Path("results/submissions/stem_pool")
PLAN = POOL / "plan.csv"
BASE = "base"
COLUMNS = ["id", "source", "description", "folder", "cv_rmse", "cv_gain", "cv_rule", "stem_sha256",
           "zip_sha256", "official_rmse"]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def lines_of(text: str, source: str) -> list:
    """The data lines of a stem file whose tree is of the given source (header dropped)."""
    return [x for x in text.splitlines()[1:] if io.source_from_name(x.split(",")[0]) == source]


def tree_order(text: str) -> list:
    return list(dict.fromkeys(x.split(",")[0] for x in text.splitlines()[1:]))


def replace_source(base_text: str, new_lines: list, source: str) -> str:
    """The stem file with the rows of one source replaced by new_lines, trees in the order of the base.
    The new lines must cover exactly the trees of that source."""
    by_tree = {}
    for x in new_lines:
        by_tree.setdefault(x.split(",")[0], []).append(x)
    want = [t for t in tree_order(base_text) if io.source_from_name(t) == source]
    if sorted(by_tree) != sorted(want):
        raise ValueError(f"the new {source} rows must cover exactly the {source} trees of the base")
    out = [base_text.splitlines()[0]]
    for x in base_text.splitlines()[1:]:
        t = x.split(",")[0]
        if io.source_from_name(t) != source:
            out.append(x)
        elif t in by_tree:
            out.extend(by_tree.pop(t))
    return "\n".join(out) + "\n"


def changes_only(base_text: str, text: str, source: str) -> bool:
    """True when text equals the base apart from the rows of source, same trees and order."""
    if base_text.splitlines()[0] != text.splitlines()[0] or tree_order(base_text) != tree_order(text):
        return False
    return all(lines_of(base_text, s) == lines_of(text, s) for s in SOURCES if s != source)


def take(base_text: str, picks: dict) -> str:
    """The stem file with, for each source in picks, the rows of that source from the given text."""
    out = base_text
    for s, text in picks.items():
        out = replace_source(out, lines_of(text, s), s)
    return out


def predict_rmse(plan: pd.DataFrame, chosen: dict, column: str = "official_rmse") -> tuple:
    """Pooled RMSE of a stem file that takes plan row chosen[source] for each source, from the scores of
    the probes in column. Returns (rmse, lines of the working). A source whose choice is the base adds
    nothing. Raises ValueError when a needed score is missing or a probe changes another source."""
    p = plan.set_index("id")
    if BASE not in p.index or not np.isfinite(p.loc[BASE, column]):
        raise ValueError(f"the base has no {column}")
    b = float(p.loc[BASE, column])
    mse = b * b
    lines = [f"base {column} {b:.6f}"]
    for s in SOURCES:
        v = chosen[s]
        if v == BASE:
            continue
        if v not in p.index:
            raise ValueError(f"{v} is not in the plan")
        if p.loc[v, "source"] != s:
            raise ValueError(f"{v} changes {p.loc[v, 'source']}, not {s}")
        if not np.isfinite(p.loc[v, column]):
            raise ValueError(f"{v} has no {column}")
        d = float(p.loc[v, column]) ** 2 - b * b
        mse += d
        lines.append(f"{s} {v}: {column} {float(p.loc[v, column]):.6f}, change of the mean square error "
                     f"{d:+.3e}")
    if mse <= 0:
        raise ValueError("the predicted mean square error is not positive")
    return float(np.sqrt(mse)), lines


def combine(plan: pd.DataFrame, chosen: dict, heights: dict, root: Path = POOL, out: str = "combined",
            whorls: Path = Path("results/submissions/final"), column: str = "official_rmse") -> tuple:
    """Build root/out/upload.zip: the whorl file of the folder whorls and the stem file with one variant
    per source from the plan (rows read from the probe folders). Returns (report lines, ok, predicted
    RMSE or None when a score is missing)."""
    root, whorls = Path(root), Path(whorls)
    p = plan.set_index("id")
    ok = True
    lines = ["stem = " + ", ".join(f"{s} {chosen[s]}" for s in SOURCES)]

    def check(msg, good):
        nonlocal ok
        ok &= bool(good)
        lines.append(msg + ("  PASS" if good else "  FAIL"))

    def stem_text(v):
        folder = Path(p.loc[v, "folder"])
        folder = folder if folder.is_absolute() or folder.exists() else root / folder
        f = folder / submit.STEM_NAME
        data = f.read_bytes()
        check(f"{v}: stem file sha256 {sha256(data)[:16]} as planned", sha256(data) == p.loc[v, "stem_sha256"])
        return data.decode()

    base = stem_text(BASE)
    picks = {}
    for s in SOURCES:
        v = chosen[s]
        if v == BASE:
            continue
        t = stem_text(v)
        check(f"{v}: differs from the base in {p.loc[v, 'source']} rows only",
              changes_only(base, t, p.loc[v, "source"]) and p.loc[v, "source"] == s)
        picks[s] = t
    text = take(base, picks)
    stem = pd.read_csv(_io.StringIO(text), dtype={"TreeID": str})
    branch_bytes = (whorls / submit.BRANCH_NAME).read_bytes()
    branch = pd.read_csv(_io.BytesIO(branch_bytes), dtype={"TreeID": str})
    path = submit.write_upload(branch, stem, heights, root / out)
    b_new, s_new = submit.read_zip(path)
    with zipfile.ZipFile(path) as z:
        check("whorl file byte identical to the whorl folder", z.read(submit.BRANCH_NAME) == branch_bytes)
        check("stem member equals the combined stem csv",
              z.read(submit.STEM_NAME) == (root / out / submit.STEM_NAME).read_bytes())
    for s in SOURCES:
        want = lines_of(picks.get(s, base), s)
        check(f"{s} stem rows ({len(want)}) from {chosen[s]}", lines_of(text, s) == want)
    problems = submit.validate(b_new, s_new, heights)
    check(f"validator: {len(problems)} problems, {len(heights)} trees", not problems)
    pred = None
    try:
        pred, work = predict_rmse(plan, chosen, column)
        lines.extend(work)
        lines.append(f"predicted pooled stem RMSE ({column}): {pred:.6f}")
    except ValueError as e:
        lines.append(f"no prediction: {e}")
    lines.append("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    return lines, ok, pred
