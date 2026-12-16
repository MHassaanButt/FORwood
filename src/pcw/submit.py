"""Build and validate the two submission files and the zip.

The CV scores what would be uploaded (Task 39): serialized_whorls and serialized_stem pass
predictions through format_branch / format_stem, the csv text and the reader of read_zip, so the
held out numbers see the same rounding (Z to 4 decimals, D to 5), the same clipping to the tree and
the same removal of duplicates as the zip.
"""
from __future__ import annotations

import io as _io
import math
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BRANCH_COLS = ["TreeID", "Z", "whorl_number"]
STEM_COLS = ["TreeID", "Z", "D"]
BRANCH_NAME, STEM_NAME = "branch_references.csv", "stem_references.csv"


def required_heights(top: float) -> np.ndarray:
    """Heights every tree must carry: 0.6, 1.3, 2.0 and each whole metre up to the tree top."""
    h = [0.6, 1.3, 2.0] + [float(m) for m in range(3, int(np.floor(top + 1e-9)) + 1)]
    return np.array([v for v in h if v <= top + 1e-9])


def predict_trees(model, names, heights: dict):
    """Predictions for each tree: whorl heights, dense profile and official grid profile."""
    from pcw import io, scoring

    whorls, dense, official = {}, {}, {}
    for n in names:
        wz, sz, sd = model.predict(io.source_from_name(n), heights[n], tree_id=n)
        whorls[n] = wz
        dense[n] = scoring.extend_above_top(sz, sd, heights[n])
        official[n] = official_profile(sz, sd, heights[n])
    return whorls, dense, official


def official_profile(sz, sd, height: float) -> tuple:
    """The stem rows written for one tree: the official grid of the tree, D interpolated from the
    profile (sz, sd), carried above the top (scoring.extend_above_top)."""
    from pcw import scoring

    og = scoring.official_grid(height)
    return scoring.extend_above_top(og, np.interp(og, sz, sd), height)


Z_DEC, D_DEC = 4, 5


def z_values(z, top: float | None = None) -> np.ndarray:
    """Whorl heights as written: rounded to Z_DEC decimals, a value that rounds above the tree top
    put at the top rounded down, sorted, each value once."""
    v = np.array([round(float(x), Z_DEC) for x in np.ravel(np.asarray(z, float))], float)
    if top is not None:
        cap = round(math.floor(float(top) * 10**Z_DEC + 1e-6) / 10**Z_DEC, Z_DEC)
        v = np.where(v > top + 1e-9, cap, v)
    return np.unique(v)


def format_branch(whorls: dict, heights: dict | None = None) -> pd.DataFrame:
    """whorls maps TreeID to heights. Numbers whorls 1..n by ascending Z. Z is rounded to 4
    decimals; heights (TreeID to top): a Z that rounds above the top is set to the top rounded
    down. Heights that round to the same Z are written once (the zip may not repeat TreeID and Z)."""
    rows = []
    for t, z in whorls.items():
        top = None if heights is None else heights[t]
        for i, v in enumerate(z_values(z, top)):
            rows.append((t, float(v), i + 1))
    return pd.DataFrame(rows, columns=BRANCH_COLS)


def format_stem(profiles: dict) -> pd.DataFrame:
    """profiles maps TreeID to (z, d)."""
    parts = []
    for t, (z, d) in profiles.items():
        parts.append(pd.DataFrame({"TreeID": t, "Z": np.round(np.asarray(z, float), Z_DEC),
                                   "D": np.round(np.asarray(d, float), D_DEC)}))
    return pd.concat(parts, ignore_index=True)


def parse_csv(text) -> pd.DataFrame:
    """One submission csv (str or bytes) as read_zip reads it."""
    raw = text.encode() if isinstance(text, str) else text
    return pd.read_csv(_io.BytesIO(raw), dtype={"TreeID": str})


def serialized_whorls(whorls: dict, heights: dict | None = None) -> dict:
    """The whorl heights of every tree as the scorer reads them back from the zip: format_branch,
    csv text, parse_csv. A tree without rows gets an empty array. Keys as given."""
    keys = {str(t): t for t in whorls}
    if len(keys) != len(whorls):
        raise ValueError("TreeIDs collide as text")
    out = {t: np.empty(0) for t in whorls}
    df = format_branch(whorls, heights)
    if len(df):
        back = parse_csv(df.to_csv(index=False))
        for t, g in back.groupby("TreeID", sort=False):
            out[keys[t]] = g.Z.to_numpy(float)
    return out


def serialized_stem(profiles: dict) -> dict:
    """The stem rows (z, d) of every tree as read back from the zip (format_stem, csv, parse_csv)."""
    keys = {str(t): t for t in profiles}
    back = parse_csv(format_stem(profiles).to_csv(index=False))
    return {keys[t]: (g.Z.to_numpy(float), g.D.to_numpy(float))
            for t, g in back.groupby("TreeID", sort=False)}


def validate(branch: pd.DataFrame, stem: pd.DataFrame, heights: dict) -> list:
    """Return a list of problems, empty when the submission is valid. heights: TreeID to top."""
    bad = []
    ids = set(heights)
    for name, df, cols in ((BRANCH_NAME, branch, BRANCH_COLS), (STEM_NAME, stem, STEM_COLS)):
        if list(df.columns) != cols:
            bad.append(f"{name}: columns {list(df.columns)} are not {cols}")
            continue
        num = df[cols[1:]].apply(pd.to_numeric, errors="coerce")
        if num.isna().any().any() or not np.isfinite(num.to_numpy()).all():
            bad.append(f"{name}: missing or non finite values")
        if df["TreeID"].isna().any():
            bad.append(f"{name}: missing TreeID")
        got = set(df["TreeID"].astype(str))
        if got - ids:
            bad.append(f"{name}: unknown TreeIDs {sorted(got - ids)[:5]}")
        if ids - got:
            bad.append(f"{name}: missing TreeIDs {sorted(ids - got)[:5]} ({len(ids - got)} total)")
        if df.duplicated(["TreeID", "Z"]).any():
            bad.append(f"{name}: duplicate TreeID and Z")
    if bad:
        return bad
    for t, g in branch.groupby("TreeID"):
        z = g["Z"].to_numpy()
        if z.min() < 0 or z.max() > heights[str(t)] + 1e-9:
            bad.append(f"{BRANCH_NAME}: Z outside the tree for {t}")
        order = g.sort_values("Z")["whorl_number"].to_numpy()
        if not np.array_equal(order, np.arange(1, len(g) + 1)):
            bad.append(f"{BRANCH_NAME}: whorl_number is not 1..n by ascending Z for {t}")
    for t, g in stem.groupby("TreeID"):
        z = g["Z"].to_numpy()
        if (g["D"] <= 0).any() or (g["D"] > 2.0).any():
            bad.append(f"{STEM_NAME}: D outside (0, 2] m for {t}")
        if z.min() < 0 or z.max() > heights[str(t)] + 1.0:
            bad.append(f"{STEM_NAME}: Z outside the tree for {t}")
        if np.any(np.diff(z) <= 0):
            bad.append(f"{STEM_NAME}: Z not ascending for {t}")
        if not np.isclose(z.min(), 0.0):
            bad.append(f"{STEM_NAME}: profile of {t} does not start at 0.0 m")
        if z.max() <= heights[str(t)] + 1e-9:
            bad.append(f"{STEM_NAME}: profile of {t} does not reach above the tree top")
        miss = [h for h in required_heights(heights[str(t)]) if not np.isclose(z, h).any()]
        if miss:
            bad.append(f"{STEM_NAME}: {t} lacks required heights {miss[:5]}")
    return bad


STAMPS_ENV = "ZIP_STAMPS_FROM"


def zip_stamps(out: Path) -> dict:
    """Member timestamps to reuse: with the environment variable ZIP_STAMPS_FROM set to a folder
    laid out as results/submissions, those of the zip at <folder>/<out folder>/<out name>, so a
    rebuilt zip can equal the earlier one byte for byte (the members are otherwise stamped with
    the time of writing). Empty when unset or when there is no such zip."""
    root = os.environ.get(STAMPS_ENV)
    if not root:
        return {}
    ref = Path(root) / Path(out).parent.name / Path(out).name
    if not ref.is_file():
        return {}
    with zipfile.ZipFile(ref) as z:
        return {i.filename: i.date_time for i in z.infolist()}


def _member(name: str, stamps: dict):
    """The member name, or a ZipInfo with the reused timestamp (as writestr builds it)."""
    if name not in stamps:
        return name
    zi = zipfile.ZipInfo(name, date_time=stamps[name])
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = 0o600 << 16
    return zi


def write_zip(branch, stem, heights: dict, out: Path, stamps: dict | None = None) -> None:
    """Validate, write the zip to a temp name, read it back, validate again, then rename.

    stamps: member name to zip date_time; by default zip_stamps(out) (the time of writing when unset).
    Raises ValueError and leaves no file when any check fails.
    """
    problems = validate(branch, stem, heights)
    if problems:
        raise ValueError("submission invalid:\n" + "\n".join(problems[:20]))
    tmp = out.with_suffix(".tmp")
    stamps = zip_stamps(out) if stamps is None else stamps
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(_member(BRANCH_NAME, stamps), branch.to_csv(index=False))
        z.writestr(_member(STEM_NAME, stamps), stem.to_csv(index=False))
    try:
        back = read_zip(tmp)
        again = validate(back[0], back[1], heights)
        if again:
            raise ValueError("zip failed validation after writing:\n" + "\n".join(again[:20]))
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out)


UPLOAD_NAME = "upload.zip"
SUBMISSIONS = Path("results/submissions")


def stem_of(name: str, root: Path = SUBMISSIONS) -> pd.DataFrame:
    """The stem file of an earlier submission folder under root, unchanged."""
    f = (Path(root) / name / STEM_NAME).resolve()
    if Path(root).resolve() not in f.parents or not f.is_file():
        raise ValueError(f"no stem file for submission {name}")
    return pd.read_csv(f, dtype={"TreeID": str})


def write_upload(branch, stem, heights: dict, folder: Path) -> Path:
    """The one file to upload, folder/upload.zip, plus the two csv files behind it.

    Nothing is written when a check fails."""
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = folder / UPLOAD_NAME
    write_zip(branch, stem, heights, out)
    branch.to_csv(folder / BRANCH_NAME, index=False)
    stem.to_csv(folder / STEM_NAME, index=False)
    for f in (out, folder / BRANCH_NAME, folder / STEM_NAME):
        f.chmod(0o600)
    return out


def read_zip(path: Path):
    """Read both files back from a zip. The zip must hold exactly the two names at its root."""
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != sorted([BRANCH_NAME, STEM_NAME]):
            raise ValueError(f"zip must hold exactly {BRANCH_NAME} and {STEM_NAME}, "
                             f"found {z.namelist()}")
        b = parse_csv(z.read(BRANCH_NAME))
        s = parse_csv(z.read(STEM_NAME))
    return b, s
