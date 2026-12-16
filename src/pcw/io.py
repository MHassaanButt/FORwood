"""Reading clouds and labels, and the source and group rules."""
import os
import re
import secrets
from pathlib import Path

import laspy
import numpy as np
import pandas as pd

SOURCES = ("FI", "NO", "SE")


def savez_atomic(f, compressed: bool = False, **arrays) -> Path:
    """np.savez to f through a temp file of its own (process id and a random part in the name),
    then an atomic rename: jobs writing the same cache entry never share or clobber a temp file and
    a reader never sees a half written file."""
    f = Path(f)
    f.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp.npz")
    try:
        (np.savez_compressed if compressed else np.savez)(tmp, **arrays)
        tmp.chmod(0o600)
        tmp.replace(f)
    finally:
        tmp.unlink(missing_ok=True)
    return f
SE_SITES = ("road", "west", "center", "north", "edge")


def source_from_name(name: str) -> str:
    """Source of a tree from its file name. Unknown patterns raise."""
    if re.fullmatch(r"\d+", name) or re.fullmatch(r"ext\d+_\d+_\d+", name):
        return "FI"  # ext<site>_<plot>_<tree>: external unlabelled Finnish pines (pcw.external)
    if re.fullmatch(r"plot\d+_tree\d+", name):
        return "NO"
    if re.fullmatch(r"(" + "|".join(SE_SITES) + r")_\d+", name):
        return "SE"
    raise ValueError(f"unknown tree name pattern: {name}")


def group_of(name: str, fi_group: str = "tree") -> str:
    """CV group: NO by plot, SE by site prefix, FI by tree (or hundreds digit if asked)."""
    src = source_from_name(name)
    if src == "NO":
        return name.split("_")[0]
    if src == "SE":
        return name.split("_")[0]
    return name[0] if fi_group == "hundreds" else name


def tree_height(path) -> float:
    """Height above ground from the file header, without reading the points."""
    with laspy.open(path) as f:
        return float(f.header.maxs[2])


def load_cloud(path):
    """x, y, z as float arrays."""
    las = laspy.read(path)
    return tuple(np.asarray(a, dtype=float) for a in (las.x, las.y, las.z))


def clean_labels(stem: pd.DataFrame, branch: pd.DataFrame):
    """Apply the label rules. Returns cleaned frames and the dropped counts."""
    neg = stem["Z"] < 0
    nan_d = stem["D"].isna()
    report = {
        "stem_rows": len(stem),
        "dropped_negative_z": int(neg.sum()),
        "dropped_missing_d": int((nan_d & ~neg).sum()),
    }
    stem = stem[~neg & ~nan_d].sort_values(["TreeID", "Z"]).reset_index(drop=True)
    branch = branch.sort_values(["TreeID", "Z"]).reset_index(drop=True)
    report["stem_rows_kept"] = len(stem)
    return stem, branch, report


def load_train(root):
    """Cleaned train labels, tree table with height, source and group, and the report."""
    train = Path(root) / "train"
    stem = pd.read_csv(train / "stem_references.csv", dtype={"TreeID": str})
    branch = pd.read_csv(train / "branch_references.csv", dtype={"TreeID": str})
    stem, branch, report = clean_labels(stem, branch)
    ids = sorted(set(stem.TreeID) & set(branch.TreeID))
    trees = pd.DataFrame({"TreeID": ids})
    trees["source"] = trees.TreeID.map(source_from_name)
    trees["height"] = [tree_height(train / "laz" / f"{t}.laz") for t in ids]
    return trees, stem, branch, report
