"""Data version: a checksum of the label files and the cloud file list, used in every cache path.

The version covers the two train label files (their bytes) and the sorted list of cloud files with
their sizes for train and test. Cloud contents are not read. Any change to labels or to the list
gives a new version, so caches built on older data are never reused.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

CACHE_ROOT = Path("cache")
LABEL_FILES = ("stem_references.csv", "branch_references.csv")
_state = {"root": Path("dataset")}
_memo: dict = {}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def describe(root) -> dict:
    """Checksums and counts for one dataset folder."""
    root = Path(root)
    labels = {n: _sha((root / "train" / n).read_bytes()) for n in LABEL_FILES}
    clouds = sorted((split, p.name, p.stat().st_size) for split in ("train", "test")
                    for p in (root / split / "laz").glob("*.laz"))
    listing = _sha("\n".join(f"{s}/{n}/{z}" for s, n, z in clouds).encode())
    full = _sha(("|".join(labels[n] for n in LABEL_FILES) + "|" + listing).encode())
    return {"version": full[:12], "labels": labels, "cloud_list": listing,
            "n_train": sum(1 for c in clouds if c[0] == "train"),
            "n_test": sum(1 for c in clouds if c[0] == "test"), "clouds": clouds}


def data_version(root=None) -> str:
    """Short version id of a dataset folder (the current one when root is None)."""
    root = Path(root) if root is not None else _state["root"]
    key = str(root.resolve())
    if key not in _memo:
        _memo[key] = describe(root)["version"]
    return _memo[key]


def use(root) -> str:
    """Select the dataset folder whose version names the cache folders. Returns the version."""
    _state["root"] = Path(root)
    return data_version()


def cache_dir(name: str) -> Path:
    """cache/<version>/<name> for the selected dataset."""
    return CACHE_ROOT / data_version() / name


def resolve(cache_dir_arg, name: str) -> Path:
    """An explicit cache folder as given, or the versioned default."""
    return Path(cache_dir_arg) if cache_dir_arg is not None else cache_dir(name)
