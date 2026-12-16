"""Score dumps that carry a record of what made them (Task 32 part E).

A dump is an npz of score arrays. save() adds a meta record: the data version, the fold of every
tree (the outer split of the repeat; empty for a final model on all trees), a hash of the model
config and the mirror flag. load() checks the record against what the reader expects and refuses a
mismatch. Dumps written before the record existed are read only with legacy=True, and only when
their name is one of LEGACY (Task 39: a dump made after Task 32 must carry the record); their fold
membership is then checked from the keys where the layout carries the fold (<fold>|tr or te|...:
a held out tree must be in that fold, a training tree must not). Expectations on extra fields of
the record (for example the tooth profile version) are checked with expect.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from pcw import dataversion, io

META_KEY = "__meta__"
# dumps written before the meta record existed (Tasks 28 and 29); no new dump may be read without it
LEGACY = frozenset({"no28_s0", "no28_s1", "no28_s2", "no29m_s0", "no29m_s1", "no29m_s2",
                    "final29m", "final29p"})


def config_sha(cfg) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def make_meta(cfg, folds: dict, mirror: bool, **extra) -> dict:
    """folds: tree -> outer fold of the repeat ({} for a final model)."""
    return {"data_version": dataversion.data_version(), "config_sha": config_sha(cfg),
            "folds": {str(t): int(k) for t, k in folds.items()}, "mirror": bool(mirror), **extra}


def save(f, arrays: dict, meta: dict) -> Path:
    if META_KEY in arrays:
        raise ValueError(f"{META_KEY} is reserved")
    return io.savez_atomic(f, compressed=True, **arrays, **{META_KEY: np.array(json.dumps(meta))})


def check_fold_keys(arrays: dict, folds: dict) -> None:
    """Keys <fold>|tr, te or ti<j>|<tree>|<component>: te and ti trees (held out) must sit in that
    fold, tr trees not."""
    bad = []
    for key in arrays:
        parts = key.split("|")
        if len(parts) != 4 or not parts[0].lstrip("-").isdigit():
            continue
        k, part, t = int(parts[0]), parts[1], parts[2]
        if t not in folds:
            bad.append(f"{t} is not in the split")
        elif (part == "te" or part.startswith("ti")) != (int(folds[t]) == k):
            bad.append(f"{t} ({part}) in fold {k} but the split puts it in fold {folds[t]}")
    if bad:
        raise ValueError("fold membership of the dump does not match: " + "; ".join(sorted(set(bad))[:5]))


def load(f, cfg=None, folds: dict | None = None, mirror: bool | None = None,
         legacy: bool = False, expect: dict | None = None) -> tuple:
    """(arrays, meta) of a dump; meta None for a legacy dump. Every given expectation (config,
    folds, mirror, the extra fields in expect) and the data version must match the record."""
    with np.load(f, allow_pickle=False) as a:
        arrays = {k: a[k] for k in a.files if k != META_KEY}
        meta = json.loads(str(a[META_KEY])) if META_KEY in a.files else None
    if meta is None:
        if not legacy:
            raise ValueError(f"{f} has no meta record; old dumps need legacy=True")
        if Path(f).stem not in LEGACY:
            raise ValueError(f"{f} has no meta record and is not one of the legacy dumps")
        if folds is not None:
            check_fold_keys(arrays, folds)
        return arrays, None
    problems = []
    if meta["data_version"] != dataversion.data_version():
        problems.append(f"data version {meta['data_version']} against {dataversion.data_version()}")
    if cfg is not None and meta["config_sha"] != config_sha(cfg):
        problems.append("model config differs")
    if folds is not None and meta["folds"] != {str(t): int(k) for t, k in folds.items()}:
        problems.append("fold membership differs")
    if mirror is not None and meta["mirror"] != bool(mirror):
        problems.append(f"mirror {meta['mirror']} against {bool(mirror)}")
    for k, v in (expect or {}).items():
        if k not in meta:
            problems.append(f"no {k} in the record")
        elif meta[k] != v:
            problems.append(f"{k} {meta[k]!r} against {v!r}")
    if problems:
        raise ValueError(f"{f}: " + "; ".join(problems))
    return arrays, meta
