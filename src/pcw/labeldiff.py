"""Compare two versions of the label files. Pure functions on frames, summary level only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

MATCH_RADIUS = 0.25  # a label counts as the same whorl when the other version has one this close
MOVED = 0.05  # matched labels further apart than this count as moved
D_SAME = 1e-4  # stem diameters closer than this count as unchanged
_BIG = 1e3


def source_of(tree_id: str) -> str:
    from pcw import io
    try:
        return io.source_from_name(tree_id)
    except ValueError:
        return "UNKNOWN"


def diff_whorls(old, new, radius: float = MATCH_RADIUS, moved: float = MOVED) -> dict:
    """Old and new whorl heights of one tree: added, removed, moved and the matched shifts."""
    old, new = np.sort(np.asarray(old, float)), np.sort(np.asarray(new, float))
    shifts = np.empty(0)
    if len(old) and len(new):
        d = new[None, :] - old[:, None]
        cost = np.where(np.abs(d) <= radius, np.abs(d), _BIG)
        i, j = linear_sum_assignment(cost)
        ok = cost[i, j] < _BIG
        shifts = d[i[ok], j[ok]]
    n_match = len(shifts)
    n_moved = int((np.abs(shifts) > moved).sum())
    return {"old": len(old), "new": len(new), "matched": n_match, "removed": len(old) - n_match,
            "added": len(new) - n_match, "moved": n_moved, "shifts": shifts,
            "changed": bool(len(old) - n_match or len(new) - n_match or n_moved)}


def diff_stem(old: pd.DataFrame, new: pd.DataFrame) -> dict:
    """Stem rows of one tree (columns Z and D) in two versions."""
    ko = old.assign(k=old["Z"].round(4)).set_index("k")["D"]
    kn = new.assign(k=new["Z"].round(4)).set_index("k")["D"]
    both = ko.index.intersection(kn.index)
    changed = int((np.abs(ko[both] - kn[both]) > D_SAME).sum()) if len(both) else 0
    removed, added = len(ko.index.difference(kn.index)), len(kn.index.difference(ko.index))
    o = old.sort_values("Z")
    n = new.sort_values("Z")
    err = np.interp(o["Z"].to_numpy(), n["Z"].to_numpy(), n["D"].to_numpy()) - o["D"].to_numpy()
    return {"rows_old": len(old), "rows_new": len(new), "changed": changed, "removed": removed,
            "added": added, "sq": float((err**2).sum()), "n": len(err),
            "tree_changed": bool(changed or removed or added)}


def diff_labels(stem_old, branch_old, stem_new, branch_new):
    """Per source tables of tree and label changes between two label versions."""
    rows_t, rows_w, rows_s = [], [], []
    ids_o = set(stem_old.TreeID) | set(branch_old.TreeID)
    ids_n = set(stem_new.TreeID) | set(branch_new.TreeID)
    for t in sorted(ids_o | ids_n):
        s = source_of(t)
        rows_t.append({"source": s, "TreeID": t, "added": t not in ids_o, "removed": t not in ids_n})
        if t in ids_o and t in ids_n:
            w = diff_whorls(branch_old.loc[branch_old.TreeID == t, "Z"],
                            branch_new.loc[branch_new.TreeID == t, "Z"])
            rows_w.append({"source": s, "TreeID": t, **w})
            so, sn = stem_old[stem_old.TreeID == t], stem_new[stem_new.TreeID == t]
            if len(so) and len(sn):
                rows_s.append({"source": s, "TreeID": t, **diff_stem(so, sn)})
    return pd.DataFrame(rows_t), pd.DataFrame(rows_w), pd.DataFrame(rows_s)


def summarise(trees: pd.DataFrame, whorls: pd.DataFrame, stems: pd.DataFrame) -> pd.DataFrame:
    """One row per source and an ALL row, as the summary tables written by the script."""
    out = []
    srcs = sorted(set(trees.source)) if len(trees) else []
    for s in [*srcs, "ALL"]:
        pick = (lambda d: d) if s == "ALL" else (lambda d, s=s: d[d.source == s])
        t, w, st = pick(trees), pick(whorls), pick(stems)
        shifts = np.concatenate(list(w["shifts"])) if len(w) else np.empty(0)
        out.append({
            "source": s, "trees_added": int(t.added.sum()), "trees_removed": int(t.removed.sum()),
            "trees_compared": len(w),
            "whorl_trees_changed": int(w.changed.sum()) if len(w) else 0,
            "whorl_labels_old": int(w.old.sum()) if len(w) else 0,
            "whorl_added": int(w.added.sum()) if len(w) else 0,
            "whorl_removed": int(w.removed.sum()) if len(w) else 0,
            "whorl_moved_gt5cm": int(w.moved.sum()) if len(w) else 0,
            "shift_mean": float(shifts.mean()) if len(shifts) else np.nan,
            "shift_mean_abs": float(np.abs(shifts).mean()) if len(shifts) else np.nan,
            "stem_trees_changed": int(st.tree_changed.sum()) if len(st) else 0,
            "stem_rows_changed": int(st.changed.sum()) if len(st) else 0,
            "stem_rows_added": int(st.added.sum()) if len(st) else 0,
            "stem_rows_removed": int(st.removed.sum()) if len(st) else 0,
            "stem_rmse_pooled": float(np.sqrt(st.sq.sum() / st.n.sum())) if len(st) else np.nan,
            "stem_rmse_per_tree": float(np.sqrt(st.sq / st.n).mean()) if len(st) else np.nan,
        })
    return pd.DataFrame(out).set_index("source")
