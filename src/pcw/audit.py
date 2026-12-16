"""Functions used by the data audit. All of them work on plain arrays or frames."""
import re
from pathlib import Path

import laspy
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

BANDS = (0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0)


def name_pattern(name: str) -> str:
    """Digits become N, so 'plot3_tree10' becomes 'plotN_treeN'."""
    return re.sub(r"\d+", "N", name)


def cloud_stats(path: Path, root: Path) -> dict:
    las = laspy.read(path)
    x, y, z = (np.asarray(a, dtype=float) for a in (las.x, las.y, las.z))
    n = len(z)
    low = float(np.sum(z < z.min() + 2.0)) / 2.0
    top = float(np.sum(z > z.max() - 2.0)) / 2.0
    ids = re.findall(r"\d+", path.stem)
    rel = path.relative_to(root)
    return {
        "file": str(rel),
        "source": rel.parts[0] if len(rel.parts) > 1 else "",
        "tree_name": path.stem,
        "id_guess": ids[-1] if ids else "",
        "n_points": n,
        "z_min": float(z.min()),
        "z_max": float(z.max()),
        "height": float(z.max() - z.min()),
        "x_extent": float(x.max() - x.min()),
        "y_extent": float(y.max() - y.min()),
        "pts_per_m_low": low,
        "pts_per_m_top": top,
        "dims": ",".join(las.point_format.dimension_names),
    }


def band_density(z: np.ndarray, edges=BANDS) -> list:
    """Points per metre of height in each band. NaN for bands above the tree top."""
    top = float(z.max())
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo >= top:
            out.append(np.nan)
            continue
        out.append(float(np.sum((z >= lo) & (z < hi))) / (min(hi, top) - lo))
    return out


def axis_at(stem: pd.DataFrame, z: np.ndarray):
    """Stem centre x, y and radius at heights z, interpolated from stem labels."""
    s = stem.sort_values("Z")
    zz = s["Z"].to_numpy()
    return (
        np.interp(z, zz, s["X"].to_numpy()),
        np.interp(z, zz, s["Y"].to_numpy()),
        np.interp(z, zz, s["D"].to_numpy()) / 2.0,
    )


def stem_visibility(x, y, z, stem: pd.DataFrame, min_pts: int = 20, half: float = 0.05):
    """Per stem label: points in a ring around the stem within +-half in height."""
    ax, ay, r = axis_at(stem, z)
    d = np.hypot(x - ax, y - ay)
    ring = (d > 0.8 * r) & (d < 1.3 * r)
    zr = np.sort(z[ring])
    zl = stem["Z"].to_numpy()
    counts = np.searchsorted(zr, zl + half) - np.searchsorted(zr, zl - half)
    return counts, counts >= min_pts


def attachment_signal(z, d, r, zmax, step=0.02, width=0.6, smooth=0.05):
    """Smoothed count of points just outside the stem, per height bin.

    A whorl shows up as a peak because branch stubs leave the stem there.
    """
    sel = (d > 1.25 * r) & (d < 1.25 * r + width)
    edges = np.arange(0.0, zmax + step, step)
    hist, _ = np.histogram(z[sel], bins=edges)
    sig = uniform_filter1d(hist.astype(float), max(1, round(smooth / step)))
    return 0.5 * (edges[:-1] + edges[1:]), sig


def label_offsets(centers, sig, label_z, window=0.3, ctx=1.0):
    """Offset of the signal maximum from each label, and peak over local median."""
    rows = []
    for lz in label_z:
        m = np.abs(centers - lz) <= window
        if not m.any():
            rows.append((np.nan, np.nan))
            continue
        i = np.flatnonzero(m)[np.argmax(sig[m])]
        loc = sig[np.abs(centers - lz) <= ctx]
        rows.append((float(centers[i] - lz), float(sig[i] / (np.median(loc) + 1e-9))))
    return pd.DataFrame(rows, columns=["offset", "peak_ratio"])


def whorl_tree_stats(b: pd.DataFrame, height: float) -> dict:
    """Spacing and position summary for the whorl labels of one tree."""
    z = np.sort(b["Z"].to_numpy())
    gaps = np.diff(z)
    has = len(gaps) > 0
    med = float(np.median(gaps)) if has else np.nan
    by_number = b.sort_values("whorl_number")["Z"].to_numpy()
    return {
        "n_whorls": len(z),
        "z_lowest": float(z[0]),
        "z_highest": float(z[-1]),
        "rel_lowest": float(z[0] / height),
        "rel_highest": float(z[-1] / height),
        "n_top25": int(np.sum(z > 0.75 * height)),
        "gap_mean": float(gaps.mean()) if has else np.nan,
        "gap_std": float(gaps.std()) if has else np.nan,
        "gap_min": float(gaps.min()) if has else np.nan,
        "gap_max": float(gaps.max()) if has else np.nan,
        "gap_cv": float(gaps.std() / gaps.mean()) if has else np.nan,
        "n_big_gaps": int(np.sum(gaps > 2.0 * med)) if has else 0,
        "n_dup_z": int(np.sum(gaps < 1e-6)),
        "number_matches_z_order": bool(np.all(np.diff(by_number) >= 0)),
    }


def stem_tree_stats(s: pd.DataFrame, height: float) -> dict:
    """Stem label summary for one tree."""
    s = s.sort_values("Z")
    z, d = s["Z"].to_numpy(), s["D"].to_numpy()
    d13 = float(np.interp(1.3, z, d)) if z[0] <= 1.3 <= z[-1] else np.nan
    d06 = float(np.interp(0.6, z, d)) if z[0] <= 0.6 <= z[-1] else np.nan
    up = np.diff(d) > 0.005
    return {
        "n_stem": len(z),
        "stem_z_lo": float(z[0]),
        "stem_z_hi": float(z[-1]),
        "stem_hi_rel": float(z[-1] / height),
        "step_median": float(np.median(np.diff(z))) if len(z) > 1 else np.nan,
        "d_min": float(d.min()),
        "d_max": float(d.max()),
        "d_13": d13,
        "d_06": d06,
        "flare_06_13": np.nan if np.isnan(d13) or np.isnan(d06) else d06 / d13,
        "n_d_increases": int(up.sum()),
        "monotone": bool(not up.any()),
        "has_nan": bool(np.isnan(d).any()),
    }
