"""Inner stem radius: robust alternatives to the circle fit radius of each stem slice.

The circle fits of pcw.geometry read too thick from 6 m up (bark roughness, branch stubs, noise
in the radius). For every slice that the tracker accepted (geo ok), the circle is fitted again
around the smoothed axis (pcw.geometry.fit_circle, centre shift at most REFIT_SHIFT); a refit is
kept when its radius is within REFIT_TOL of the tracked radius. From that centre the stem points
are those within BAND of the fitted circle, and the radius variants are:
  fit      the refit radius (a check against the tracked radius)
  q<p>     the p percent quantile of the stem points' distances from the centre (QUANTILES)
  dw       a weighted algebraic circle fit of the stem points with the points beyond the median
           distance down weighted (DW_WEIGHT), iterated DW_ITER times
Slices without a kept refit get NaN. use() puts a variant in place of r_raw in a geometry dict, so
the stem model works on it unchanged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from pcw import dataversion, geometry, io

VERSION = "1"
QUANTILES = (10, 20, 30, 40, 50)
BAND = 0.05
REFIT_SHIFT, REFIT_TOL = 0.08, 0.01
DW_WEIGHT, DW_ITER = 0.2, 3
VARIANTS = ("fit", *(f"q{q}" for q in QUANTILES), "dw")


def weighted_circle(x, y, w):
    """Weighted algebraic circle fit: centre and radius (None when degenerate)."""
    a = np.column_stack([2 * x, 2 * y, np.ones(len(x))]) * np.sqrt(w)[:, None]
    b = (x**2 + y**2) * np.sqrt(w)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    r2 = sol[2] + sol[0] ** 2 + sol[1] ** 2
    return (float(sol[0]), float(sol[1]), float(np.sqrt(r2))) if r2 > 0 else None


def slice_radii(px, py, centre, r_track):
    """Radius variants of one slice (dict of variant to radius, NaN when the refit fails)."""
    out = dict.fromkeys(VARIANTS, np.nan)
    m = np.hypot(px - centre[0], py - centre[1]) < geometry.WINDOW
    fit = geometry.fit_circle(px[m], py[m], centre=centre, max_shift=REFIT_SHIFT)
    if fit is None or abs(fit[2] - r_track) > REFIT_TOL:
        return out
    cx, cy, r = fit[:3]
    d = np.hypot(px - cx, py - cy)
    band = np.abs(d - r) <= BAND
    if band.sum() < 10:
        return out
    db = d[band]
    out["fit"] = r
    for q in QUANTILES:
        out[f"q{q}"] = float(np.percentile(db, q))
    bx, by = px[band], py[band]
    c = (cx, cy, r)
    for _ in range(DW_ITER):
        dd = np.hypot(bx - c[0], by - c[1])
        c = weighted_circle(bx, by, np.where(dd <= np.median(dd), 1.0, DW_WEIGHT)) or c
    out["dw"] = c[2]
    return out


def inner_radii(x, y, z, geo: dict) -> dict:
    """Per slice of geo: the radius variants (NaN where the slice was not accepted)."""
    sl = geometry._Slices(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    n = len(geo["z"])
    out = {v: np.full(n, np.nan) for v in VARIANTS}
    for i in np.flatnonzero(geo["ok"]):
        if i >= len(sl.zc):
            continue
        px, py = sl.pts(i)
        r = slice_radii(px, py, (geo["cx"][i], geo["cy"][i]), geo["r_raw"][i])
        for v in VARIANTS:
            out[v][i] = r[v]
    return out


def inner_data(tid: str, path=None, cache_dir=None, geo=None) -> dict:
    """inner_radii of one tree, cached by tree id and code versions."""
    f = Path(dataversion.resolve(cache_dir, "stem")) / f"{tid}_inner{VERSION}_g{geometry.VERSION}.npz"
    if not f.exists():
        if path is None or geo is None:
            raise FileNotFoundError(f"no cached inner radii for tree {tid}")
        data = inner_radii(*io.load_cloud(path), geo)
        io.savez_atomic(f, **data)
    with np.load(f, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def use(geo: dict, data: dict, variant: str) -> dict:
    """geo with r_raw replaced by a radius variant; slices without it are no longer ok."""
    if variant == "track":
        return geo
    r = np.asarray(data[variant], float)
    g = dict(geo)
    g["r_raw"] = r
    g["ok"] = np.asarray(geo["ok"], bool) & np.isfinite(r)
    return g
