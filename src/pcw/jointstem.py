"""Joint stem fit for the terrestrial clouds (Task 42 part E): centreline and radius fitted together
over stacks of slices, then shrunk toward a taper.

For every slice the tracker accepted (pcw.geometry, slices every 0.25 m), the points within
HALF_STACK of its height form a stack. In the stack the centre moves linearly with height and the
radius changes linearly with height (6 parameters: centre, centre slope, radius, radius slope), fitted
by iteratively reweighted Gauss Newton on the signed distance to the surface (distance to the axis
minus the radius), starting from the tracked axis and radius and using the points within BAND of that
circle. Weights:
  sectors  SECTORS azimuth sectors about the current centre count equally: a point's weight is one
           over the number of points of its sector; sectors with fewer than MIN_SECTOR_PTS points are
           left out, and a stack needs MIN_SECTORS sectors
  clutter  a Cauchy weight on the signed distance with scale C_OUT outside the surface (bark, stubs,
           needles, branches) and C_IN inside, so outward clutter counts less
The radius is read at the stack centre. Leave one sector out: the radius from the sector radii of the
other sectors, the jackknife spread of those estimates is the radius uncertainty s of the slice.
Shrinkage: clean lower slices (below min(LOWER_TOP, LOWER_U H), at least CLEAN_SECTORS sectors, s
at or below the median s of the lower slices) anchor a taper r = a (1 - z / H)^b (pcw.stem.fit_taper,
b pulled toward B0); every slice radius becomes the precision weighted mean of its own radius
(variance s^2) and the taper (variance TAU^2). All settings were fixed before any label was looked at.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from pcw import dataversion, geometry, io

VERSION = "1"
SECTORS = 12
HALF_STACK = 0.5  # m
BAND = 0.10  # m around the tracked circle
C_OUT, C_IN = 0.01, 0.02  # m
MIN_SECTOR_PTS = 5
MIN_SECTORS = 6
ITERS = 20
MAX_SHIFT = 0.10  # m of centre movement from the tracked axis
LOWER_TOP, LOWER_U = 8.0, 0.4
CLEAN_SECTORS = 9
TAU = 0.01  # m, prior sd of a slice radius about the taper
B0 = 1.0
S_FLOOR = 1e-3


def stack_fit(x, y, dz, c0, r0) -> dict | None:
    """Joint fit of one stack. x, y and dz (height minus the stack centre) of its points; c0, r0 the
    tracked centre and radius. Returns cx, cy (at the stack centre), r, r_slope, n_sec and s (the
    leave one sector out spread), or None when the stack has too few sectors or the fit runs off."""
    x, y, dz = (np.asarray(v, float) for v in (x, y, dz))
    d0 = np.hypot(x - c0[0], y - c0[1])
    m = np.abs(d0 - r0) <= BAND
    x, y, dz = x[m], y[m], dz[m]
    if len(x) < MIN_SECTOR_PTS * MIN_SECTORS:
        return None
    p = np.array([c0[0], c0[1], 0.0, 0.0, r0, 0.0])
    ridge = np.diag([0.0, 0.0, 1e-6, 1e-6, 0.0, 1e-6])
    for _ in range(ITERS):
        dx, dy = x - p[0] - p[2] * dz, y - p[1] - p[3] * dz
        rho = np.maximum(np.hypot(dx, dy), 1e-6)
        res = rho - p[4] - p[5] * dz
        sec = np.clip(((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * SECTORS).astype(int), 0,
                      SECTORS - 1)
        cnt = np.bincount(sec, minlength=SECTORS)
        used = cnt >= MIN_SECTOR_PTS
        if used.sum() < MIN_SECTORS:
            return None
        ws = np.where(used, 1.0 / np.maximum(cnt, 1), 0.0)[sec]
        c = np.where(res > 0, C_OUT, C_IN)
        w = ws / (1.0 + (res / c) ** 2)
        jac = np.column_stack([-dx / rho, -dy / rho, -dx / rho * dz, -dy / rho * dz,
                               -np.ones(len(dz)), -dz])
        a = jac.T @ (jac * w[:, None]) + ridge * w.sum()
        step = -np.linalg.solve(a, jac.T @ (w * res))
        p = p + step
        if np.hypot(p[0] - c0[0], p[1] - c0[1]) > MAX_SHIFT or not (0.5 * r0 <= p[4] <= 1.5 * r0):
            return None
        if np.max(np.abs(step)) < 1e-6:
            break
    dx, dy = x - p[0] - p[2] * dz, y - p[1] - p[3] * dz
    rho = np.hypot(dx, dy)
    res = rho - p[4] - p[5] * dz
    sec = np.clip(((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * SECTORS).astype(int), 0, SECTORS - 1)
    wr = 1.0 / (1.0 + (res / np.where(res > 0, C_OUT, C_IN)) ** 2)
    rs = []
    for k in range(SECTORS):
        mk = sec == k
        if mk.sum() >= MIN_SECTOR_PTS:
            rs.append(float(np.sum(wr[mk] * (rho[mk] - p[5] * dz[mk])) / np.sum(wr[mk])))
    rs = np.array(rs)
    if len(rs) < MIN_SECTORS:
        return None
    n = len(rs)
    loo = (rs.sum() - rs) / (n - 1)
    s = float(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))
    return {"cx": float(p[0]), "cy": float(p[1]), "r": float(p[4]), "r_slope": float(p[5]),
            "n_sec": n, "s": s}


def joint_radii(x, y, z, geo: dict) -> dict:
    """Per slice of geo (accepted slices only): joint radius, spread, sector count and centre."""
    o = np.argsort(np.asarray(z, float), kind="stable")
    x, y, z = (np.asarray(v, float)[o] for v in (x, y, z))
    n = len(geo["z"])
    out = {k: np.full(n, np.nan) for k in ("r", "s", "n_sec", "cx", "cy")}
    for i in np.flatnonzero(np.asarray(geo["ok"], bool)):
        r0 = float(geo["r_raw"][i])
        if not np.isfinite(r0) or r0 <= 0:
            continue
        zc = float(geo["z"][i])
        a, b = np.searchsorted(z, zc - HALF_STACK), np.searchsorted(z, zc + HALF_STACK, side="right")
        f = stack_fit(x[a:b], y[a:b], z[a:b] - zc, (float(geo["cx"][i]), float(geo["cy"][i])), r0)
        if f is not None:
            for k, v in out.items():
                v[i] = f[k]
    return out


def shrink(z, r, s, n_sec, h: float) -> tuple:
    """Radii shrunk toward a taper anchored in the clean lower slices: (radii, clean mask, (a, b)).
    Without 4 clean slices the radii are returned unchanged and (a, b) is None."""
    from pcw import stem as stem_mod
    z, r, s, n_sec = (np.asarray(v, float) for v in (z, r, s, n_sec))
    ok = np.isfinite(r) & np.isfinite(s)
    lower = ok & (z <= min(LOWER_TOP, LOWER_U * h))
    if lower.sum() < 4:
        return r.copy(), np.zeros(len(z), bool), None
    clean = lower & (n_sec >= CLEAN_SECTORS) & (s <= np.median(s[lower]) + 1e-12)
    if clean.sum() < 4:
        return r.copy(), clean, None
    a, b = stem_mod.fit_taper(z[clean], 2 * r[clean], np.ones(int(clean.sum())), h, B0)
    rt = stem_mod.taper_curve(z, a, b, h) / 2
    v = np.maximum(s, S_FLOOR) ** 2
    out = np.where(ok, (r / v + rt / TAU**2) / (1 / v + 1 / TAU**2), np.nan)
    return out, clean, (a, b)


def joint_data(tid: str, path=None, cache_dir=None, geo=None, h=None) -> dict:
    """Per slice: joint (shrunk) and joint_raw radii, spread s, sector count; cached per tree."""
    f = Path(dataversion.resolve(cache_dir, "stem")) / f"{tid}_joint{VERSION}_g{geometry.VERSION}.npz"
    if not f.exists():
        if path is None or geo is None or h is None:
            raise FileNotFoundError(f"no cached joint radii for tree {tid}")
        x, y, z = io.load_cloud(path)
        jr = joint_radii(x, y, z, geo)
        rs, clean, _ = shrink(geo["z"], jr["r"], jr["s"], jr["n_sec"], h)
        io.savez_atomic(f, joint=rs, joint_raw=jr["r"], s=jr["s"], n_sec=jr["n_sec"],
                        clean=clean.astype(np.int8))
    with np.load(f, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}
