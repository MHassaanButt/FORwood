"""Crown shell features of the airborne source (NO) for the tooth classifier (Task 42 part C).

A whorl puts a ring of branches into the crown; seen from above the crown is a shell whose layers
break where one whorl's branches end and the next begin. Per tree:
  axis    the crown axis of pcw.notooth (class 4 medians, interpolated)
  sectors SECTORS azimuth sectors around the axis; crown points are classes 5 and 6
  width   R(z, theta): the radial QUANT quantile of the crown points of a sector within HALF_WIN of
          the height (about 1 m), on ROW cm rows; a sector is well observed at a row when that window
          holds at least MIN_OBS points (R is nan otherwise)
  bands   the radial distance over the local width, rho = r / R(z, theta), in BANDS (inner, middle,
          outer shell); occupancy = crown point counts per row, sector and band
Tooth features (a tooth at c cm), per band:
  upper, lower  the top and the bottom of the occupied run nearest the tooth within -30 to +10 cm
          (cm above and below the tooth), median over the well observed sectors
  gap_above, gap_below  the empty run above and below that layer (cm, capped at GAP_CAP), median
  break_l the number of well observed sectors whose band is empty in the LAG_STEP cm bin l cm below
          the tooth (lags 0 to 40 cm), though the sector has crown points in that band within
          HALF_WIN; empty sectors (no points of the band within HALF_WIN) are counted apart (empty)
  n_obs   the number of well observed sectors at the tooth
and the mean and the spread (sd over sectors) of the width R at the tooth.
"""
from __future__ import annotations

import laspy
import numpy as np
import pandas as pd

from pcw import dataversion, io, notooth

VERSION = "1"
SECTORS = 12
ROW = 2  # cm
HALF_WIN = 0.5  # m: the width window is about 1 m
QUANT = 0.9
MIN_OBS = 10
BANDS = (0.0, 0.4, 0.75, 1.1)
N_B = len(BANDS) - 1
LAG_STEP = 4  # cm
BREAK_LAGS = np.arange(0, 41, LAG_STEP)  # cm below the tooth
LAYER_WIN = (-30, 10)  # cm around the tooth where the nearest occupied run is looked for
GAP_CAP = 40  # cm


def shell_profile(x, y, z, cls) -> dict:
    """Width, observation mask and banded occupancy of one cloud (arrays over its points)."""
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    cls = np.asarray(cls)
    rows_cm = int(np.ceil(z.max() * 100)) + 1
    ax, ay = notooth.crown_axis(x, y, z, cls, rows_cm)
    ci = np.clip((z * 100).astype(int), 0, rows_cm - 1)
    dx, dy = x - ax[ci], y - ay[ci]
    crown = (cls == 5) | (cls == 6)
    r = np.hypot(dx, dy)[crown]
    zc = z[crown]
    sec = np.clip(((np.arctan2(dy, dx)[crown] + np.pi) / (2 * np.pi) * SECTORS).astype(int), 0,
                  SECTORS - 1)
    n_rows = rows_cm // ROW + 1
    centre = (np.arange(n_rows) + 0.5) * ROW / 100.0
    width = np.full((n_rows, SECTORS), np.nan)
    nobs = np.zeros((n_rows, SECTORS), np.int32)
    for s in range(SECTORS):
        m = sec == s
        zs, rs = zc[m], r[m]
        o = np.argsort(zs)
        zs, rs = zs[o], rs[o]
        lo = np.searchsorted(zs, centre - HALF_WIN, side="left")
        hi = np.searchsorted(zs, centre + HALF_WIN, side="right")
        nobs[:, s] = hi - lo
        for i in np.flatnonzero(hi - lo >= MIN_OBS):
            width[i, s] = np.quantile(rs[lo[i]:hi[i]], QUANT)
    ri = np.clip((zc * 100).astype(int) // ROW, 0, n_rows - 1)
    rho = r / width[ri, sec]
    band = np.searchsorted(BANDS, rho, side="right") - 1
    ok = np.isfinite(rho) & (band >= 0) & (band < N_B)
    occ = np.zeros((n_rows, SECTORS, N_B), np.int32)
    np.add.at(occ, (ri[ok], sec[ok], band[ok]), 1)
    return {"width": width.astype(np.float32), "nobs": nobs, "occ": occ,
            "height": np.float64(z.max())}


def _file(tid: str, cache_dir=None):
    return dataversion.resolve(cache_dir, "noshell") / f"{tid}_s{VERSION}.npz"


def cache_profile(tid: str, path, cache_dir=None) -> bool:
    f = _file(tid, cache_dir)
    if f.exists():
        return False
    las = laspy.read(path)
    io.savez_atomic(f, compressed=True, **shell_profile(las.x, las.y, las.z, las.classification))
    return True


def load_profile(tid: str, cache_dir=None) -> dict:
    f = _file(tid, cache_dir)
    if not f.exists():
        raise FileNotFoundError(f"no cached shell profile for tree {tid}")
    with np.load(f, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def layer(occ_col, i: int, lo: int, hi: int) -> tuple:
    """The occupied run nearest row i among rows lo..hi of one column: (bottom, top) rows, or None.
    Ties in distance take the lower run (a whorl's branches droop below it)."""
    n = len(occ_col)
    lo, hi = max(lo, 0), min(hi, n - 1)
    if lo > hi:
        return None
    idx = np.flatnonzero(occ_col[lo:hi + 1]) + lo
    if not len(idx):
        return None
    j = int(idx[np.argmin(np.abs(idx - i) + 0.5 * (idx > i))])
    b = j
    while b - 1 >= 0 and occ_col[b - 1]:
        b -= 1
    t = j
    while t + 1 < n and occ_col[t + 1]:
        t += 1
    return b, t


def run_empty(occ_col, start: int, step: int, cap: int) -> int:
    """Empty rows from start moving by step (+1 up, -1 down), at most cap; the tree's end stops it."""
    k, i = 0, start
    while 0 <= i < len(occ_col) and not occ_col[i] and k < cap:
        k += 1
        i += step
    return k


def column_names() -> list:
    names = []
    for b in range(N_B):
        names += [f"sh_b{b}_{n}" for n in ("upper", "lower", "gap_above", "gap_below")]
        names += [f"sh_b{b}_break{lag}" for lag in BREAK_LAGS]
        names += [f"sh_b{b}_empty"]
    return names + ["sh_n_obs", "sh_width", "sh_width_sd"]


def tooth_features(prof: dict, teeth) -> pd.DataFrame:
    """Shell features of teeth (heights in m, whole centimetres) of one tree, one row per tooth."""
    occ = prof["occ"] > 0
    nobs, width = prof["nobs"], prof["width"].astype(float)
    n_rows = len(occ)
    half_rows = round(HALF_WIN * 100 / ROW)
    cap = GAP_CAP // ROW
    lag_rows = LAG_STEP // ROW
    out = []
    for z in np.asarray(teeth, float):
        c = round(z * 100)
        i = min(c // ROW, n_rows - 1)
        well = nobs[i] >= MIN_OBS
        rec = []
        for b in range(N_B):
            col_all = occ[:, :, b]
            ups, los, gas, gbs = [], [], [], []
            brk = np.zeros(len(BREAK_LAGS))
            empty = 0
            w0, w1 = max(i - half_rows, 0), min(i + half_rows, n_rows - 1)
            for s in range(SECTORS):
                col = col_all[:, s]
                if not col[w0:w1 + 1].any():
                    empty += 1
                    continue
                if not well[s]:
                    continue
                lay = layer(col, i, i + LAYER_WIN[0] // ROW, i + LAYER_WIN[1] // ROW)
                if lay is not None:
                    bot, top = lay
                    ups.append((top + 1) * ROW - c)
                    los.append(c - bot * ROW)
                    gas.append(run_empty(col, top + 1, 1, cap) * ROW)
                    gbs.append(run_empty(col, bot - 1, -1, cap) * ROW)
                for k, lag in enumerate(BREAK_LAGS):
                    hi = (c - lag) // ROW - 1
                    lo = hi - lag_rows + 1
                    if lo >= 0 and not col[lo:hi + 1].any():
                        brk[k] += 1
            med = [float(np.median(v)) if v else np.nan for v in (ups, los, gas, gbs)]
            rec += med + list(brk) + [empty]
        wr = width[i][np.isfinite(width[i])]
        rec += [int(well.sum()), float(wr.mean()) if len(wr) else np.nan,
                float(wr.std()) if len(wr) > 1 else np.nan]
        out.append(rec)
    return pd.DataFrame(np.array(out, float).reshape(len(out), -1), columns=column_names())
