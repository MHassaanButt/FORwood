"""Gap aware clean up of picked whorl peaks.

Whorls are roughly periodic along the stem. After the peaks are picked, the local spacing m(z) is the
median gap between picked peaks whose gap midpoints lie within WIN of z (the median of all gaps
when fewer than three lie there). Then
  suppress: while two neighbouring peaks are closer than rmin * m, the weaker one is dropped (the
            closest such pair first; rmin 0 is off);
  fill:     while a gap is wider than rfill * m, the strongest local maximum of the score inside it,
            at least FILL_MARGIN * m from both ends and with a score of at least tlow, is added (the
            widest gap first; rfill 0 is off).
The rule follows decode_gap.py of a public FOR-wood repository (MIT licence), reimplemented
on peak indices of the whorl score. Its settings are tuned per source in folds (WhorlModel gap_rule).
"""
from __future__ import annotations

import itertools

import numpy as np

DZ = 0.01
WIN = 1.5  # m, half width of the window of the local spacing
FILL_MARGIN = 0.35
FILL_ORDER = 2  # bins either side a fill candidate must exceed
MAX_FILL = 200
RMIN = (0.0, 0.4, 0.5, 0.6)
RFILL = (0.0, 1.6, 1.8, 2.1)
TLOW = (0.03, 0.06, 0.1)
OFF = (0.0, 0.0, TLOW[0])
RULE_GRID = [r for r in itertools.product(RMIN, RFILL, TLOW) if r[1] > 0 or r[2] == TLOW[0]]


def local_spacing(z: np.ndarray, at: np.ndarray, win: float = WIN) -> np.ndarray:
    """Median gap of the sorted positions z around each height of at."""
    g = np.diff(z)
    if len(g) == 0:
        return np.full(len(at), 0.3)
    mid = 0.5 * (z[1:] + z[:-1])
    near = np.abs(mid[None, :] - np.asarray(at, float)[:, None]) <= win
    out = np.full(len(at), float(np.median(g)))
    for i in np.flatnonzero(near.sum(axis=1) >= 3):
        out[i] = float(np.median(g[near[i]]))
    return out


def fill_candidates(score, tlow: float, order: int = FILL_ORDER) -> np.ndarray:
    """Indices strictly above their order neighbours on each side, with score at least tlow."""
    s = np.asarray(score, float)
    n = len(s)
    ok = s >= tlow
    for k in range(1, order + 1):
        left = np.r_[np.full(k, -np.inf), s[:-k]] if n > k else np.full(n, -np.inf)
        right = np.r_[s[k:], np.full(k, -np.inf)] if n > k else np.full(n, -np.inf)
        ok &= (s > left) & (s > right)
    return np.flatnonzero(ok)


def apply(score, idx, rmin: float, rfill: float, tlow: float) -> np.ndarray:
    """The picked peak indices after suppression and fill, sorted."""
    s = np.asarray(score, float)
    idx = np.sort(np.asarray(idx, int))
    if len(idx) < 3 or (rmin == 0 and rfill == 0):
        return idx
    if rmin > 0:
        while len(idx) >= 3:
            z = (idx + 0.5) * DZ
            g = np.diff(z)
            m = local_spacing(z, 0.5 * (z[1:] + z[:-1]))
            bad = np.flatnonzero(g < rmin * m)
            if len(bad) == 0:
                break
            i = bad[np.argmin(g[bad])]
            idx = np.delete(idx, i if s[idx[i]] < s[idx[i + 1]] else i + 1)
    if rfill > 0 and len(idx) >= 3:
        cand = fill_candidates(s, tlow)
        cz = (cand + 0.5) * DZ
        for _ in range(MAX_FILL):
            z = (idx + 0.5) * DZ
            g = np.diff(z)
            m = local_spacing(z, 0.5 * (z[1:] + z[:-1]))
            added = False
            for i in np.argsort(-g, kind="stable"):
                if g[i] <= rfill * m[i]:
                    break
                inside = (cz > z[i] + FILL_MARGIN * m[i]) & (cz < z[i + 1] - FILL_MARGIN * m[i])
                if inside.any():
                    k = cand[inside][np.argmax(s[cand[inside]])]
                    idx = np.sort(np.append(idx, k))
                    added = True
                    break
            if not added:
                break
    return idx
