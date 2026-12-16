"""Whorl decoders for sources where the detector evidence is weak (the airborne source).

smart comb: a blind comb whose start comes from the tree height and whose spacing is a linear
function of relative height. Fitted on training trees only.
comb: a blind comb at twice the match tolerance (0.10 m) from the start line on tree height plus a
tuned offset. Against labels with mean gap g a comb of spacing s has F1 about 2 min(s, 2 tol) / (g + s)
inside the labelled span, highest at s = 2 tol (scripts/no_comb.py).
dp_decode: dynamic programming over whorl sequences. Each chosen height earns w * (score - theta)
and each gap earns beta * log prior(gap), with the prior taken from training label gaps. With beta
at 0 it packs whorls at the minimum gap wherever the score is above theta (a comb locked to the
evidence); with w at 0 it is a comb at the most common gap.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from pcw import scoring

DZ = 0.01
GMIN, GMAX = 0.10, 1.50


def fit_start(heights, lowest) -> tuple:
    """Least squares line lowest label = a + b * tree height. Returns (a, b)."""
    h, lo = np.asarray(heights, float), np.asarray(lowest, float)
    if len(h) < 3 or np.ptp(h) < 1e-6:
        return float(np.median(lo)) if len(lo) else 0.0, 0.0
    b, a = np.polyfit(h, lo, 1)
    return float(a), float(b)


def start_height(ab: tuple, h: float) -> float:
    return float(np.clip(ab[0] + ab[1] * h, 0.0, h))


def smart_comb(h: float, start: float, g0: float, g1: float, gmin: float = GMIN) -> np.ndarray:
    """Whorls from start to the top with gap g0 + g1 * (relative height)."""
    out, z = [], start
    while z <= h and len(out) < 1000:
        out.append(z)
        z += max(gmin, g0 + g1 * z / h)
    return np.array(out)


OFFSETS = (-0.4, -0.2, 0.0, 0.2)
G0S = (0.10, 0.11, 0.12, 0.14, 0.17, 0.20, 0.30, 0.45)
G1S = (-0.10, -0.05, 0.0, 0.05, 0.10)


def tune_smart_comb(heights, labels_list, ab: tuple) -> dict:
    """Start offset, base gap and gap slope that maximise the mean official F1 on these trees."""
    best = {"f1": -1.0, "offset": 0.0, "g0": 0.11, "g1": 0.0}
    for off in OFFSETS:
        for g0 in G0S:
            for g1 in G1S:
                f = float(np.mean([scoring.tree_f1(
                    smart_comb(h, max(0.0, start_height(ab, h) + off), g0, g1), lab)
                    for h, lab in zip(heights, labels_list)]))
                if f > best["f1"]:
                    best = {"f1": f, "offset": off, "g0": g0, "g1": g1}
    return best


COMB_SPACING = 2 * scoring.TOL
COMB_OFFSETS = np.round(np.arange(-1.0, 1.0001, 0.05), 4)


def comb_at(h: float, start: float, spacing: float = COMB_SPACING) -> np.ndarray:
    """Evenly spaced whorls from max(start, 0) to the tree top."""
    return scoring.comb(h, max(0.0, start), spacing)


def tune_comb_offset(heights, labels_list, ab: tuple, spacing: float = COMB_SPACING) -> dict:
    """Offset to the start line that maximises the mean official F1 of the comb on these trees."""
    best = {"f1": -1.0, "offset": 0.0, "spacing": float(spacing)}
    for off in COMB_OFFSETS:
        f = float(np.mean([scoring.tree_f1(comb_at(h, start_height(ab, h) + off, spacing), lab)
                           for h, lab in zip(heights, labels_list)]))
        if f > best["f1"]:
            best = {"f1": f, "offset": float(off), "spacing": float(spacing)}
    return best


CM_SPACINGS = (0.10, 0.11, 0.12)  # whole centimetre spacings of comb_cm


def comb_cm(h: float, start: float, spacing: float) -> np.ndarray:
    """Teeth on whole centimetres: the start rounded to a centimetre (not below 0), then every
    spacing (a whole number of centimetres) up to the tree top. Labels of the airborne source are
    in whole centimetres, so such teeth sit exactly 5 cm from the labels at their edges, which the
    scorer counts (pcw.scoring.within)."""
    k = round(spacing * 100)
    if abs(spacing * 100 - k) > 1e-6 or k < 1:
        raise ValueError(f"comb_cm needs a whole centimetre spacing, got {spacing}")
    c0 = max(0, round(start * 100))
    c1 = int(np.floor(h * 100 + 1e-6))
    return np.arange(c0, c1 + 1, k) / 100.0


def tune_comb_cm(heights, labels_list, ab: tuple, spacings=CM_SPACINGS) -> dict:
    """Offset to the start line (grid COMB_OFFSETS) and spacing (whole centimetres) that maximise
    the mean official F1 of comb_cm on these trees. Ties keep the first (spacing, then offset)."""
    best = {"f1": -1.0, "offset": 0.0, "spacing": float(spacings[0])}
    for s in spacings:
        for off in COMB_OFFSETS:
            f = float(np.mean([scoring.tree_f1(comb_cm(h, start_height(ab, h) + off, s), lab)
                               for h, lab in zip(heights, labels_list)]))
            if f > best["f1"]:
                best = {"f1": f, "offset": float(off), "spacing": float(s)}
    return best


def gap_log_prior(labels_list, gmin: float = GMIN, gmax: float = GMAX, smooth: float = 0.03):
    """Log prior of the gap between consecutive whorls on a 1 cm grid from gmin to gmax,
    scaled so the most common gap has log prior 0."""
    edges = np.arange(round(gmin / DZ), round(gmax / DZ) + 2) * DZ - DZ / 2
    gaps = np.concatenate([np.diff(np.sort(np.asarray(z, float))) for z in labels_list
                           if len(z) > 1] or [np.empty(0)])
    hist, _ = np.histogram(np.clip(gaps, gmin, gmax), bins=edges)
    p = gaussian_filter1d(hist.astype(float), smooth / DZ) + 1e-3 * max(hist.sum(), 1) / len(hist)
    lp = np.log(p / p.sum())
    return lp - lp.max()


def dp_decode(score, start_idx: int, logp, w: float, theta: float, beta: float,
              gmin: float = GMIN, first_window: float = 0.75) -> np.ndarray:
    """Indices of the whorl sequence with the highest total of w * (score - theta) per whorl
    and beta * logp(gap) per gap. The first whorl lies within first_window above start_idx
    and the last within the largest gap of the top."""
    s = np.asarray(score, float)
    n = len(s)
    imin = round(gmin / DZ)
    imax = imin + len(logp) - 1
    trans = beta * np.asarray(logp, float)[::-1]  # for predecessors j-imax .. j-imin
    r = w * (s - theta)
    best = np.full(n, -np.inf)
    prev = np.full(n, -1)
    start_idx = int(np.clip(start_idx, 0, n - 1))
    fw = round(first_window / DZ)
    for j in range(start_idx, n):
        b, p = (0.0, -1) if j < start_idx + fw else (-np.inf, -1)
        hi = j - imin
        if hi >= start_idx:
            lo = max(start_idx, j - imax)
            seg = best[lo:hi + 1] + trans[len(trans) - (hi - lo + 1):]
            k = int(np.argmax(seg))
            if seg[k] > b:
                b, p = float(seg[k]), lo + k
        if b > -np.inf:
            best[j], prev[j] = r[j] + b, p
    tail = max(start_idx, n - imax)
    if not np.isfinite(best[tail:]).any():
        return np.empty(0, int)
    j = tail + int(np.argmax(best[tail:]))
    out = []
    while j >= 0:
        out.append(j)
        j = prev[j]
    return np.array(out[::-1], int)


DP_GRID = [(w, th, be) for w in (1.0, 3.0) for th in (0.0, 0.05, 0.1, 0.2, 0.3)
           for be in (0.0, 0.1, 0.3, 1.0)]


def tune_dp(scores, heights, labels_list, ab: tuple, logp, grid=DP_GRID,
            start_margin: float = 0.3) -> dict:
    """Weight, threshold and prior strength that maximise the mean official F1 on these trees."""
    best = {"f1": -1.0, "w": 1.0, "theta": 0.1, "beta": 0.3}
    for w, th, be in grid:
        f1s = []
        for s, h, lab in zip(scores, heights, labels_list):
            st = round(max(0.0, start_height(ab, h) - start_margin) / DZ)
            idx = dp_decode(s, st, logp, w, th, be)
            f1s.append(scoring.tree_f1((idx + 0.5) * DZ, lab))
        f = float(np.mean(f1s))
        if f > best["f1"]:
            best = {"f1": f, "w": w, "theta": th, "beta": be}
    return best


# ---------------------------------------------------------------- structured decoding (TLS sources)
CHAIN_GMIN, CHAIN_GMAX = 0.06, 2.00
TAUS = (0.25, 0.35, 0.45, 0.55)  # probability at which a perfectly spaced whorl breaks even
BETAS = (0.0, 0.3, 0.6, 1.0, 1.5)  # weight of the gap prior
EF_GAPS = (0.06, 0.08, 0.10, 0.12, 0.15)
KAPPAS = (0.8, 1.0, 1.25)
TUNE_TOLS = (0.025, 0.05, 0.1)


def mean_f1(z, labels, tols=TUNE_TOLS) -> float:
    """Mean official F1 of one tree over several tolerances."""
    return float(np.mean([scoring.tree_f1(z, labels, t) for t in tols]))


def local_maxima(score) -> np.ndarray:
    s = np.asarray(score, float)
    return np.flatnonzero((s >= np.r_[-np.inf, s[:-1]]) & (s > np.r_[s[1:], -np.inf]))


def nms(score, gap: float, cand=None) -> np.ndarray:
    """Local maxima taken greedily by score, at least gap apart, in descending score order."""
    score = np.asarray(score, float)
    cand = local_maxima(score) if cand is None else np.asarray(cand, int)
    order = cand[np.argsort(-score[cand], kind="stable")]
    k = int(np.ceil(gap / DZ - 1e-9))
    blocked = np.zeros(len(score) + 2 * k + 1, bool)
    taken = []
    for i in order:
        if not blocked[i + k]:
            taken.append(i)
            blocked[i + 1: i + 2 * k] = True
    return np.array(taken, int)


def greedy_hits(z, labels, tol: float = scoring.TOL) -> np.ndarray:
    """1 for each position (in the given order) that takes a free label within tol, else 0."""
    lab = np.asarray(labels, float)
    free = np.ones(len(lab), bool)
    out = np.zeros(len(z))
    for k, x in enumerate(z):
        d = np.where(free, np.abs(lab - x), np.inf)
        if len(d) and scoring.within(d.min(), tol):
            free[int(np.argmin(d))] = False
            out[k] = 1.0
    return out


def fit_calibration(scores, labels_list, tol: float = scoring.TOL, gap: float = CHAIN_GMIN):
    """Isotonic map from a peak's score to the probability that it matches a label.

    Peaks are the local maxima of each training tree's out of sample score at least gap apart,
    taken in descending score order; a peak is a hit when it takes a free label within tol.
    Peaks above the top label plus tol are left out (the scorer ignores them)."""
    from sklearn.isotonic import IsotonicRegression
    xs, ys = [], []
    for s, lab in zip(scores, labels_list):
        lab = np.asarray(lab, float)
        if len(lab) == 0:
            continue
        idx = nms(s, gap)
        z = (idx + 0.5) * DZ
        keep = scoring.within(z - lab.max(), tol)
        xs.append(np.asarray(s, float)[idx[keep]])
        ys.append(greedy_hits(z[keep], lab, tol))
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    return iso.fit(np.concatenate(xs), np.concatenate(ys))


def calibrated(iso, score) -> np.ndarray:
    """Calibrated probability per index. Isotonic maps are flat in places, so a small share of
    the raw score is added to keep the maxima of the curve where the score has them."""
    s = np.asarray(score, float)
    return np.clip(iso.predict(s) + 1e-3 * s, 0.0, 1.0)


class GapPrior:
    """log P(gap | band of relative height, band of the previous gap) on a 1 cm grid from gmin to
    gmax, from training label gaps. Each row is scaled so that its most likely gap has log prior 0.

    table[u band, previous gap band, gap]; the last previous gap band means no previous gap (the
    whorl after the first one) and holds the distribution of its height band. Rows with few gaps
    are shrunk toward the distribution of all gaps."""

    def __init__(self, cond_u: bool = True, cond_prev: bool = True, u_edges=(0.45, 0.7),
                 n_prev: int = 4, gmin: float = CHAIN_GMIN, gmax: float = CHAIN_GMAX,
                 smooth: float = 0.02, shrink: float = 50.0):
        self.cond_u, self.cond_prev = cond_u, cond_prev
        self.u_edges = np.asarray(u_edges if cond_u else (), float)
        self.n_prev_asked, self.smooth, self.shrink = n_prev, smooth, shrink
        self.imin = round(gmin / DZ)
        self.n_gap = round(gmax / DZ) - self.imin + 1

    @classmethod
    def from_table(cls, table, imin: int, prev_edges=(), u_edges=()):
        """A prior from a ready table (for tests): table[u band, previous band + 1, gap]."""
        p = cls.__new__(cls)
        p.table = np.asarray(table, float)
        p.imin, p.n_gap = imin, p.table.shape[2]
        p.u_edges = np.asarray(u_edges, float)
        p.prev_edges = np.asarray(prev_edges, int)
        p.gap_bin = np.searchsorted(p.prev_edges, np.arange(p.n_gap), side="right")
        return p

    @property
    def n_prev(self) -> int:
        return self.table.shape[1] - 1

    def u_bin(self, u):
        return np.searchsorted(self.u_edges, np.asarray(u, float))

    def _dist(self, k):
        hist = np.bincount(k, minlength=self.n_gap).astype(float)
        return gaussian_filter1d(hist, self.smooth / DZ, mode="constant")

    def fit(self, labels_list, heights):
        ks, us, prevs = [], [], []
        for z, h in zip(labels_list, heights):
            z = np.sort(np.asarray(z, float))
            if len(z) < 2:
                continue
            k = np.clip(np.rint(np.diff(z) / DZ).astype(int) - self.imin, 0, self.n_gap - 1)
            ks.append(k)
            us.append(z[1:] / h)
            prevs.append(np.r_[-1, k[:-1]])
        k, u, prev = np.concatenate(ks), np.concatenate(us), np.concatenate(prevs)
        if self.cond_prev and (prev >= 0).sum() >= 4 * self.n_prev_asked:
            qs = np.arange(1, self.n_prev_asked) / self.n_prev_asked
            self.prev_edges = np.unique(np.rint(np.quantile(prev[prev >= 0], qs)).astype(int))
        else:
            self.prev_edges = np.empty(0, int)
        self.gap_bin = np.searchsorted(self.prev_edges, np.arange(self.n_gap), side="right")
        n_prev = len(self.prev_edges) + 1
        ub = self.u_bin(u)
        pb = np.where(prev < 0, n_prev, np.searchsorted(self.prev_edges, prev, side="right"))
        base = self._dist(k) + 1e-3 * len(k) / self.n_gap
        base /= base.sum()
        self.table = np.zeros((len(self.u_edges) + 1, n_prev + 1, self.n_gap))
        for a in range(self.table.shape[0]):
            for b in range(n_prev + 1):
                sel = (ub == a) if b == n_prev else (ub == a) & (pb == b)
                d = self._dist(k[sel])
                lp = np.log((d + self.shrink * base) / (d.sum() + self.shrink))
                self.table[a, b] = lp - lp.max()
        return self


def _chain_setup(emit, prior: GapPrior, height: float, beta: float):
    n = len(emit)
    tt = (beta * prior.table).transpose(0, 2, 1)  # [u band, gap, previous band]
    ub = prior.u_bin((np.arange(n) + 0.5) * DZ / height)
    gaps = prior.imin + np.arange(prior.n_gap)
    edges = np.r_[0, np.flatnonzero(np.diff(prior.gap_bin)) + 1, prior.n_gap]
    return n, tt, ub, gaps, edges


def chain_decode(emit, prior: GapPrior, height: float, beta: float) -> np.ndarray:
    """Indices of the whorl sequence with the highest total of emit per whorl plus beta times the
    log gap prior per gap (Viterbi). The state of a whorl is the band of the gap that led to it,
    so the prior of the next gap can depend on it. The sequence may start and end anywhere; an
    empty sequence scores 0."""
    emit = np.asarray(emit, float)
    n, tt, ub, gaps, edges = _chain_setup(emit, prior, height, beta)
    if n == 0:
        return np.empty(0, int)
    p1, pad = prior.n_prev + 1, int(gaps[-1])
    best = np.full((n + pad, p1), -np.inf)
    back_g = np.full((n, p1), -1, np.int32)
    back_b = np.zeros((n, p1), np.int8)
    for i0 in range(0, n, prior.imin):  # whorls of one block cannot follow each other
        blk = np.arange(i0, min(i0 + prior.imin, n))
        rows = np.arange(len(blk))
        cand = best[blk[:, None] + pad - gaps[None, :]] + tt[ub[blk]]  # block, gap, previous band
        v, arg_b = cand.max(axis=2), cand.argmax(axis=2)
        for b in range(p1 - 1):
            lo, hi = edges[b], edges[b + 1]
            k = v[:, lo:hi].argmax(axis=1) + lo
            best[blk + pad, b] = emit[blk] + v[rows, k]
            back_g[blk, b], back_b[blk, b] = k, arg_b[rows, k]
        best[blk + pad, p1 - 1] = emit[blk]  # a first whorl
    i, b = np.unravel_index(int(np.argmax(best[pad:])), (n, p1))
    if best[pad + i, b] <= 0:
        return np.empty(0, int)
    out = []
    while True:
        out.append(i)
        g = back_g[i, b]
        if b == p1 - 1 or g < 0:
            break
        i, b = i - int(gaps[g]), int(back_b[i, b])
    return np.array(out[::-1], int)


def chain_marginals(emit, prior: GapPrior, height: float, beta: float) -> np.ndarray:
    """Posterior probability of a whorl at each index under the same chain model as chain_decode
    (sum over all sequences, each weighted by the exponential of its total)."""
    from scipy.special import logsumexp
    emit = np.asarray(emit, float)
    n, tt, ub, gaps, edges = _chain_setup(emit, prior, height, beta)
    if n == 0:
        return np.empty(0)
    p1, pad = prior.n_prev + 1, int(gaps[-1])
    alpha = np.full((n + pad, p1), -np.inf)
    for i0 in range(0, n, prior.imin):
        blk = np.arange(i0, min(i0 + prior.imin, n))
        v = logsumexp(alpha[blk[:, None] + pad - gaps[None, :]] + tt[ub[blk]], axis=2)
        for b in range(p1 - 1):
            alpha[blk + pad, b] = emit[blk] + logsumexp(v[:, edges[b]:edges[b + 1]], axis=1)
        alpha[blk + pad, p1 - 1] = emit[blk]
    alpha = alpha[pad:]
    emit_p = np.r_[emit, np.full(pad, -np.inf)]
    ub_p = np.r_[ub, np.zeros(pad, int)]
    bwd = np.zeros((n + pad, p1))
    g_idx = np.arange(prior.n_gap)
    for i0 in range(((n - 1) // prior.imin) * prior.imin, -1, -prior.imin):
        blk = np.arange(i0, min(i0 + prior.imin, n))
        nxt = blk[:, None] + gaps[None, :]
        val = emit_p[nxt] + bwd[nxt, prior.gap_bin[None, :]]
        term = tt[ub_p[nxt], g_idx[None, :]] + val[:, :, None]
        bwd[blk] = np.logaddexp(0.0, logsumexp(term, axis=1))
    log_z = np.logaddexp(0.0, logsumexp(alpha))
    return np.exp(logsumexp(alpha + bwd[:n], axis=1) - log_z)


def chain_emission(prob, tau: float) -> np.ndarray:
    """Log odds of the calibrated probability against the break even probability tau."""
    p = np.clip(np.asarray(prob, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)) - np.log(tau / (1 - tau))


def tune_chain(probs, heights, labels_list, prior: GapPrior, taus=TAUS, betas=BETAS,
               tols=TUNE_TOLS) -> dict:
    """Break even probability and prior weight that maximise the mean official F1 of these trees
    over the tolerances."""
    priors = prior if isinstance(prior, (list, tuple)) else [prior] * len(probs)  # or one per tree
    best = {"f1": -1.0, "tau": 0.4, "beta": 0.0}
    for tau in taus:
        emits = [chain_emission(p, tau) for p in probs]
        for beta in betas:
            f = float(np.mean([mean_f1((chain_decode(e, pr, h, beta) + 0.5) * DZ, lab, tols)
                               for e, pr, h, lab in zip(emits, priors, heights, labels_list)]))
            if f > best["f1"]:
                best = {"f1": f, "tau": tau, "beta": beta}
    return best


def top_weights(heights, labels_list, tol: float = scoring.TOL) -> np.ndarray:
    """Sorted distances from the tree top down to the highest scored height (top label plus tol)
    of the training trees. See counted_weight."""
    return np.sort([h - (np.max(lab) + tol) for h, lab in zip(heights, labels_list) if len(lab)])


def counted_weight(z, height: float, tops) -> np.ndarray:
    """Probability that a prediction at height z is scored (not above the top label plus tol):
    the share of training trees whose scored range reaches that close to the top."""
    if len(tops) == 0:
        return np.ones(len(np.atleast_1d(z)))
    d = height - np.atleast_1d(np.asarray(z, float))
    return np.searchsorted(tops, d + 1e-9, side="right") / len(tops)


def expected_f1_select(prob, n_hat: float, gap: float, weight=None, kappa: float = 1.0,
                       cand=None) -> np.ndarray:
    """Indices of the whorl set with the highest expected F1, 2 E[TP] / (E[scored] + kappa n_hat).

    prob: per index probability that a whorl there matches a label; weight: probability that it
    is scored at all. Candidates are the local maxima of prob at least gap apart; they are added
    in descending order of prob while the expected F1 rises (the best prefix is taken)."""
    prob = np.asarray(prob, float)
    idx = nms(prob, gap, cand)
    idx = idx[prob[idx] > 0]
    if len(idx) == 0:
        return idx
    w = np.ones(len(idx)) if weight is None else np.asarray(weight, float)[idx]
    f = 2 * np.cumsum(w * prob[idx]) / (np.cumsum(w) + kappa * max(n_hat, 1e-9))
    return np.sort(idx[: int(np.argmax(f)) + 1])


class ExpectedF1:
    """Expected F1 decoding of one source: label count model, scored weights, spacing and kappa.

    fit takes per tree probability curves (calibrated scores, or chain marginals mapped to
    probabilities) of the training trees. The expected label count of a tree is a line in the sum
    of its candidate probabilities, fitted on the training trees."""

    def __init__(self, gaps=EF_GAPS, kappas=KAPPAS, tols=TUNE_TOLS):
        self.gaps, self.kappas, self.tols = gaps, kappas, tols

    def _mass(self, prob, height):
        idx = nms(prob, CHAIN_GMIN)
        w = counted_weight((idx + 0.5) * DZ, height, self.tops)
        return float((w * np.asarray(prob, float)[idx]).sum())

    def n_hat(self, prob, height) -> float:
        return max(1.0, self.c0 + self.c1 * self._mass(prob, height))

    def fit(self, probs, heights, labels_list):
        self.tops = top_weights(heights, labels_list)
        x = np.array([self._mass(p, h) for p, h in zip(probs, heights)])
        y = np.array([len(lab) for lab in labels_list], float)
        if len(x) >= 3 and np.ptp(x) > 1e-9:
            self.c1, self.c0 = (float(v) for v in np.polyfit(x, y, 1))
        else:
            self.c0, self.c1 = float(np.mean(y)) if len(y) else 1.0, 0.0
        nh = [self.n_hat(p, h) for p, h in zip(probs, heights)]
        best = (-1.0, self.gaps[0], 1.0)
        for gap in self.gaps:
            for kappa in self.kappas:
                f = float(np.mean([mean_f1((self._pick(p, h, n, gap, kappa) + 0.5) * DZ, lab,
                                           self.tols)
                                   for p, h, n, lab in zip(probs, heights, nh, labels_list)]))
                if f > best[0]:
                    best = (f, gap, kappa)
        self.f1_inner, self.gap, self.kappa = best
        return self

    def _pick(self, prob, height, n_hat, gap, kappa):
        w = counted_weight((np.arange(len(prob)) + 0.5) * DZ, height, self.tops)
        return expected_f1_select(prob, n_hat, gap, w, kappa)

    def decode(self, prob, height: float) -> np.ndarray:
        return self._pick(prob, height, self.n_hat(prob, height), self.gap, self.kappa)


def window_mass(marg, half: int = 5, smooth: float = 1.5) -> np.ndarray:
    """Posterior mass within half bins of each index, on a lightly smoothed curve so that the mass
    of one whorl has a single maximum."""
    m = np.asarray(marg, float)
    c = np.r_[0.0, np.cumsum(m)]
    i = np.arange(len(m))
    mass = c[np.minimum(i + half + 1, len(m))] - c[np.maximum(i - half, 0)]
    return gaussian_filter1d(mass, smooth, mode="nearest")
