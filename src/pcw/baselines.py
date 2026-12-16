"""Trivial predictors. Stem: per source median D over height by relative height.
Whorls: evenly spaced at the per source median gap between the median lowest and highest
relative heights."""
import warnings

import numpy as np

from pcw import scoring

U = np.linspace(0.0, 1.0, 101)  # relative heights


class TrivialBaseline:
    """fit(trees, stem, branch) then predict(source, height) -> whorl_z, stem_z, stem_d."""

    def fit(self, trees, stem, branch):
        h = trees.set_index("TreeID")["height"]
        self.curve, self.lo, self.hi, self.gap = {}, {}, {}, {}
        for s in sorted(trees["source"].unique()):
            ids = list(trees.loc[trees.source == s, "TreeID"])
            curves, lows, highs, gaps = [], [], [], []
            for t in ids:
                st = stem[stem.TreeID == t]
                u, ratio = st["Z"].to_numpy() / h[t], st["D"].to_numpy() / h[t]
                curves.append(np.interp(U, u, ratio, left=np.nan, right=np.nan))
                z = np.sort(branch.loc[branch.TreeID == t, "Z"].to_numpy())
                lows.append(z[0] / h[t])
                highs.append(z[-1] / h[t])
                gaps.extend(np.diff(z))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # heights with no label at all
                c = np.nanmedian(np.vstack(curves), axis=0)
            ok = ~np.isnan(c)
            self.curve[s] = np.interp(U, U[ok], c[ok])
            self.lo[s], self.hi[s] = float(np.median(lows)), float(np.median(highs))
            self.gap[s] = float(np.median(gaps))
        return self

    def predict(self, source: str, height: float, tree_id=None):
        z = np.arange(self.lo[source] * height, self.hi[source] * height + 1e-9, self.gap[source])
        if len(z) == 0:
            z = np.array([self.lo[source] * height])
        sz = scoring.dense_grid(height)
        sd = height * np.interp(sz / height, U, self.curve[source])
        return z, sz, sd
