"""CPU gates on saved fold models: decoding and blend variants without refitting detectors or nets.

A fold model fitted by scripts/fold_runs.py --save_folds is saved without its detectors and nets,
with the components (LightGBM score, span probability, net heat and offset) of its held out trees and
the inner out of fold components of its training trees. Loaded back, the model serves the saved
components, so predict_whorls, the tuning, the tree shift and the localisation run as in the fit. A
variant changes the settings (a fixed net weight, the gap rule, the spacing) and is tuned on the
inner components of the fold's training trees only.
"""
from __future__ import annotations

import copy

# pickle reads only the fold files save_fold writes to the owner only cache
import pickle  # nosec B403
from pathlib import Path

import numpy as np

FOLDS = Path("cache/tmp/folds")


def save_fold(path, m, te, repeat: int, fold: int, plain_views=None, mirror: bool = False) -> None:
    """Pickle fold model m (detectors and nets left out) with the components of the held out trees
    te and, for net sources, the plain heat of every seed (and its mirror heat when the mirror views
    are installed). plain_views: the SeqNet.cached_views without the mirror views."""
    from pcw import seqmodel, tta
    rows = list(range(0, 2 * seqmodel.N_VIEWS, 2))  # the unrotated row of every axis view
    test, extra = {}, {}
    for t, s in zip(te.TreeID, te.source):
        test[t] = m._components(m.models, t, s)
        ns = m.models.get("cnn")
        if ns is None or plain_views is None or s == "NO" or not hasattr(ns, "base"):
            continue
        nets = ns.ft.get(s, ns.base)
        plain = np.stack([plain_views(n, t, s)[0][rows].mean(axis=0) for n in nets])
        e = {"plain": plain.astype(np.float32)}
        if mirror:
            e["mirror"] = np.stack([tta.mirror_views(n, t, s)[0].mean(axis=0)
                                    for n in nets]).astype(np.float32)
            if not np.allclose(((plain + e["mirror"]) / 2).mean(axis=0), test[t]["cnn"],
                               atol=1e-5):
                raise RuntimeError(f"plain and mirror heat of {t} do not give its net heat")
        extra[t] = e
    keep = m.models, m._feat, m._span_feat
    m.models, m._feat, m._span_feat = {}, {}, {}
    try:
        blob = pickle.dumps({"model": m, "test": test, "extra": extra, "repeat": int(repeat),
                             "fold": int(fold), "test_ids": list(te.TreeID),
                             "test_src": list(te.source), "test_h": [float(h) for h in te.height]})
    finally:
        m.models, m._feat, m._span_feat = keep
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(blob)
    tmp.chmod(0o600)
    tmp.replace(path)


def frozen(m, test: dict):
    """m serving the saved held out components (any other tree raises)."""
    def components(models, tid, source):
        if tid not in test:
            raise KeyError(f"no saved components for tree {tid}")
        return test[tid]
    m.models = {}
    m._components = components
    return m


def load_fold(path) -> dict:
    st = pickle.loads(Path(path).read_bytes())  # nosec B301
    st["model"] = frozen(st["model"], st["test"])
    return st


def variant(m):
    """A copy of a frozen fold model whose settings can be changed without touching m."""
    v = copy.copy(m)
    v.params_by_source = copy.deepcopy(m.params_by_source)
    v.rule_by_source = dict(getattr(m, "rule_by_source", {}))
    v.fixed_w = dict(getattr(m, "fixed_w", {}))
    v.gap_rule = list(getattr(m, "gap_rule", []))
    v.tune_weights = dict(getattr(m, "tune_weights", {}))
    v.power_sources = set(getattr(m, "power_sources", set()))
    v.fixed_thr = dict(getattr(m, "fixed_thr", {}))
    return v


def predict_rows(st: dict, m=None, sources=None) -> list:
    """(repeat, fold, TreeID, source, Z) of every whorl m (the fold's own model by default) predicts
    for the held out trees (only those of sources when given)."""
    m = st["model"] if m is None else m
    rows = []
    for t, s, h in zip(st["test_ids"], st["test_src"], st["test_h"]):
        if sources is not None and s not in sources:
            continue
        rows += [(st["repeat"], st["fold"], t, s, float(z)) for z in m.predict_whorls(s, h, t)]
    return rows


def with_fixed_w(st: dict, src: dict, branch, source: str, w: float):
    """Fold model with the net weight of source fixed at w; threshold, spacing and span exponent of
    that source retuned on its inner trees, then the tree shift and localisation refitted."""
    v = variant(st["model"])
    v.fixed_w = {**v.fixed_w, source: float(w)}
    sub = {t: c for t, c in v.inner_comps.items() if src[t] == source}
    v.params_by_source[source] = v._tune(sub, src, branch)[source]
    v.loc_model = v._fit_loc(src, branch)
    return v


def with_rule(st: dict, src: dict, branch, sources):
    """Fold model with the gap rule tuned for these sources on the inner components."""
    v = variant(st["model"])
    v.gap_rule = list(sources)
    v.rule_by_source = v._tune_rule(src, branch)
    return v


def with_gap(st: dict, source: str, gap: float):
    """Fold model with the spacing of source set to gap (the oracle runs, an upper bound)."""
    v = variant(st["model"])
    v.params_by_source[source] = {**v.params_by_source.get(source, v.params_by_source["all"]),
                                  "gap": float(gap)}
    return v


def height_weights(train_h, test_h, bw: float = 2.5) -> np.ndarray:
    """Label free weight of every training tree: the density of the test heights over the density of
    the training heights at its height (Gaussian kernels of width bw), scaled to mean 1."""
    train_h, test_h = np.asarray(train_h, float), np.asarray(test_h, float)

    def dens(x, pts):
        return np.exp(-0.5 * ((x[:, None] - pts[None, :]) / bw) ** 2).sum(axis=1) / len(pts)

    w = dens(train_h, test_h) / dens(train_h, train_h)
    return w / w.mean()


def with_height_weights(st: dict, src: dict, branch, weights: dict, power: bool = False,
                        source: str = "SE"):
    """Fold model whose settings of source (threshold, spacing, net weight and, with power, the
    span exponent) are retuned on the inner components with the training trees weighted by weights
    (tree -> weight), then the tree shift and localisation refitted."""
    v = variant(st["model"])
    v.tune_weights = dict(weights)
    v.power_sources = {source} if power else set()
    sub = {t: c for t, c in v.inner_comps.items() if src[t] == source}
    v.params_by_source[source] = v._tune(sub, src, branch)[source]
    v.loc_model = v._fit_loc(src, branch)
    return v


def with_fixed_thr(st: dict, src: dict, branch, source: str, thr: float):
    """Fold model with the threshold of source fixed at thr; spacing, net weight and span exponent of
    that source retuned on its inner trees, then the tree shift and localisation refitted."""
    v = variant(st["model"])
    v.fixed_thr = {**v.fixed_thr, source: float(thr)}
    sub = {t: c for t, c in v.inner_comps.items() if src[t] == source}
    v.params_by_source[source] = v._tune(sub, src, branch)[source]
    v.loc_model = v._fit_loc(src, branch)
    return v


def with_ensemble(st: dict, src: dict, branch, source: str, heat: dict, grid,
                  fixed_thr=None):
    """Fold model with the independent member's heat (pcw.ensemble.fold_heat of the fold: tr for
    the inner components, te for the held out ones) as component jk, and the blend weight of source
    chosen from grid on its inner trees with the threshold (fixed_thr when given), spacing, net weight
    and span exponent; then the tree shift and localisation refitted. grid (0,) gives the fold
    model's own settings; grid (1,) decodes their heat alone (times our span)."""
    from pcw import ensemble, whorl
    v = variant(st["model"])
    v.inner_comps = {t: {**c, whorl.ENS_NAME: ensemble.on_grid(heat["tr"][t], t, len(c["lgb"]))}
                     for t, c in v.inner_comps.items()}
    test = {t: {**c, whorl.ENS_NAME: ensemble.on_grid(heat["te"][t], t, len(c["lgb"]))}
            for t, c in st["test"].items()}
    v = frozen(v, test)
    v.ens_grid = tuple(float(x) for x in grid)
    if fixed_thr is not None:
        v.fixed_thr = {**v.fixed_thr, source: float(fixed_thr)}
    sub = {t: c for t, c in v.inner_comps.items() if src[t] == source}
    v.params_by_source[source] = v._tune(sub, src, branch)[source]
    v.loc_model = v._fit_loc(src, branch)
    return v


def top_teeth(z, height: float, step: float) -> np.ndarray:
    """Predictions z plus evenly spaced ones every step from the highest of them up to the tree top
    (the scorer ignores those more than 5 cm above the top label)."""
    z = np.sort(np.asarray(z, float))
    if len(z) == 0:
        return z
    return np.r_[z, np.arange(z[-1] + step, height + 1e-9, step)]
