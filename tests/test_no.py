import numpy as np
import pandas as pd
import pytest

from pcw import no


def _gaps_loop(z, p, thr):
    """The per tooth loop the vectorised gap features replaced."""
    n = len(z)
    conf = np.flatnonzero(p > thr)
    up, dn = np.full(n, 3.0), np.full(n, 3.0)
    for i in range(n):
        a = conf[conf > i]
        b = conf[conf < i]
        if len(a):
            up[i] = (z[a[0]] - z[i]) / no.GAP
        if len(b):
            dn[i] = (z[i] - z[b[-1]]) / no.GAP
    return up, dn


@pytest.mark.parametrize("thr", [0.0, 0.3, 0.7, 2.0])
def test_gap_features_equal_the_loop(thr):
    rng = np.random.default_rng(1)
    z = np.round(np.arange(0.8, 9.0, 0.11), 2)
    p = rng.random(len(z))
    f = no.context_features(z, p, thr, 10.0)
    up, dn = _gaps_loop(z, p, thr)
    assert np.array_equal(f.up_gap.to_numpy(), up) and np.array_equal(f.down_gap.to_numpy(), dn)


def test_context_features_see_the_neighbours():
    z = np.round(np.arange(1.0, 3.0, 0.11), 2)
    p = np.zeros(len(z))
    p[5] = 0.9
    f = no.context_features(z, p, 0.5, 10.0)
    assert f.p_p1[4] == 0.9 and f.p_m1[6] == 0.9 and np.isnan(f.p_m1[0])
    assert f["max_0.5"][5] == 0.0 and f["max_0.5"][4] == 0.9
    assert f.up_gap[4] == pytest.approx(0.11 / no.GAP) and f.down_gap[6] == pytest.approx(0.11 / no.GAP)
    assert f.up_gap[5] == 3.0 and f.down_gap[5] == 3.0  # a confident tooth does not see itself


def test_kept_teeth_scale_the_threshold():
    res = {"thr": 0.2, "te": {"a": (np.array([1.0, 1.1, 1.2]), np.array([0.1, 0.21, 0.3]))}}
    assert list(no.kept_teeth(res)["a"]) == [1.1, 1.2]
    assert list(no.kept_teeth(res, 1.1)["a"]) == [1.2]


def _fake_fold(n_trees=8, seed=0):
    from types import SimpleNamespace
    rng = np.random.default_rng(seed)
    ids = [f"plot{i % 4}_tree{i}" for i in range(n_trees)]
    teeth = {t: np.arange(100, 1000, 11) / 100.0 for t in ids}
    labs = {t: np.sort(rng.choice(teeth[t], 20, replace=False)) for t in ids}
    d = SimpleNamespace(hh={t: 10.0 for t in ids}, labs=labs, plot={t: t.split("_")[0] for t in ids})
    p = {t: rng.uniform(0, 1, len(teeth[t])) for t in ids}
    fs = {"teeth": teeth, "res": {"thr": 0.2}, "p_tr": {t: p[t] for t in ids[:6]},
          "p_te": {t: p[t] for t in ids[6:]}}
    return d, fs, ids[:6], ids[6:], labs


def test_second_stage_takes_extra_tooth_features_and_checks_their_rows():
    d, fs, ntr, nte, labs = _fake_fold()
    _, base_te = no.second_stage(d, fs, ntr, nte)
    # an extra column that marks the labelled teeth exactly: the held out scores must follow it
    extra = {t: pd.DataFrame({"hit": np.isin(fs["teeth"][t], labs[t]).astype(float)}) for t in ntr + nte}
    _, x_te = no.second_stage(d, fs, ntr, nte, extra)
    t = nte[0]
    y = np.isin(fs["teeth"][t], labs[t])
    assert x_te[t][y].min() > x_te[t][~y].max()
    assert not np.allclose(base_te[t], x_te[t])
    bad = {**extra, t: extra[t].iloc[:-1]}
    with pytest.raises(ValueError):
        no.second_stage(d, fs, ntr, nte, bad)
