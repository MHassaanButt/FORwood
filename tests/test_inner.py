import numpy as np
import pytest

from pcw import geometry, inner


def _ring(r=0.15, n=1500, rough=0.0, stub=0.0, seed=0, cx=1.0, cy=-2.0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, n)
    rr = r + rng.normal(0, 0.003, n) + rough * rng.exponential(1.0, n)
    if stub:  # a branch stub on one side: points pushed outward
        side = (a > 0) & (a < 0.6)
        rr[side] += stub
    return cx + rr * np.cos(a), cy + rr * np.sin(a)


def test_quantiles_and_down_weighted_fit_read_the_inner_surface():
    x, y = _ring(rough=0.006)
    out = inner.slice_radii(x, y, (1.0, -2.0), 0.155)
    assert out["fit"] == pytest.approx(0.155, abs=0.01)
    qs = [out[f"q{q}"] for q in inner.QUANTILES]
    assert np.all(np.diff(qs) > 0) and qs[0] < out["fit"]
    assert out["q10"] == pytest.approx(0.15, abs=0.004)  # the bark tail lifts the fit, not q10
    assert out["dw"] < out["fit"]


def test_failed_refit_gives_nan_and_use_drops_the_slice():
    x, y = _ring()
    out = inner.slice_radii(x, y, (1.0, -2.0), 0.30)  # tracked radius far from the refit
    assert all(np.isnan(v) for v in out.values())
    geo = {"r_raw": np.array([0.1, 0.2]), "ok": np.array([True, True])}
    g = inner.use(geo, {"q20": np.array([0.09, np.nan])}, "q20")
    assert list(g["ok"]) == [True, False] and g["r_raw"][0] == 0.09
    assert inner.use(geo, {}, "track") is geo


def test_weighted_circle_recovers_a_circle():
    x, y = _ring(r=0.2, cx=0.3, cy=0.4)
    cx, cy, r = inner.weighted_circle(x, y, np.ones(len(x)))
    assert (cx, cy, r) == pytest.approx((0.3, 0.4, 0.2), abs=0.002)
    assert geometry.WINDOW > 0.2
