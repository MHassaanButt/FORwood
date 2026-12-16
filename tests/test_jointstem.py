import numpy as np
import pytest

from pcw import jointstem as js


def _stack(r=0.15, centre=(1.0, 2.0), n=3000, noise=0.003, lean=0.0, taper=0.0, clutter=0, seed=0,
           sectors=None, half=0.5):
    """Points of a stem stack: a cylinder (or cone, taper m per m) about a leaning axis, plus outward
    clutter (stubs and needles up to 8 cm outside); sectors: share of points per sector."""
    rng = np.random.default_rng(seed)
    dz = rng.uniform(-half, half, n)
    if sectors is None:
        th = rng.uniform(-np.pi, np.pi, n)
    else:
        k = rng.choice(len(sectors), n, p=np.asarray(sectors) / np.sum(sectors))
        th = -np.pi + (k + rng.uniform(0, 1, n)) * 2 * np.pi / len(sectors)
    rr = r + taper * dz + rng.normal(0, noise, n)
    x = centre[0] + lean * dz + rr * np.cos(th)
    y = centre[1] + rr * np.sin(th)
    if clutter:
        tc = rng.uniform(-np.pi, np.pi, clutter)
        rc = r + rng.uniform(0.005, 0.08, clutter)
        dc = rng.uniform(-half, half, clutter)
        x = np.r_[x, centre[0] + lean * dc + rc * np.cos(tc)]
        y = np.r_[y, centre[1] + rc * np.sin(tc)]
        dz = np.r_[dz, dc]
    return x, y, dz


def test_a_clean_cylinder_is_recovered_from_an_offset_start():
    x, y, dz = _stack()
    f = js.stack_fit(x, y, dz, (1.03, 1.98), 0.17)
    assert f["r"] == pytest.approx(0.15, abs=0.001)
    assert f["cx"] == pytest.approx(1.0, abs=0.002) and f["cy"] == pytest.approx(2.0, abs=0.002)
    assert f["n_sec"] == js.SECTORS and f["s"] < 0.001


def test_lean_and_taper_are_fitted_jointly():
    x, y, dz = _stack(lean=0.05, taper=-0.02)
    f = js.stack_fit(x, y, dz, (1.0, 2.0), 0.15)
    assert f["r"] == pytest.approx(0.15, abs=0.001) and f["r_slope"] == pytest.approx(-0.02, abs=0.003)


def test_outward_clutter_is_downweighted():
    x, y, dz = _stack(clutter=1500, seed=1)
    f = js.stack_fit(x, y, dz, (1.0, 2.0), 0.15)
    d = np.hypot(x - 1.0, y - 2.0)
    assert np.mean(d[np.abs(d - 0.15) <= js.BAND]) > 0.16  # a plain mean reads thick
    assert f["r"] == pytest.approx(0.15, abs=0.002)


def test_sectors_count_equally_when_one_side_is_dense():
    # one side scanned densely with a bias outward (bark), the rest sparse: equal sector weights keep
    # the dense side from setting the radius
    x, y, dz = _stack(sectors=[20, 20, 20, 1, 1, 1, 1, 1, 1, 1, 1, 1], n=12000, seed=2)
    f = js.stack_fit(x, y, dz, (1.0, 2.0), 0.15)
    assert f["r"] == pytest.approx(0.15, abs=0.002) and f["n_sec"] == js.SECTORS


def test_too_few_sectors_or_points_give_none():
    x, y, dz = _stack(sectors=[1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], n=2000)
    assert js.stack_fit(x, y, dz, (1.0, 2.0), 0.15) is None
    x, y, dz = _stack(n=20)
    assert js.stack_fit(x, y, dz, (1.0, 2.0), 0.15) is None


def test_spread_grows_with_noise_and_point_order_does_not_matter():
    a = js.stack_fit(*_stack(noise=0.002, seed=3), (1.0, 2.0), 0.15)
    b = js.stack_fit(*_stack(noise=0.02, seed=3), (1.0, 2.0), 0.15)
    assert b["s"] > 3 * a["s"]
    x, y, dz = _stack(seed=4, clutter=300)
    o = np.random.default_rng(0).permutation(len(x))
    f1, f2 = js.stack_fit(x, y, dz, (1.0, 2.0), 0.15), js.stack_fit(x[o], y[o], dz[o], (1.0, 2.0), 0.15)
    assert f1 == pytest.approx(f2)


def test_shrink_keeps_clean_slices_and_pulls_noisy_ones_to_the_taper():
    h = 25.0
    z = np.arange(0.125, 20, 0.25)
    true = 0.18 * (1 - z / h) ** 1.0
    r = true.copy()
    s = np.full(len(z), 0.0005)
    up = z > 12
    r[up] += 0.02  # thick upper fits with a large spread
    s[up] = 0.02
    out, clean, ab = js.shrink(z, r, s, np.full(len(z), 12), h)
    assert ab is not None and clean[z < 6].all() and not clean[up].any()
    assert np.allclose(out[~up], r[~up], atol=5e-4)
    assert np.all(np.abs(out[up] - true[up]) < 0.3 * 0.02)


def test_shrink_without_enough_clean_slices_changes_nothing():
    z = np.array([10.0, 10.25, 10.5])
    r = np.array([0.1, 0.11, 0.1])
    out, _, ab = js.shrink(z, r, np.full(3, 0.01), np.full(3, 12), 25.0)
    assert ab is None and np.array_equal(out, r)


def test_joint_radii_on_a_tracked_cylinder_tree():
    rng = np.random.default_rng(5)
    n = 40000
    z = rng.uniform(0, 6, n)
    th = rng.uniform(-np.pi, np.pi, n)
    r = 0.2 - 0.01 * z
    x, y = r * np.cos(th), r * np.sin(th)
    zc = np.arange(0.125, 6, 0.25)
    geo = {"z": zc, "ok": np.ones(len(zc), bool), "r_raw": 0.2 - 0.01 * zc + 0.01,
           "cx": np.zeros(len(zc)), "cy": np.zeros(len(zc))}
    geo["ok"][3] = False
    out = js.joint_radii(x, y, z, geo)
    inner = (zc > 0.6) & (zc < 5.4) & geo["ok"]
    assert np.allclose(out["r"][inner], 0.2 - 0.01 * zc[inner], atol=0.001)
    assert np.isnan(out["r"][3])
