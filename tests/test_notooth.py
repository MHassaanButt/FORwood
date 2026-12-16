import numpy as np
import pytest

from pcw import decode, notooth


def _cloud(seed=0, height=12.0):
    """A stem (class 4, radius 0.1) and a drooping branch whorl at 8.0 m: class 5 points leaving the
    stem at 8.0 and reaching 1.2 m out at 7.8 m."""
    rng = np.random.default_rng(seed)
    n = 40000
    a, z = rng.uniform(-np.pi, np.pi, n), rng.uniform(0, height, n)
    x, y, c = 0.1 * np.cos(a), 0.1 * np.sin(a), np.full(n, 4)
    m = 6000
    a2, r = rng.uniform(-np.pi, np.pi, m), rng.uniform(0.2, 1.2, m)
    zb = 8.0 - 0.2 * (r - 0.2) + rng.normal(0, 0.02, m)
    x = np.r_[x, r * np.cos(a2)]
    y = np.r_[y, r * np.sin(a2)]
    z = np.r_[z, zb]
    cls = np.r_[c, np.full(m, 5)]
    rn = np.ones(len(z), int)
    return x, y, z, cls, rn, np.full(len(z), 100.0)


def test_profiles_and_tooth_features_see_a_drooping_whorl_below_the_tooth():
    prof = notooth.profiles(*_cloud())
    assert prof["cnt"].shape[1:] == (len(notooth.GROUPS), notooth.N_R) and float(prof["height"]) > 11.9
    f = notooth.tooth_features(prof, [8.0, 4.0])
    assert list(f.columns) == notooth.column_names() and len(f) == 2
    wide = f"cnt_c5_r{notooth.N_R - 2}_lag-20"  # class 5, 0.45 to 1.2 m, 20 cm below the tooth
    assert f.loc[0, wide] > 10 * max(f.loc[1, wide], 1e-6)
    assert f.loc[0, "u"] == pytest.approx(8.0 / float(prof["height"]))
    assert f.loc[0, "first_share"] == pytest.approx(1.0)  # every crown point is a first return
    # the sorted sector shares are non increasing and the whorl is spread around the stem
    s = f.loc[0, [f"sec_b2_s{k}" for k in range(notooth.SECTORS)]].to_numpy(float)
    assert (np.diff(s) <= 1e-12).all() and s[0] < 0.2


def test_tooth_features_are_nan_outside_the_tree_and_need_whole_centimetre_teeth():
    prof = notooth.profiles(*_cloud())
    f = notooth.tooth_features(prof, [0.1])
    assert np.isnan(f["cnt_all_r0_lag-120"].iloc[0]) and not np.isnan(f["cnt_all_r0_lag0"].iloc[0])


def test_hits_pair_one_to_one_count_exactly_5cm_and_leave_out_the_ignored_teeth():
    lab = [3.00, 3.30, 3.60]
    z = np.array([2.95, 3.05, 3.35, 3.60, 3.70, 3.66])  # 2.95 and 3.05 both 5 cm from 3.00
    y, scored = notooth.hits(z, lab)
    assert y.sum() == 3 and y[0] + y[1] == 1 and y[2] == 1 and y[3] == 1
    assert list(scored) == [True, True, True, True, False, False]  # 3.66 and 3.70 above 3.60 + 0.05
    assert y[4] == 0 and y[5] == 0


def test_heat_score_reads_the_largest_heat_within_5_5_cm():
    heat = np.zeros(200)
    heat[144] = 1.0  # the row centred 5.5 cm below the tooth at 1.50 m
    assert notooth.heat_score(heat, [1.50])[0] == 1.0
    heat[144], heat[143] = 0.0, 1.0
    assert notooth.heat_score(heat, [1.50])[0] == 0.0
    heat[143], heat[155] = 0.0, 1.0  # 5.5 cm above
    assert notooth.heat_score(heat, [1.50])[0] == 1.0


def test_auc_ties_and_empty_classes():
    assert notooth.auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert notooth.auc([1, 0], [0.5, 0.5]) == 0.5
    assert np.isnan(notooth.auc([1, 1], [0.1, 0.2]))


def test_calibration_is_monotone_and_f_star_is_a_fixed_point_with_threshold_half_of_it():
    rng = np.random.default_rng(0)
    raw = rng.random(4000)
    y = (rng.random(4000) < raw**2).astype(float)
    iso = notooth.calibrate(raw, y)
    p = iso.predict(np.linspace(0, 1, 50))
    assert (np.diff(p) >= -1e-12).all() and p[0] < 0.1 and p[-1] > 0.5
    trees = []
    for _ in range(6):  # labels every 0.3 m, teeth every 0.1 m, the tooth at a label scores 0.9
        lab = np.round(np.arange(1.0, 10.0, 0.3), 2)
        z = decode.comb_cm(10.0, 1.0, 0.10)
        near = np.min(np.abs(z[:, None] - lab[None, :]), axis=1) < 0.005
        trees.append((z, np.where(near, 0.9, 0.05), lab))
    f, thr = notooth.f_star(trees, f0=0.3)
    assert thr == pytest.approx(f / 2) and f > 0.9
    assert notooth.tune_threshold(trees) > 0.04


def _leaning(n=200000, height=12.0, seed=3):
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.0, height, n)
    return 0.2 * z, -0.1 * z, z, np.full(n, 4)


def test_crown_axis_follows_a_leaning_stem_at_the_row_height():
    """Regression: the knots were read 12.5 cm above their window centre, which put the axis of a
    stem leaning as x = 0.2 z, y = -0.1 z off by -2.50 cm in x and +1.25 cm in y."""
    x, y, z, cls = _leaning()
    rows = int(np.ceil(z.max() * 100)) + 1
    ax, ay = notooth.crown_axis(x, y, z, cls, rows)
    zc = (np.arange(rows) + 0.5) * 0.01
    mid = (zc > 1.0) & (zc < 11.0)  # away from the ends, where a half window holds the median
    np.testing.assert_allclose(ax[mid], 0.2 * zc[mid], atol=0.004)  # median noise
    np.testing.assert_allclose(ay[mid], -0.1 * zc[mid], atol=0.004)
    kz, kx, ky = notooth.axis_knots(x, y, z, cls, rows)
    old_x = np.interp(zc, kz + notooth.AXIS_STEP / 200, kx)  # the old reading
    old_y = np.interp(zc, kz + notooth.AXIS_STEP / 200, ky)
    assert np.median(old_x[mid] - 0.2 * zc[mid]) == pytest.approx(-0.025, abs=0.001)
    assert np.median(old_y[mid] + 0.1 * zc[mid]) == pytest.approx(0.0125, abs=0.001)


def test_lean_is_the_axis_slope_and_profiles_store_it():
    x, y, z, cls = _leaning()
    rows = int(np.ceil(z.max() * 100)) + 1
    assert notooth.lean(x, y, z, cls, rows) == pytest.approx(np.hypot(0.2, 0.1), abs=0.005)
    assert np.isnan(notooth.lean(x[:3], y[:3], z[:3], cls[:3], 5))
    p = notooth.profiles(x, y, z, cls, np.ones(len(z), int), np.ones(len(z), int))
    assert float(p["lean"]) == pytest.approx(np.hypot(0.2, 0.1), abs=0.005)



def test_f_star_guard_returns_the_best_visited_threshold_when_the_map_cycles():
    # one label; a hit tooth at p 0.30 and a miss at 0.35: F 0.667 keeps only the miss (F1 0),
    # F 0 keeps both (F1 0.667), and so on
    trees = [(np.array([1.0, 0.5]), np.array([0.30, 0.35]), np.array([1.0]))]
    info = notooth.f_star_info(trees, 0.5)
    assert info["cycled"] and not info["converged"]
    assert info["fstar"] == pytest.approx(2 / 3) and info["thr"] == pytest.approx(0.0)
    for f0 in (0.0, 0.5, 0.9):  # the answer does not depend on the start
        assert notooth.f_star(trees, f0) == pytest.approx((2 / 3, 0.0))


def test_f_star_unchanged_where_the_map_converges():
    trees = [(np.array([1.0, 2.0, 3.0]), np.array([0.9, 0.1, 0.8]), np.array([1.0, 3.0]))]
    info = notooth.f_star_info(trees, 0.3)
    assert info["converged"] and info["fstar"] == pytest.approx(1.0) and info["thr"] == pytest.approx(0.5)


def test_heat_score_equals_the_per_tooth_window_max_at_the_edges_too():
    rng = np.random.default_rng(3)
    heat = rng.random(300)
    teeth = np.r_[-0.2, -0.04, 0.0, 0.03, rng.uniform(0, 3.0, 50), 2.97, 3.02, 3.04, 3.1, 4.0]

    def loop(h, z, half=notooth.HEAT_HALF):
        c = np.rint(np.asarray(z) * 100).astype(int)
        below, above = int(np.floor(half + 0.5 + 1e-9)), int(np.floor(half - 0.5 + 1e-9))
        out = np.empty(len(c))
        for n, i in enumerate(c):
            lo, hi = max(0, i - below), min(len(h), i + above + 1)
            out[n] = h[lo:hi].max() if hi > lo else 0.0
        return out

    assert np.array_equal(notooth.heat_score(heat, teeth), loop(heat, teeth))
    assert np.array_equal(notooth.heat_score(heat[:3], teeth), loop(heat[:3], teeth))
    assert len(notooth.heat_score(heat, [])) == 0
