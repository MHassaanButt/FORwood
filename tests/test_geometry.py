import numpy as np

from pcw import geometry as g


def _ring(rng, cx, cy, r, n, noise=0.003, arc=(0, 2 * np.pi)):
    a = rng.uniform(arc[0], arc[1], n)
    return cx + r * np.cos(a) + rng.normal(0, noise, n), cy + r * np.sin(a) + rng.normal(0, noise, n)


def _tree(seed=0, height=14.0, r0=0.20, taper=0.008, lean=(0.03, 0.0), neighbour=None,
          branches=(4.0, 7.0, 10.0)):
    """Leaning stem with linear taper, rings of branch points, optional neighbour stem."""
    rng = np.random.default_rng(seed)
    xs, ys, zs = [], [], []
    for zc in np.arange(0.05, height, 0.1):
        r = r0 - taper * zc
        x, y = _ring(rng, lean[0] * zc, lean[1] * zc, r, 150, arc=(0, 4.5))
        xs.append(x), ys.append(y), zs.append(np.full(150, zc))
    if neighbour:
        for zc in np.arange(0.05, 0.45 * height, 0.1):
            x, y = _ring(rng, neighbour[0], neighbour[1], 0.25, 400)
            xs.append(x), ys.append(y), zs.append(np.full(400, zc))
    for zb in branches:
        a, rb = rng.uniform(0, 2 * np.pi, 2500), rng.uniform(0.3, 1.8, 2500)
        xs.append(lean[0] * zb + rb * np.cos(a)), ys.append(lean[1] * zb + rb * np.sin(a))
        zs.append(rng.normal(zb, 0.05, 2500))
    x, y, z = map(np.concatenate, (xs, ys, zs))
    return x, y, np.clip(z, 0, None)


def test_circle_fit_recovers_radius_under_noise():
    rng = np.random.default_rng(1)
    x, y = _ring(rng, 1.2, -0.7, 0.17, 400, noise=0.004)
    cx, cy, r, _n, cover, *_ = g.fit_circle(x, y)
    assert abs(r - 0.17) < 0.005 and abs(cx - 1.2) < 0.005 and abs(cy + 0.7) < 0.005
    assert cover == 1.0


def test_circle_fit_ignores_outliers():
    rng = np.random.default_rng(2)
    x, y = _ring(rng, 0.0, 0.0, 0.12, 300)
    ox, oy = rng.uniform(-0.45, 0.45, (2, 150))
    fit = g.fit_circle(np.r_[x, ox], np.r_[y, oy])
    assert abs(fit[2] - 0.12) < 0.01 and g.is_stem_fit(fit)


def test_circle_fit_partial_arc_and_too_few_points():
    rng = np.random.default_rng(3)
    x, y = _ring(rng, 0, 0, 0.15, 200, noise=0.002, arc=(0, 3.0))
    assert abs(g.fit_circle(x, y)[2] - 0.15) < 0.01
    assert g.fit_circle(x[:5], y[:5]) is None


def test_non_circular_points_are_not_a_stem():
    rng = np.random.default_rng(4)
    x, y = rng.uniform(-0.4, 0.4, (2, 300))
    assert not g.is_stem_fit(g.fit_circle(x, y))


def test_axis_and_radius_on_leaning_tapered_tree():
    x, y, z = _tree()
    geo = g.stem_geometry(x, y, z)
    assert bool(geo["reliable"])
    for zz in (1.3, 5.0, 12.0):
        cx, cy, r = g.axis_radius_at(geo, np.array([zz]))
        assert abs(cx[0] - 0.03 * zz) < 0.02 and abs(cy[0]) < 0.02
        assert abs(r[0] - (0.20 - 0.008 * zz)) < 0.015


def test_axis_follows_the_taller_stem_not_a_denser_shorter_neighbour():
    x, y, z = _tree(neighbour=(0.9, 0.2), lean=(0.0, 0.0))
    geo = g.stem_geometry(x, y, z)
    cx, cy, _ = g.axis_radius_at(geo, np.array([2.0, 8.0]))
    assert np.all(np.hypot(cx, cy) < 0.05)


def test_output_independent_of_point_order():
    x, y, z = _tree()
    p = np.random.default_rng(5).permutation(len(z))
    a = g.stem_geometry(x, y, z)
    b = g.stem_geometry(x[p], y[p], z[p])
    assert np.allclose(a["cx"], b["cx"]) and np.allclose(a["r"], b["r"], equal_nan=True)


def test_slice_heights_are_above_ground_and_inside_the_tree():
    x, y, z = _tree()
    geo = g.stem_geometry(x, y, z)
    assert geo["z"].min() > 0 and geo["z"].max() < z.max()


def test_split_branch_separates_stem_from_branches():
    x, y, z = _tree()
    geo = g.stem_geometry(x, y, z)
    br = g.split_branch(x, y, z, geo)
    near_whorl = np.abs(z - 7.0) < 0.1
    ax, ay, _ = g.axis_radius_at(geo, z)
    far = np.hypot(x - ax, y - ay) > 0.5
    assert br[near_whorl & far].mean() > 0.99
    stem_pts = np.hypot(x - ax, y - ay) < 0.1
    assert br[stem_pts].mean() < 0.02


def test_airborne_like_cloud_is_flagged_unreliable():
    rng = np.random.default_rng(6)
    n = 8000
    z = rng.uniform(0, 15, n)
    rad = rng.uniform(0, 1.5, n) * (z / 15)
    a = rng.uniform(0, 2 * np.pi, n)
    geo = g.stem_geometry(rad * np.cos(a), rad * np.sin(a), z)
    assert not bool(geo["reliable"]) and np.isnan(geo["r"]).all()


def test_cache_roundtrip_keyed_by_version(tmp_path):
    calls = []

    def loader(_):
        calls.append(1)
        return _tree()

    a = g.cached_geometry("unused", "t1", tmp_path, loader)
    b = g.cached_geometry("unused", "t1", tmp_path, loader)
    assert len(calls) == 1 and np.allclose(a["cx"], b["cx"])
    assert (tmp_path / f"t1_v{g.VERSION}.npz").exists()


def _tree_with_base_hole(hole_top=1.9):
    """Main stem at the centre with no points below hole_top, plus a neighbour 2 m away."""
    x, y, z = _tree(height=14.0, lean=(0.0, 0.0), branches=())
    keep = ~((np.hypot(x, y - 0.3) < 1.7) & (z < hole_top))
    x, y, z = x[keep], y[keep], z[keep]
    rng = np.random.default_rng(9)
    xs, ys, zs = [x], [y], [z]
    for zc in np.arange(0.05, 14.0, 0.1):
        nx, ny = _ring(rng, 2.0, 0.6, 0.12, 100)
        xs.append(nx), ys.append(ny), zs.append(np.full(100, zc))
    x, y, z = map(np.concatenate, (xs, ys, zs))
    # box centre falls at the main stem: add far corner points to centre the box on it
    x = np.r_[x, -2.1, 2.1]
    y = np.r_[y, -2.1, 2.1]
    z = np.r_[z, 7.0, 7.0]
    return x, y, z


def test_axis_found_when_the_base_has_a_hole(monkeypatch):
    # regression: a single start height inside the hole picked a neighbour (FI tree 723)
    x, y, z = _tree_with_base_hole()
    geo = g.stem_geometry(x, y, z)
    cx, cy, _ = g.axis_radius_at(geo, np.array([4.0, 10.0]))
    assert np.all(np.hypot(cx, cy) < 0.05)
    monkeypatch.setattr(g, "START_HEIGHTS", (1.4,))
    bad = g.stem_geometry(x, y, z)
    cx, cy, _ = g.axis_radius_at(bad, np.array([4.0, 10.0]))
    assert np.any(np.hypot(cx, cy) > 0.5)


def test_raw_fit_table_is_stored_and_consistent():
    x, y, z = _tree()
    geo = g.stem_geometry(x, y, z)
    n = len(geo["z"])
    for k in ("r_raw", "n_in", "cover", "rms", "contrast", "n_slice", "ok"):
        assert len(geo[k]) == n
    ok = geo["ok"]
    assert np.isfinite(geo["r_raw"][ok]).all() and np.isnan(geo["r_raw"][~ok]).all()
    assert (geo["contrast"][ok] >= g.MIN_CONTRAST).all()


def test_radius_gate_stops_a_slow_creep_upward():
    # regression: FI tree 218, the radius crept from 0.15 to 0.24 m one small step at a time
    past = []
    accepted = []
    for r in np.arange(0.150, 0.245, 0.005):
        if g.radius_ok(r, past, 1):
            past.append(r)
            accepted.append(r)
    assert max(accepted) < 0.18
    # the old short term rule alone would accept every step
    assert all(abs(b - a) <= 0.03 + 0.15 * a for a, b in zip(np.arange(0.150, 0.24, 0.005),
                                                              np.arange(0.155, 0.245, 0.005)))


def test_radius_gate_allows_taper_and_flare():
    up = list(0.20 - 0.004 * np.arange(20))  # normal taper going up
    assert all(g.radius_ok(r, up[:i], 1) for i, r in enumerate(up) if i)
    down = list(0.15 + 0.003 * np.arange(20))  # flare going down
    assert all(g.radius_ok(r, down[:i], -1) for i, r in enumerate(down) if i)
    assert not g.radius_ok(0.30, [0.15] * 8, 1)
