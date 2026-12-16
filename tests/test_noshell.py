import numpy as np
import pytest

from pcw import noshell


def _tree(seed=0, layers=(3.0, 3.5, 4.0, 4.5), n=400, skip_sector=None):
    """A stem (class 4) on the z axis and thin crown layers (class 5) at the given heights, each
    1.5 m wide; skip_sector leaves one azimuth sector without crown points."""
    rng = np.random.default_rng(seed)
    zs = rng.uniform(0, 5.0, 2000)
    x, y, z, c = [rng.normal(0, 0.01, 2000)], [rng.normal(0, 0.01, 2000)], [zs], [np.full(2000, 4)]
    for h in layers:
        th = rng.uniform(-np.pi, np.pi, n)
        if skip_sector is not None:
            sec = ((th + np.pi) / (2 * np.pi) * noshell.SECTORS).astype(int)
            th = th[sec != skip_sector]
        r = rng.uniform(0.1, 1.5, len(th))
        x.append(r * np.cos(th))
        y.append(r * np.sin(th))
        z.append(h + rng.uniform(-0.04, 0.0, len(th)))  # 4 cm thick, top at h
        c.append(np.full(len(th), 5))
    return (np.concatenate(v) for v in (x, y, z, c))


def test_width_is_the_radial_quantile_and_occupancy_sits_in_the_layers():
    x, y, z, c = _tree()
    p = noshell.shell_profile(x, y, z, c)
    i = int(3.5 * 100) // noshell.ROW
    assert np.nanmean(p["width"][i]) == pytest.approx(1.5 * 0.9 + 0.1 * 0.1, abs=0.1)
    occ = p["occ"].sum(axis=(1, 2))
    assert occ[i - 1] > 0 and occ[int(3.25 * 100) // noshell.ROW] == 0


def test_layer_and_gaps_of_a_tooth_on_a_layer():
    x, y, z, c = _tree()
    p = noshell.shell_profile(x, y, z, c)
    f = noshell.tooth_features(p, [3.50, 3.25])
    on, off = f.iloc[0], f.iloc[1]
    for b in range(noshell.N_B):
        assert on[f"sh_b{b}_upper"] == pytest.approx(0, abs=2)  # the layer top is the tooth
        assert on[f"sh_b{b}_gap_above"] == noshell.GAP_CAP  # the next layer is 46 cm up: capped
        assert on[f"sh_b{b}_lower"] == pytest.approx(4, abs=2)
    # a tooth between layers: the nearest run is the lower layer (3.0 m), 21 to 25 cm down
    assert -26 <= off["sh_b2_upper"] <= -20
    assert on["sh_n_obs"] == noshell.SECTORS


def test_break_counts_need_observed_sectors_and_empty_sectors_are_apart():
    x, y, z, c = _tree(skip_sector=3)
    p = noshell.shell_profile(x, y, z, c)
    f = noshell.tooth_features(p, [3.50]).iloc[0]
    # 0 to 4 cm below the tooth the layer is full; 12 to 16 cm below it is empty in every observed
    # sector; sector 3 has no crown points: empty, not a break
    assert f["sh_b1_break0"] == 0
    assert f["sh_b1_break12"] == noshell.SECTORS - 1
    assert f["sh_b1_empty"] == 1


def test_point_order_does_not_change_the_features():
    x, y, z, c = _tree(seed=2)
    a = noshell.tooth_features(noshell.shell_profile(x, y, z, c), [3.0, 3.5, 4.2])
    o = np.random.default_rng(5).permutation(len(z))
    b = noshell.tooth_features(noshell.shell_profile(x[o], y[o], z[o], c[o]), [3.0, 3.5, 4.2])
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)


def test_layer_and_empty_run_helpers():
    col = np.array([0, 1, 1, 0, 0, 0, 1, 0], bool)
    assert noshell.layer(col, 4, 0, 7) == (1, 2)  # tie at distance 2: the lower run
    assert noshell.layer(col, 5, 3, 5) is None
    assert noshell.run_empty(col, 3, 1, 10) == 3 and noshell.run_empty(col, 3, 1, 2) == 2
    assert noshell.run_empty(col, 0, -1, 10) == 1


def test_cache_round_trip(tmp_path):
    import laspy
    x, y, z, c = _tree()
    hdr = laspy.LasHeader(point_format=3, version="1.2")
    hdr.scales = [0.001] * 3
    las = laspy.LasData(hdr)
    las.x, las.y, las.z, las.classification = x, y, z, c
    f = tmp_path / "t.laz"
    las.write(f)
    assert noshell.cache_profile("t", f, cache_dir=tmp_path) is True
    assert noshell.cache_profile("t", f, cache_dir=tmp_path) is False
    p = noshell.load_profile("t", cache_dir=tmp_path)
    assert p["occ"].shape[1:] == (noshell.SECTORS, noshell.N_B)
