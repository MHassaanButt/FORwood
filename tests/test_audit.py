import laspy
import numpy as np

from pcw.audit import cloud_stats


def _write_cloud(path, n=500, height=12.0):
    rng = np.random.default_rng(0)
    z = rng.uniform(0, height, n)
    hdr = laspy.LasHeader(point_format=3, version="1.4")
    hdr.scales = [0.001] * 3
    las = laspy.LasData(hdr)
    las.x = 0.1 * np.cos(z)
    las.y = 0.1 * np.sin(z)
    las.z = z
    las.write(path)


def test_cloud_stats_basic(tmp_path):
    d = tmp_path / "siteA"
    d.mkdir()
    f = d / "tree_7.laz"
    _write_cloud(f)
    s = cloud_stats(f, tmp_path)
    assert s["source"] == "siteA"
    assert s["id_guess"] == "7"
    assert s["n_points"] == 500
    assert abs(s["height"] - 12.0) < 0.1
    assert s["z_min"] >= 0.0


import pandas as pd

from pcw import audit


def _synthetic_tree(whorls=(4.0, 6.0, 8.0), height=12.0, r=0.1, seed=0):
    """Straight stem of radius r plus rings of branch points at known heights."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(0, height, 20000)
    a = rng.uniform(0, 2 * np.pi, z.size)
    x, y = r * np.cos(a), r * np.sin(a)
    zb, ab, rb = [], [], []
    for w in whorls:
        zb.append(rng.normal(w, 0.02, 3000))
        ab.append(rng.uniform(0, 2 * np.pi, 3000))
        rb.append(rng.uniform(0.2, 0.7, 3000))
    zb, ab, rb = map(np.concatenate, (zb, ab, rb))
    x = np.concatenate([x, rb * np.cos(ab)])
    y = np.concatenate([y, rb * np.sin(ab)])
    z = np.concatenate([z, zb])
    stem = pd.DataFrame({"Z": [0.6, 1.3, 5.0, 11.0], "X": 0.0, "Y": 0.0,
                         "D": [0.22, 0.2, 0.2, 0.2]})
    return x, y, z, stem


def test_name_pattern():
    assert audit.name_pattern("plot3_tree10") == "plotN_treeN"
    assert audit.name_pattern("road_002") == "road_N"


def test_band_density_and_nan_above_top():
    z = np.linspace(0, 3.0, 301)
    d = audit.band_density(z)
    assert abs(d[0] - 100.0) < 2.0
    assert np.isnan(d[-1])


def test_axis_at_interpolates_and_clamps():
    stem = pd.DataFrame({"Z": [1.0, 3.0], "X": [0.0, 2.0], "Y": [0.0, 0.0], "D": [0.4, 0.2]})
    x, _y, r = audit.axis_at(stem, np.array([0.0, 2.0, 9.0]))
    assert np.allclose(x, [0.0, 1.0, 2.0])
    assert np.allclose(r, [0.2, 0.15, 0.1])


def test_stem_visibility_counts_ring_points():
    x, y, z, stem = _synthetic_tree()
    _, ok = audit.stem_visibility(x, y, z, stem)
    assert ok.all()
    _, ok_far = audit.stem_visibility(x + 5.0, y, z, stem)
    assert not ok_far.any()


def test_attachment_signal_recovers_whorl_heights():
    x, y, z, stem = _synthetic_tree()
    ax, ay, r = audit.axis_at(stem, z)
    d = np.hypot(x - ax, y - ay)
    c, sig = audit.attachment_signal(z, d, r, float(z.max()))
    off = audit.label_offsets(c, sig, [4.0, 6.0, 8.0])
    assert (off["offset"].abs() < 0.05).all()
    assert (off["peak_ratio"] > 5).all()


def test_attachment_signal_shift_beyond_window_misses():
    x, y, z, stem = _synthetic_tree()
    ax, ay, r = audit.axis_at(stem, z)
    c, sig = audit.attachment_signal(z, np.hypot(x - ax, y - ay), r, float(z.max()))
    off = audit.label_offsets(c, sig, [5.0])
    assert abs(off["offset"].iloc[0]) > 0.5 or off["peak_ratio"].iloc[0] < 2


def test_signal_independent_of_point_order():
    x, y, z, stem = _synthetic_tree()
    p = np.random.default_rng(1).permutation(z.size)
    ax, ay, r = audit.axis_at(stem, z)
    a = audit.attachment_signal(z, np.hypot(x - ax, y - ay), r, 12.0)[1]
    ax, ay, r = audit.axis_at(stem, z[p])
    b = audit.attachment_signal(z[p], np.hypot(x[p] - ax, y[p] - ay), r, 12.0)[1]
    assert np.allclose(a, b)


def test_whorl_tree_stats_regular_and_gap():
    b = pd.DataFrame({"Z": [2.0, 3.0, 4.0, 7.0], "whorl_number": [1, 2, 3, 4]})
    s = audit.whorl_tree_stats(b, 10.0)
    assert s["n_whorls"] == 4
    assert abs(s["gap_min"] - 1.0) < 1e-9
    assert s["n_big_gaps"] == 1
    assert s["n_top25"] == 0
    assert s["number_matches_z_order"]


def test_whorl_tree_stats_single_whorl():
    s = audit.whorl_tree_stats(pd.DataFrame({"Z": [3.0], "whorl_number": [1]}), 10.0)
    assert s["n_whorls"] == 1 and np.isnan(s["gap_mean"]) and s["n_big_gaps"] == 0


def test_stem_tree_stats_flare_and_monotone():
    s = pd.DataFrame({"Z": [0.6, 1.3, 2.0, 3.0], "D": [0.30, 0.25, 0.24, 0.20]})
    r = audit.stem_tree_stats(s, 10.0)
    assert abs(r["flare_06_13"] - 1.2) < 1e-9
    assert r["monotone"] and abs(r["d_13"] - 0.25) < 1e-9
    s.loc[3, "D"] = 0.3
    assert not audit.stem_tree_stats(s, 10.0)["monotone"]
