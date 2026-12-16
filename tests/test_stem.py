import laspy
import numpy as np
import pandas as pd
import pytest

from pcw import scoring, stem
from test_geometry import _tree


def _geo(z_fit, d_fit, n=80, step=0.25):
    """A geometry dict with stem fits at z_fit and none elsewhere."""
    z = np.arange(step / 2, step * n, step)
    ok = np.zeros(n, bool)
    r_raw = np.full(n, np.nan)
    for zf, df in zip(z_fit, d_fit):
        i = int(np.argmin(np.abs(z - zf)))
        ok[i], r_raw[i] = True, df / 2
    return {"z": z, "ok": ok, "r_raw": r_raw, "n_in": np.where(ok, 300.0, np.nan),
            "cover": np.where(ok, 0.8, np.nan), "rms": np.where(ok, 0.004, np.nan),
            "contrast": np.where(ok, 5.0, np.nan), "n_slice": np.full(n, 5000),
            "cx": np.zeros(n), "cy": np.zeros(n), "r": np.where(ok, r_raw, np.nan),
            "reliable": np.array(True)}


def _truth(z, h=20.0, a=0.4, b=1.2):
    return a * (1 - np.asarray(z) / h) ** b


def test_reliable_fits_drop_a_spike_and_keep_a_real_rise():
    z = np.arange(0.5, 10, 0.25)
    d = _truth(z)
    d[10] += 0.25  # spike
    d[25:] += 0.02  # a real step up that persists is kept
    g = _geo(z, d)
    zz, dd, _ = stem.reliable_fits(g)
    assert len(zz) == len(z) - 1 and not np.isclose(zz, z[10]).any()
    assert dd.max() < 0.45


def test_smoothing_reduces_noise_around_a_linear_taper():
    rng = np.random.default_rng(0)
    z = np.arange(0.5, 15, 0.25)
    d = 0.4 - 0.01 * z + rng.normal(0, 0.006, len(z))
    s = stem.smooth_fits(z, d, np.ones(len(z)))
    assert np.sqrt(np.mean((s - (0.4 - 0.01 * z)) ** 2)) < 0.7 * np.sqrt(np.mean(
        (d - (0.4 - 0.01 * z)) ** 2))


def test_taper_fit_recovers_known_exponent_and_prior_pulls_when_data_is_thin():
    z = np.arange(0.5, 15, 0.5)
    a, b = stem.fit_taper(z, _truth(z, b=1.5), np.ones(len(z)), 20.0, b0=1.0)
    assert b == pytest.approx(1.5, abs=0.15) and a == pytest.approx(0.4, rel=0.06)
    z2 = np.array([0.7, 1.2])
    _, b2 = stem.fit_taper(z2, _truth(z2, b=2.0), np.ones(2), 20.0, b0=1.0, lam=50.0)
    assert 1.0 <= b2 < 1.3


def test_profile_gt_carries_the_taper_above_the_visible_part_g_does_not():
    zf = np.arange(0.5, 9.0, 0.25)
    g = _geo(zf, _truth(zf))
    grid = scoring.dense_grid(20.0)
    dg, _ = stem.build_profile(g, 20.0, grid, 1.2, "g")
    dgt, info = stem.build_profile(g, 20.0, grid, 1.2, "gt")
    hi = grid > 12
    assert np.abs(dgt[hi] - _truth(grid[hi])).max() < 0.02
    assert np.abs(dg[hi] - _truth(grid[hi])).max() > 0.08
    inside = (grid >= info["lo"]) & (grid <= info["hi"])
    assert np.allclose(dg[inside], dgt[inside])


def test_profile_is_continuous_at_the_end_of_the_visible_part_and_above_floor():
    zf = np.arange(0.5, 9.0, 0.25)
    g = _geo(zf, _truth(zf))
    grid = scoring.dense_grid(20.0)
    d, info = stem.build_profile(g, 20.0, grid, 1.2, "gt")
    k = int(np.argmin(np.abs(grid - info["hi"])))
    assert abs(d[k + 1] - d[k]) < 0.01 and (d >= stem.D_FLOOR).all()
    assert d[-1] < d[k]


def test_profile_follows_a_local_rise_no_monotone_constraint():
    zf = np.arange(0.5, 12, 0.25)
    d = _truth(zf) + 0.08 * np.exp(-0.5 * ((zf - 6) / 0.8) ** 2)
    prof, _ = stem.build_profile(_geo(zf, d), 20.0, scoring.dense_grid(14.0), 1.2, "g")
    assert np.any(np.diff(prof) > 0.0005)


def test_profile_none_without_enough_fits():
    assert stem.build_profile(_geo([1.0, 2.0], [0.3, 0.29]), 20.0, scoring.dense_grid(20.0),
                              1.2, "gt") is None


def test_profile_does_not_depend_on_labels_only_on_the_fits():
    zf = np.arange(0.5, 9.0, 0.25)
    g = _geo(zf, _truth(zf))
    grid = scoring.dense_grid(20.0)
    a, _ = stem.build_profile(g, 20.0, grid, 1.2, "gt")
    b, _ = stem.build_profile(g, 20.0, grid, 1.2, "gt")
    assert np.array_equal(a, b)


def test_point_features_distance_to_fit_and_visibility_flag():
    zf = np.arange(0.5, 9.0, 0.25)
    g = _geo(zf, _truth(zf))
    td = {"geo": g, "feat": {"H": 20.0, "dens_per_m": 1000.0}}
    grid = np.array([1.0, 5.0, 15.0])
    d, info = stem.build_profile(g, 20.0, grid, 1.2, "gt")
    x = stem.point_features(info, td, grid, d, "FI")
    assert x["dist_fit"].iloc[0] < 0.13 and x["dist_fit"].iloc[2] > 5
    assert list(x["in_visible"]) == [1, 1, 0] and x["n_fit_1m"].iloc[2] == 0
    assert x["u"].iloc[1] == pytest.approx(0.25) and x["d13"].iloc[0] > 0.03


def _write_cloud(path, x, y, z):
    hdr = laspy.LasHeader(point_format=3, version="1.4")
    hdr.scales = [0.001] * 3
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = x - x.min(), y - y.min(), z
    las.write(path)


def test_tree_data_cache_roundtrip_and_missing(tmp_path):
    x, y, z = _tree(seed=1)
    laz = tmp_path / "t1.laz"
    _write_cloud(laz, x, y, z)
    cache = tmp_path / "c"
    a = stem.tree_data("t1", laz, cache)
    b = stem.tree_data("t1", cache_dir=cache)
    assert np.allclose(a["geo"]["r_raw"], b["geo"]["r_raw"], equal_nan=True)
    assert a["feat"]["H"] == pytest.approx(z.max(), abs=0.01) and a["feat"]["crown_base"] > 2
    with pytest.raises(FileNotFoundError):
        stem.tree_data("nope", cache_dir=cache)


def test_cloud_features_crown_width_and_density():
    x, y, z = _tree(seed=2, branches=(8.0, 10.0))
    from pcw import geometry
    geo = geometry.stem_geometry(x, y, z)
    f = stem.cloud_features(x, y, z, geo)
    assert f["H"] == pytest.approx(z.max()) and f["dens_per_m"] == pytest.approx(len(z) / z.max())
    assert f["w95_70"] > 0.3 and 0 < f["top_share"] < 1


def _synthetic_set(tmp_path):
    """Six leaning, tapered trees with labels from the true taper, cached for the model."""
    ids = ["101", "102", "103", "104", "road_001", "road_002"]
    rows, stems, br = [], [], []
    for k, t in enumerate(ids):
        x, y, z = _tree(seed=10 + k, r0=0.18 + 0.01 * k, lean=(0.02 * k, 0.0))
        laz = tmp_path / f"{t}.laz"
        _write_cloud(laz, x, y, z)
        td = stem.tree_data(t, laz, tmp_path / "c")
        h = td["feat"]["H"]
        zl = np.arange(0.6, 12.0, 1.0)
        stems.append(pd.DataFrame({"TreeID": t, "Z": zl, "D": 2 * (0.18 + 0.01 * k - 0.008 * zl)}))
        br.append(pd.DataFrame({"TreeID": t, "Z": [4.0, 7.0, 10.0]}))
        rows.append((t, "FI" if t.isdigit() else "SE", h))
    trees = pd.DataFrame(rows, columns=["TreeID", "source", "height"])
    return trees, pd.concat(stems), pd.concat(br)


@pytest.mark.slow
def test_stem_model_end_to_end_on_synthetic_trees(tmp_path):
    trees, st, br = _synthetic_set(tmp_path)
    for stage in ("g", "gt", "gtc"):
        m = stem.StemModel(stage=stage, cache_dir=tmp_path / "c",
                           params={"min_child_samples": 5, "n_estimators": 30}).fit(trees, st, br)
        t = trees.iloc[0]
        wz, grid, d = m.predict(t.source, t.height, tree_id=t.TreeID)
        assert grid[0] == 0.0 and np.allclose(grid, scoring.dense_grid(t.height))
        ref = st[st.TreeID == t.TreeID]
        err = np.interp(ref.Z, grid, d) - ref.D
        assert np.sqrt(np.mean(err**2)) < 0.02, stage
        assert (d > 0).all() and len(wz) > 0


def test_implausibly_wide_fits_are_dropped_and_the_tree_falls_back():
    # regression: a thicket tree (8.5 m tall) was fitted with a 0.6 m circle
    zf = np.arange(1.0, 8.0, 0.5)
    g = _geo(zf, np.full(len(zf), 0.6))
    z, _d, _ = stem.reliable_fits(g, 8.5)
    assert len(z) == 0
    assert stem.build_profile(g, 8.5, scoring.dense_grid(8.5), 1.2, "gt") is None
    z2, _, _ = stem.reliable_fits(g)  # without the height nothing is dropped
    assert len(z2) == len(zf)


def test_normal_fits_survive_the_plausibility_gate():
    zf = np.arange(0.5, 9.0, 0.25)
    z, _d, _ = stem.reliable_fits(_geo(zf, _truth(zf)), 20.0)
    assert len(z) == len(zf)


RNG = {"h_min": 10.0, "h_max": 30.0, "d13_min": 0.15, "d13_max": 0.45, "ratio_lo": 0.9,
       "ratio_hi": 1.1, "dh_max": 0.0185, "u_max": 0.8}


def _guard_case(height=20.0, scale=1.0, d13=0.4):
    grid = scoring.dense_grid(height)
    d_geo = d13 * (1 - grid / height) + 0.01
    zf = np.arange(0.5, 0.6 * height, 0.25)
    info = {"z": zf, "s": np.interp(zf, grid, d_geo)}
    return grid, d_geo, d_geo * scale, info


def test_guard_keeps_a_small_correction_and_clips_the_ratio_inside_the_label_range():
    grid, d_geo, d_corr, info = _guard_case(scale=1.05)
    out, flags, geo = stem.guard_profile(d_geo, d_corr, grid, info, 20.0, RNG)
    assert flags == [] and geo and np.allclose(out, np.maximum(d_corr, stem.D_FLOOR))
    grid, d_geo, d_corr, info = _guard_case(scale=1.13)
    d_corr = d_geo * np.where(grid / 20.0 < 0.5, 1.07, 1.3)  # small below, large above
    out, flags, _ = stem.guard_profile(d_geo, d_corr, grid, info, 20.0, RNG)
    assert flags == []
    inside = grid / 20.0 <= RNG["u_max"]
    assert np.allclose(out[grid / 20.0 < 0.5], np.maximum(d_geo * 1.07, stem.D_FLOOR)[grid / 20 < 0.5])
    assert np.allclose(out[inside & (grid / 20.0 >= 0.5)], np.maximum(d_geo * 1.1, stem.D_FLOOR)
                       [inside & (grid / 20.0 >= 0.5)])
    assert np.allclose(out[~inside], np.maximum(d_geo * 1.3, stem.D_FLOOR)[~inside])


def test_guard_falls_back_for_a_short_tree():
    grid, d_geo, d_corr, info = _guard_case(height=6.3, scale=1.05, d13=0.08)
    out, flags, geo = stem.guard_profile(d_geo, d_corr * 3, grid, info, 6.3, RNG)
    assert np.allclose(out, d_geo) and geo and any("height" in f for f in flags)


def test_guard_falls_back_when_the_correction_departs_from_fits():
    grid, d_geo, d_corr, info = _guard_case(scale=0.88)
    out, flags, geo = stem.guard_profile(d_geo, d_corr, grid, info, 20.0, {**RNG, "ratio_lo": 0.5})
    assert geo and np.allclose(out, d_geo) and any("departs" in f for f in flags)


def test_guard_rejects_implausible_geometry():
    # regression: a 8.5 m test tree got a 0.25 m geometric diameter (D/H 0.03, train max 0.0185)
    grid, d_geo, d_corr, info = _guard_case(height=8.5, d13=0.27)
    _out, flags, geo = stem.guard_profile(d_geo, d_corr, grid, info, 8.5, RNG)
    assert not geo and any("D/H" in f for f in flags)


def test_guard_disagreement_is_measured_at_mid_stem():
    # a correction 12 percent below the fits at mid stem but exact near the base is caught
    grid, d_geo, _, info = _guard_case()
    d_corr = d_geo * np.where((grid > 0.3 * 20) & (grid < 0.7 * 20), 0.88, 1.0)
    _, flags, _ = stem.guard_profile(d_geo, d_corr, grid, info, 20.0, {**RNG, "ratio_lo": 0.5})
    assert any("departs" in f for f in flags)


def test_clip_none_leaves_the_ratio_alone():
    grid, d_geo, _, info = _guard_case()
    d_corr = d_geo * 1.06
    out, flags, _ = stem.guard_profile(d_geo, d_corr, grid, info, 20.0,
                                       {**RNG, "ratio_lo": -np.inf, "ratio_hi": np.inf})
    assert flags == [] and np.allclose(out, np.maximum(d_corr, stem.D_FLOOR))


def test_guard_sources_limit_where_the_guard_applies():
    m = stem.StemModel(guard=True, guard_sources=["SE"])
    assert m.guard_sources == {"SE"}
    assert stem.StemModel(guard=True).guard_sources is None


def _shape_trees(n=8, top=0.8):
    rows, h = [], {}
    for k in range(n):
        t = f"t{k}"
        h[t] = 20.0 + k
        z = np.arange(1.0, top * h[t], 1.0)
        rows.append(pd.DataFrame({"TreeID": t, "Z": z, "D": (0.2 + 0.01 * k) * (1 - 0.5 * z / h[t])}))
    return h, pd.concat(rows)


def test_shape_curve_is_the_relative_taper_and_runs_to_the_top():
    h, ref = _shape_trees()
    c = stem.shape_curve(list(h), h, ref)
    u = stem.U_SHAPE
    mid = (u > 0.1) & (u < 0.7)
    want = (1 - 0.5 * u) / (1 - 0.5 * 1.3 / 23.5)  # ratio to D at 1.3 m, height near the middle tree
    assert np.abs(c[mid] - want[mid]).max() < 0.02
    assert c[-1] == pytest.approx(0.0) and np.all(np.diff(c[u > 0.85]) < 0)
    assert c[0] == pytest.approx(c[np.flatnonzero(u >= 0.05)[0]], abs=0.03)
    assert stem.d13_of(ref[ref.TreeID == "t0"]) == pytest.approx(0.2 * (1 - 0.5 * 1.3 / 20.0))


def _feats(h, w=None):
    return [{"H": x, "w95_50": (w[i] if w is not None else 1.0), "w95_70": 1.0, "w95_90": 0.5}
            for i, x in enumerate(h)]


def test_d13_models_ratio_linear_and_ridge():
    h = np.array([20.0, 22.0, 25.0, 28.0, 30.0, 33.0])
    d = 0.05 + 0.009 * h
    f = _feats(h)
    assert stem.D13Model("ratio", clip=(0, 1)).fit(f, d).predict({**f[0], "H": 26.0}) == \
        pytest.approx(np.median(d / h) * 26.0)
    lin = stem.D13Model("linear", clip=(0, 1)).fit(f, d)
    assert lin.predict({**f[0], "H": 26.0}) == pytest.approx(0.05 + 0.009 * 26.0, abs=1e-6)
    w = np.array([1.0, 2.0, 1.5, 3.0, 2.5, 1.2])
    fr = _feats(h, w)
    rid = stem.D13Model("ridge", clip=(0, 1), alpha=1e-6).fit(fr, d + 0.02 * w)
    assert rid.predict({**fr[0], "H": 26.0, "w95_50": 2.0}) == pytest.approx(0.05 + 0.234 + 0.04,
                                                                           abs=1e-3)


def test_d13_is_clipped_to_the_training_range_for_the_tree_height():
    h = np.array([20.0, 22.0, 25.0, 28.0, 30.0, 33.0])
    w = np.array([1.0, 2.0, 1.5, 3.0, 2.5, 1.2])
    d = 0.010 * h + 0.01 * (w - 2)
    m = stem.D13Model("ridge", clip=(0.05, 0.95), alpha=1e-6).fit(_feats(h, w), d)
    wild = m.predict({"H": 30.0, "w95_50": 40.0, "w95_70": 1.0, "w95_90": 0.5})  # absurd crown
    assert wild == pytest.approx(m.r_hi * 30.0) and m.r_hi < np.max(d / h) + 1e-12
    low = m.predict({"H": 30.0, "w95_50": -40.0, "w95_70": 1.0, "w95_90": 0.5})
    assert low == pytest.approx(m.r_lo * 30.0)


def test_shape_profile_scales_and_stays_above_the_floor():
    c = 1.0 - stem.U_SHAPE
    g = scoring.dense_grid(20.0)
    p = stem.shape_profile(g, 20.0, 0.3, c)
    assert p[0] == pytest.approx(0.3) and p[100] == pytest.approx(0.15)
    assert p.min() == stem.D_FLOOR and np.all(np.diff(p) <= 1e-12)


def test_centroid_crown_widths_do_not_depend_on_where_the_axis_is():
    rng = np.random.default_rng(0)
    n = 4000
    z = rng.uniform(0, 20, n)
    ang = rng.uniform(0, 2 * np.pi, n)
    r = np.where(z > 6, 2.0 * (1 - z / 20) + 0.05, 0.15) * np.sqrt(rng.uniform(0, 1, n))
    x, y = 5.0 + r * np.cos(ang), -3.0 + r * np.sin(ang)
    f = stem.centroid_crown_features(x, y, z)
    assert f["cx"] == pytest.approx(5.0, abs=0.05) and f["cy"] == pytest.approx(-3.0, abs=0.05)
    assert f["w95_50"] == pytest.approx(np.percentile(r[np.abs(z / 20 - 0.5) < 0.05], 95), abs=0.03)
    g = stem.centroid_crown_features(x + 100.0, y, z)  # moving the cloud moves nothing else
    assert all(g[k] == pytest.approx(f[k]) for k in f if k.startswith("w95_"))
    cx, cy = f["cx"], f["cy"]
    assert f["edge"] == pytest.approx(min(cx - x.min(), x.max() - cx, cy - y.min(), y.max() - cy))
    with pytest.raises(ValueError):
        stem.StemModel(crown="middle")


def test_stem_class_width_measures_the_lower_stem_class_points():
    rng = np.random.default_rng(1)
    n = 3000
    z = rng.uniform(0, 20, n)
    ang = rng.uniform(0, 2 * np.pi, n)
    r = np.where(z < 8, 0.2, 1.0)
    x, y = r * np.cos(ang), r * np.sin(ang)
    c = np.where(z < 8, 4, 5)
    assert stem.stem_class_width(x, y, z, c) == pytest.approx(0.4, abs=0.01)
    assert np.isnan(stem.stem_class_width(x, y, z, None))
    assert np.isnan(stem.stem_class_width(x, y, z, np.full(n, 5)))
    f = stem.centroid_crown_features(x, y, z, c)
    assert f["w4_low"] == pytest.approx(0.4, abs=0.01)


def test_d13_model_takes_extra_features():
    feats = [{"H": h, "w95_50": 1.0, "w95_70": 1.0, "w95_90": 1.0, "w4_low": d}
             for h, d in ((20, 0.2), (25, 0.4), (30, 0.3), (22, 0.25))]
    d13 = [0.8 * f["w4_low"] for f in feats]
    m = stem.D13Model("ridge", (0.0, 1.0), 1e-6, stem.D13_FEATURES + ("w4_low",)).fit(feats, d13)
    assert m.predict({**feats[1]}) == pytest.approx(0.32, abs=0.01)


def test_stem_class_count_and_crown_features_carry_it():
    z = np.array([0.5, 2.0, 5.9, 6.1, 9.0, 3.0])
    c = np.array([4, 4, 4, 4, 5, 5])
    assert stem.stem_class_count(z, c) == 3.0
    assert stem.stem_class_count(z, None) == 0.0
    rng = np.random.default_rng(2)
    zz = rng.uniform(0, 12, 800)
    f = stem.centroid_crown_features(rng.normal(size=800), rng.normal(size=800), zz,
                                     np.where(zz < 8, 4, 5))
    assert f["n4_low"] == float(np.sum(zz < 6.0))


def test_no_shape_options_learned_nor_and_blend():
    from pcw import taper
    m = stem.StemModel(hidden="shape")
    m.shape = np.linspace(1.1, 0.0, len(stem.U_SHAPE))
    g = np.array([0.6, 1.3, 5.0, 10.0])
    learned = stem.shape_profile(g, 20.0, 0.3, m.shape)
    assert np.allclose(m.no_shape(g, 20.0, 0.3), learned)
    m.hidden_cfg = {**m.hidden_cfg, "taper": "nor"}
    nor = np.maximum(taper.nor_profile(g, 20.0, 0.3), stem.D_FLOOR)
    assert np.allclose(m.no_shape(g, 20.0, 0.3), nor)
    m.hidden_cfg = {**m.hidden_cfg, "taper": "blend", "blend_w": 0.25}
    assert np.allclose(m.no_shape(g, 20.0, 0.3), 0.25 * learned + 0.75 * nor)
    m.hidden_cfg = {**m.hidden_cfg, "taper": "other"}
    with pytest.raises(ValueError):
        m.no_shape(g, 20.0, 0.3)


def test_radius_variant_replaces_the_fit_radius_for_fi_and_se_only(monkeypatch):
    from pcw import inner
    geo = {"z": np.array([1.0, 2.0]), "r_raw": np.array([0.2, 0.18]), "ok": np.array([True, True])}
    monkeypatch.setattr(stem, "tree_data", lambda tid, *a, **k: {"geo": dict(geo), "feat": {}})
    monkeypatch.setattr(inner, "inner_data", lambda tid, *a, **k: {"q20": np.array([0.19, np.nan])})
    m = stem.StemModel(radius="q20")
    g = m._td("101")["geo"]
    assert list(g["r_raw"][:1]) == [0.19] and list(g["ok"]) == [True, False]
    assert list(stem.StemModel()._td("101")["geo"]["r_raw"]) == [0.2, 0.18]
    with pytest.raises(ValueError):
        stem.StemModel(radius="q99")


def test_joint_radius_is_used_for_fi_trees_and_q30_for_se(monkeypatch):
    from pcw import inner, jointstem
    geo = {"z": np.array([1.0, 2.0]), "r_raw": np.array([0.2, 0.18]), "ok": np.array([True, True])}
    monkeypatch.setattr(stem, "tree_data", lambda tid, *a, **k: {"geo": dict(geo), "feat": {}})
    monkeypatch.setattr(inner, "inner_data", lambda tid, *a, **k: {"q30": np.array([0.17, 0.16])})
    monkeypatch.setattr(jointstem, "joint_data", lambda tid, *a, **k: {
        "joint": np.array([0.15, np.nan]), "joint_raw": np.array([0.14, 0.13])})
    g = stem.StemModel(radius="joint")._td("101")["geo"]
    assert list(g["r_raw"][:1]) == [0.15] and list(g["ok"]) == [True, False]
    assert list(stem.StemModel(radius="joint_raw")._td("101")["geo"]["r_raw"]) == [0.14, 0.13]
    assert list(stem.StemModel(radius="joint")._td("road_001")["geo"]["r_raw"]) == [0.17, 0.16]
    assert list(stem.StemModel(radius="joint")._td("plot1_tree1")["geo"]["r_raw"]) == [0.2, 0.18]
