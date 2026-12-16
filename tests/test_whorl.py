import numpy as np
import pandas as pd
import pytest

from pcw import geometry, whorl
from test_geometry import _tree
from test_stem import _write_cloud


def _wd(seed=0, branches=(4.0, 6.5, 9.0)):
    x, y, z = _tree(seed=seed, branches=branches)
    geo = geometry.stem_geometry(x, y, z)
    return whorl.histograms(x, y, z, geo), z


def test_histograms_count_every_point_in_range_and_sectors_are_a_subset():
    wd, z = _wd()
    assert wd["hist_s"].shape[0] == int(np.ceil(z.max() / whorl.DZ)) + 1
    assert wd["hist_sec"].sum() <= wd["hist_s"].sum() <= len(z)
    assert wd["hist_s"].sum() > 0.9 * len(z)


def _attached(seed=0, branches=(4.0, 6.5, 9.0)):
    """Stem of radius about 0.15 m with branches that leave from the stem surface."""
    x, y, z = _tree(seed=seed, branches=(), lean=(0.0, 0.0))
    rng = np.random.default_rng(seed)
    xs, ys, zs = [x], [y], [z]
    for b in branches:
        a, rb = rng.uniform(0, 2 * np.pi, 3000), 0.17 + rng.exponential(0.3, 3000)
        xs.append(rb * np.cos(a)), ys.append(rb * np.sin(a)), zs.append(rng.normal(b, 0.01, 3000))
    x, y, z = map(np.concatenate, (xs, ys, zs))
    return whorl.histograms(x, y, z, geometry.stem_geometry(x, y, z))


def test_branch_signal_peaks_at_the_whorls():
    wd = _attached()
    sig = whorl.branch_signal(wd)
    for b in (4.0, 6.5, 9.0):
        i = int(b / whorl.DZ)
        assert sig[i] > 5 * np.median(sig)


def test_features_shape_finite_and_height_columns_optional():
    wd, _ = _wd()
    a = whorl.features(wd, "FI", use_height=True)
    b = whorl.features(wd, "FI", use_height=False)
    assert len(a) == len(wd["hist_s"]) and set(whorl.HEIGHT_FEATURES) <= set(a.columns)
    assert not set(whorl.HEIGHT_FEATURES) & set(b.columns)
    assert np.isfinite(b.drop(columns=[c for c in b.columns if c.startswith("contrast")])
                       .to_numpy()).all()


def test_features_do_not_change_when_points_are_shuffled():
    x, y, z = _tree(seed=3)
    p = np.random.default_rng(0).permutation(len(z))
    g1 = geometry.stem_geometry(x, y, z)
    a = whorl.features(whorl.histograms(x, y, z, g1), "SE", False)
    b = whorl.features(whorl.histograms(x[p], y[p], z[p], g1), "SE", False)
    pd.testing.assert_frame_equal(a, b)


def test_window_sum_matches_a_direct_sum():
    a = np.arange(10, dtype=float)
    w = whorl.window_sum(a, 2)
    assert w[5] == a[3:8].sum() and w[0] == a[0:3].sum() and w[9] == a[7:10].sum()


def test_soft_target_is_one_at_labels_and_falls_off():
    zc = np.arange(0, 1, 0.01) + 0.005
    y = whorl.soft_target(zc, [0.505], 0.02)
    assert y.max() == pytest.approx(1.0) and y[0] < 1e-6
    assert whorl.soft_target(zc, [], 0.02).sum() == 0


def test_pick_peaks_threshold_and_spacing():
    s = np.zeros(100)
    s[[20, 25, 60]] = [0.9, 0.8, 0.5]
    assert list(whorl.pick_peaks(s, 0.4, 0.10)) == [20, 60]
    assert list(whorl.pick_peaks(s, 0.4, 0.04)) == [20, 25, 60]
    assert list(whorl.pick_peaks(s, 0.6, 0.04)) == [20, 25]
    assert len(whorl.pick_peaks(np.zeros(10), 0.1, 0.1)) == 0


def test_refine_recovers_a_sub_bin_peak():
    zc = (np.arange(200) + 0.5) * whorl.DZ
    true = 1.0037
    curve = np.exp(-0.5 * ((zc - true) / 0.02) ** 2)
    i = int(np.argmax(curve))
    assert abs(whorl.refine([i], curve)[0] - true) < 0.0015
    assert abs(whorl.refine_on_signal([i - 2], curve)[0] - true) < 0.0015


def _set(tmp_path):
    from pcw import stem
    ids = ["101", "102", "103", "104", "105", "road_001", "road_002", "west_001"]
    rows, st, br = [], [], []
    for k, t in enumerate(ids):
        lv = (3.0 + 0.1 * k, 5.5 + 0.1 * k, 8.0 + 0.1 * k, 10.5)
        x, y, z = _tree(seed=20 + k, branches=lv)
        laz = tmp_path / f"{t}.laz"
        _write_cloud(laz, x, y, z)
        whorl.whorl_data(t, laz, tmp_path / "w", tmp_path / "s")
        td = stem.tree_data(t, cache_dir=tmp_path / "s")
        rows.append((t, "FI" if t.isdigit() else "SE", td["feat"]["H"]))
        st.append(pd.DataFrame({"TreeID": t, "Z": [0.6, 1.3, 5.0], "D": [0.4, 0.38, 0.3]}))
        br.append(pd.DataFrame({"TreeID": t, "Z": lv}))
    return pd.DataFrame(rows, columns=["TreeID", "source", "height"]), pd.concat(st), \
        pd.concat(br)


@pytest.mark.slow
def test_whorl_model_finds_synthetic_whorls(tmp_path):
    trees, st, br = _set(tmp_path)
    m = whorl.WhorlModel(cache_dir=tmp_path / "w", inner_folds=2,
                         params={"n_estimators": 60, "min_child_samples": 20, "n_jobs": 1})
    m.fit(trees.iloc[:-1], st, br)
    t = trees.iloc[-1]
    wz, sz, sd = m.predict(t.source, t.height, tree_id=t.TreeID)
    lab = br[br.TreeID == t.TreeID].Z.to_numpy()
    err = np.abs(wz[:, None] - lab[None, :]).min(axis=0)
    assert (err < 0.05).mean() >= 0.75 and len(wz) <= 2 * len(lab)
    assert len(sz) == len(sd) and (sd > 0).all()


def _pick_reference(score, thr, gap):
    cand = whorl.local_maxima(score)
    cand = cand[score[cand] >= thr]
    order = cand[np.argsort(-score[cand], kind="stable")]
    taken = []
    for i in order:
        if all(abs(i - j) >= gap / whorl.DZ - 1e-9 for j in taken):
            taken.append(i)
    return np.sort(np.array(taken, int))


def test_fast_peak_picking_matches_the_plain_version():
    rng = np.random.default_rng(1)
    for _ in range(30):
        s = rng.random(400)
        for thr in (0.1, 0.5, 0.9):
            for gap in (0.04, 0.06, 0.1, 0.15, 0.3):
                assert np.array_equal(whorl.pick_peaks(s, thr, gap), _pick_reference(s, thr, gap))


def test_span_features_have_no_height_and_cumulative_shares_rise():
    wd = _attached()
    x = whorl.span_features(wd, crown_base=3.0)
    assert len(x) == len(wd["hist_s"]) and not set(whorl.HEIGHT_FEATURES) & set(x.columns)
    for c in ("below_branch", "below_surf"):
        v = x[c].to_numpy()
        assert np.all(np.diff(v) >= 0) and v[-1] == pytest.approx(1.0)
    assert np.isfinite(x.to_numpy()).all()
    assert x["to_crown_base"].iloc[300] == pytest.approx(3.005 - 3.0)


def test_span_target_marks_the_labelled_span_only():
    zc = (np.arange(1000) + 0.5) * whorl.DZ
    y = whorl.span_target(zc, [2.0, 5.0, 7.0], margin=0.02)
    assert y[int(1.9 / whorl.DZ)] == 0 and y[int(4.0 / whorl.DZ)] == 1 and y[int(7.1 / whorl.DZ)] == 0
    assert whorl.span_target(zc, []).sum() == 0


def test_tuning_objective_is_the_mean_f1_over_the_tolerances():
    from pcw import scoring
    lab = np.arange(1.0, 4.0, 0.3)
    zc = (np.arange(500) + 0.5) * whorl.DZ
    rng = np.random.default_rng(0)
    scores, src, rows = {}, {}, []
    for k in range(3):
        off = rng.normal(0, 0.03, len(lab))
        scores[f"t{k}"] = whorl.soft_target(zc, lab + off, 0.01) + 0.05 * rng.random(len(zc))
        src[f"t{k}"] = "FI"
        rows.append(pd.DataFrame({"TreeID": f"t{k}", "Z": lab}))
    br = pd.concat(rows)
    tols = [0.025, 0.05, 0.1]
    best = whorl.WhorlModel(tune_tols=tols)._tune(scores, src, br)["FI"]
    f1s = []
    for s in scores.values():
        z = (whorl.pick_peaks(s, best["thr"], best["gap"]) + 0.5) * whorl.DZ
        z = z[(z >= lab.min() - 0.05) & (z <= lab.max() + 0.05)]
        for tol in tols:
            c = scoring.whorl_counts(z, lab, tol)
            f1s.append(2 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"]) if c["tp"] else 0.0)
    assert best["f1_inner"] == pytest.approx(np.mean(f1s))
    one = whorl.WhorlModel(tune_tols=[0.05])._tune(scores, src, br)["FI"]
    assert one["f1_inner"] > best["f1_inner"]  # 0.025 m is harder, the mean is lower


@pytest.mark.slow
def test_whorl_model_with_span_model_runs_end_to_end(tmp_path):
    trees, st, br = _set(tmp_path)
    m = whorl.WhorlModel(cache_dir=tmp_path / "w", stem_cache=tmp_path / "s", inner_folds=2,
                         span=True, tune_scope="full", tune_tols=[0.025, 0.05, 0.1],
                         params={"n_estimators": 60, "min_child_samples": 20, "n_jobs": 1},
                         span_params={"n_estimators": 30, "min_child_samples": 20, "n_jobs": 1})
    m.fit(trees.iloc[:-1], st, br)
    t = trees.iloc[-1]
    wz, _, _ = m.predict(t.source, t.height, tree_id=t.TreeID)
    assert len(wz) >= 1 and (wz >= 0).all() and (wz <= t.height).all()


def test_ra_histogram_shape_and_rotation_moves_sectors():
    x, y, z = _tree(seed=4)
    geo = geometry.stem_geometry(x, y, z)
    ra = whorl.ra_histogram(x, y, z, geo)
    assert ra.shape == (int(np.ceil(z.max() / whorl.DZ)) + 1, len(whorl.RA_EDGES) - 1, whorl.N_SECT)
    assert ra.sum() <= len(z)
    # rotating the cloud by one sector about the axis rolls the sector counts by one
    g = geometry.axis_radius_at(geo, z)
    a = 2 * np.pi / whorl.N_SECT
    xr = g[0] + (x - g[0]) * np.cos(a) - (y - g[1]) * np.sin(a)
    yr = g[1] + (x - g[0]) * np.sin(a) + (y - g[1]) * np.cos(a)
    rot = whorl.ra_histogram(xr, yr, z, geo)
    assert np.abs(np.roll(ra, 1, axis=2) - rot).sum() < 0.02 * ra.sum()


def test_soft_span_target_ramps_at_the_edges():
    zc = (np.arange(1000) + 0.5) * whorl.DZ
    y = whorl.span_target(zc, [3.0, 6.0], margin=0.0, soft=0.2)
    assert y[int(4.5 / whorl.DZ)] > 0.99 and y[int(1.0 / whorl.DZ)] < 0.01
    assert y[int(3.0 / whorl.DZ)] == pytest.approx(0.5, abs=0.05)
    hard = whorl.span_target(zc, [3.0, 6.0], margin=0.0)
    assert set(np.unique(hard)) == {0.0, 1.0}


def test_upper_edge_span_features_are_added():
    wd = _attached()
    a = whorl.span_features(wd, 3.0)
    b = whorl.span_features(wd, 3.0, upper=True)
    extra = set(b.columns) - set(a.columns)
    assert {"top_dist", "above_all", "grad_branch_1", "outer_to_branch_1.5", "total_1.5"} == extra
    assert b["top_dist"].iloc[0] > b["top_dist"].iloc[-1] and b["above_all"].iloc[-1] < 0.01


def test_span_exponent_softens_or_hardens_the_cut():
    comp = {"lgb": np.array([0.8, 0.8]), "span": np.array([0.25, 1.0])}
    assert whorl.WhorlModel._combine(comp, 0.0, 0.5)[0] == pytest.approx(0.4)
    assert whorl.WhorlModel._combine(comp, 0.0, 2.0)[0] == pytest.approx(0.05)
    assert whorl.WhorlModel._combine(comp, 0.0, 2.0)[1] == pytest.approx(0.8)


def test_pick_top_keeps_the_k_strongest_spaced_peaks():
    s = np.zeros(100)
    s[[10, 12, 40, 70]] = [0.9, 0.95, 0.5, 0.7]
    assert list(whorl.WhorlModel.pick_top(s, 2, 0.05)) == [12, 70]
    assert list(whorl.WhorlModel.pick_top(s, 10, 0.05)) == [12, 40, 70]


def _comps_with_counts(rng, n_trees=12):
    comps, src, rows = {}, {}, []
    zc = (np.arange(1500) + 0.5) * whorl.DZ
    for k in range(n_trees):
        t = f"t{k}"
        n = int(rng.integers(10, 40))
        lab = np.sort(rng.choice(np.arange(1.0, 14.0, 0.3), n, replace=False))
        s = whorl.soft_target(zc, lab, 0.01) * 0.9 + 0.02 * rng.random(len(zc))
        comps[t] = {"lgb": s, "span": np.ones(len(zc))}
        src[t] = "FI"
        rows.append(pd.DataFrame({"TreeID": t, "Z": lab}))
    return comps, src, pd.concat(rows)


def test_count_model_predicts_the_label_count_from_model_outputs():
    comps, src, br = _comps_with_counts(np.random.default_rng(2))
    m = whorl.WhorlModel(calib="count")
    m.count_models = m._fit_counts(comps, src, br)
    err = [abs(m._n_hat(c, "FI") - (br.TreeID == t).sum()) for t, c in comps.items()]
    assert np.median(err) < 2.0


def test_count_calibrated_tuning_chooses_a_factor_near_one():
    comps, src, br = _comps_with_counts(np.random.default_rng(3))
    m = whorl.WhorlModel(calib="count")
    m.count_models = m._fit_counts(comps, src, br)
    best = m._tune(comps, src, br)["FI"]
    assert 0.8 <= best["thr"] <= 1.2 and best["f1_inner"] > 0.9


def test_cnn_weight_is_zero_for_sources_outside_cnn_sources():
    rng = np.random.default_rng(4)
    comps, src, br = _comps_with_counts(rng)
    for t in list(comps)[:6]:
        src[t] = "SE"
    for c in comps.values():
        c["cnn"] = c["lgb"][::-1].copy()  # a useless second score
    best = whorl.WhorlModel(cnn_sources=["FI"])._tune(comps, src, br)
    assert best["SE"]["w"] == 0.0


def test_lower_span_mode_only_cuts_below_the_span():
    class Span:
        def predict_proba(self, x):
            return np.c_[1 - x.p.to_numpy(), x.p.to_numpy()]

    m = whorl.WhorlModel(span=True, span_mode="lower")
    m._span_feat["t"] = pd.DataFrame({"p": [0.1, 0.9, 0.2, 0.05]})
    m._feat["t"] = pd.DataFrame({"a": [0.0] * 4})

    class Det:
        def predict(self, x):
            return np.full(len(x), 0.5)

    comp = m._components({"other": Det(), "span": Span()}, "t", "FI")
    assert np.allclose(comp["span"], [0.1, 0.9, 0.9, 0.9])
    m.span_mode = "full"
    assert np.allclose(m._components({"other": Det(), "span": Span()}, "t", "FI")["span"],
                       [0.1, 0.9, 0.2, 0.05])


def test_official_tuning_ignores_predictions_above_the_top_label():
    zc = (np.arange(1000) + 0.5) * whorl.DZ
    lab = np.array([1.0, 2.0, 3.0])
    s = whorl.soft_target(zc, np.r_[lab, 5.0, 6.0, 7.0], 0.01)  # strong peaks above the labels
    comps = {f"t{k}": {"lgb": s} for k in range(3)}
    src = {t: "FI" for t in comps}
    br = pd.concat([pd.DataFrame({"TreeID": t, "Z": lab}) for t in comps])
    off = whorl.WhorlModel(tune_scope="official")._tune(comps, src, br)["FI"]
    full = whorl.WhorlModel(tune_scope="full")._tune(comps, src, br)["FI"]
    assert off["f1_inner"] == pytest.approx(1.0) and full["f1_inner"] < 0.8


def test_per_source_decoders_and_start_cut_are_used_in_prediction():
    from pcw import decode as dec
    m = whorl.WhorlModel(decode={"NO": "smart_comb"}, start_cut=["SE"])
    m.params_by_source = {"all": {"thr": 0.5, "gap": 0.1}}
    m.start_ab = {"NO": (1.0, 0.0), "SE": (2.0, 0.0)}
    m.decoders = {"NO": {"mode": "smart_comb", "offset": 0.2, "g0": 0.5, "g1": 0.0}}
    z = m.predict_whorls("NO", 10.0, "any")
    assert np.allclose(z, dec.smart_comb(10.0, 1.2, 0.5, 0.0)) and z[0] == pytest.approx(1.2)
    m.decoders = {"NO": {"mode": "comb", "offset": -0.3, "spacing": 0.1}}
    z = m.predict_whorls("NO", 10.0, "any")
    assert np.allclose(np.diff(z), 0.1) and z[0] == pytest.approx(0.7) and z[-1] <= 10.0
    # SE: peaks below start - margin (1.7 m) are dropped
    s = np.zeros(1000)
    s[[100, 160, 400, 700]] = 0.9
    m.models = {"other": None}
    m._components = lambda models, tid, source: {"lgb": s}
    m.refine_mode = "none"
    z = m.predict_whorls("SE", 10.0, "any")
    assert np.allclose(z, [4.005, 7.005])
    z = m.predict_whorls("FI", 10.0, "any")
    assert len(z) == 4


def test_loc_features_shape_scaling_and_parabola_offset():
    s = np.exp(-0.5 * ((np.arange(100) - 50.0) / 3) ** 2)
    g = np.zeros(100)
    g[52] = 9.0
    x = whorl.loc_features(s, g, [50, 3], 4)
    k = whorl.LOC_HALF
    assert x.shape == (2, 2 * (2 * k + 1) + 3)
    assert x[0, k] == pytest.approx(1.0)  # score at the peak over the peak score
    assert x[0, 2 * k + 1 + k + 2] == pytest.approx(0.9)  # signal 9 over (max 9 + 1)
    assert x[0, -3] == pytest.approx(0.0, abs=1e-9)  # symmetric peak, no parabola offset
    assert x[0, -1] == 4 and np.isfinite(x).all()  # the edge peak is padded, not broken


def _loc_toy(n_trees=30, shift=0.04, seed=0):
    """Scores that peak shift metres below each label; the branch signal peaks at the label."""
    rng = np.random.default_rng(seed)
    comps, rows, sig = {}, [], {}
    zc = (np.arange(1500) + 0.5) * whorl.DZ
    for k in range(n_trees):
        t = f"t{k}"
        lab = np.cumsum(rng.uniform(0.3, 0.6, 25)) + 0.5
        d_s = np.abs(zc[:, None] - (lab - shift)[None, :]).min(axis=1)
        d_g = np.abs(zc[:, None] - lab[None, :]).min(axis=1)
        comps[t] = {"lgb": np.exp(-0.5 * (d_s / 0.02) ** 2)}
        sig[t] = 20 * np.exp(-0.5 * (d_g / 0.01) ** 2)
        rows.append(pd.DataFrame({"TreeID": t, "Z": lab}))
    return comps, pd.concat(rows), sig


def test_localisation_model_learns_a_systematic_offset_only_for_its_sources(monkeypatch):
    comps, br, sig = _loc_toy()
    src = {t: "SE" for t in comps}
    m = whorl.WhorlModel(refine="score", loc={"sources": ["SE"]})
    monkeypatch.setattr(m, "_signal", lambda t: sig[t])
    m.inner_comps = comps
    m.params_by_source = {"all": {"thr": 0.5, "gap": 0.2, "w": 0.0, "a": 1.0}}
    m.loc_model = m._fit_loc(src, br)
    assert m.loc_model is not None
    t = "t0"
    lab = br[br.TreeID == t].Z.to_numpy()
    s = comps[t]["lgb"]
    idx = whorl.pick_peaks(s, 0.5, 0.2)
    z = whorl.refine(idx, s)
    err_before = np.abs(z - lab).mean()
    z2 = m._localise(idx, s, z, t, "SE")
    assert err_before > 0.035 and np.abs(z2 - lab).mean() < 0.01
    np.testing.assert_array_equal(m._localise(idx, s, z, t, "FI"), z)  # FI not listed
    off = whorl.WhorlModel(refine="score")
    assert off._fit_loc(src, br) is None
    np.testing.assert_array_equal(off._localise(idx, s, z, t, "SE"), z)


def test_tree_shift_learns_a_per_tree_offset_that_the_geometry_measures(monkeypatch):
    rng = np.random.default_rng(1)
    comps, rows, delta = {}, [], {}
    zc = (np.arange(1500) + 0.5) * whorl.DZ
    for k in range(20):
        t = f"t{k}"
        delta[t] = rng.uniform(-0.03, 0.03)
        lab = np.cumsum(rng.uniform(0.3, 0.6, 25)) + 0.5
        d_s = np.abs(zc[:, None] - (lab - delta[t])[None, :]).min(axis=1)
        comps[t] = {"lgb": np.exp(-0.5 * (d_s / 0.02) ** 2)}
        rows.append(pd.DataFrame({"TreeID": t, "Z": lab}))
    br = pd.concat(rows)
    src = {t: "SE" for t in comps}
    m = whorl.WhorlModel(refine="score", loc={"sources": ["SE"], "tree_shift": True})
    monkeypatch.setattr(m, "_signal", lambda t: np.zeros(1500))
    monkeypatch.setattr(m, "_tree_offset", lambda t, z: 0.5 * delta[t])  # geometry sees half
    m.inner_comps = comps
    m.params_by_source = {"all": {"thr": 0.5, "gap": 0.2, "w": 0.0, "a": 1.0}}
    m.loc_model = m._fit_loc(src, br)
    a, b = m.shift_ab["SE"]
    assert a == pytest.approx(0.0, abs=0.003) and b == pytest.approx(2.0, abs=0.1)
    t = max(delta, key=lambda k: abs(delta[k]))
    lab = br[br.TreeID == t].Z.to_numpy()
    s = comps[t]["lgb"]
    idx = whorl.pick_peaks(s, 0.5, 0.2)
    z = whorl.refine(idx, s)
    z2 = m._localise(idx, s, z, t, "SE")
    assert np.abs(z - lab).mean() > 0.02 and np.abs(z2 - lab).mean() < 0.005
    np.testing.assert_array_equal(m._localise(idx, s, z, t, "FI"), z)


def test_tree_shift_for_a_listed_source_without_the_localisation_model(monkeypatch):
    m = whorl.WhorlModel(refine="score", loc={"sources": ["FI"], "tree_shift": ["SE"]})
    assert m._shift_sources() == {"SE"}
    m.shift_ab = {"SE": np.array([0.01, 1.0])}
    monkeypatch.setattr(m, "_tree_offset", lambda t, z: 0.02)
    z = np.array([1.0, 2.0])
    np.testing.assert_allclose(m._localise(np.array([100, 200]), np.zeros(300), z, "t", "SE"),
                               z + 0.03)
    np.testing.assert_array_equal(m._localise(np.array([100, 200]), np.zeros(300), z, "t", "NO"), z)


def _insertions_at(br):
    """Insertion tables with one strong touching cluster at every label."""
    def data(tid, cache_dir=None):
        z = np.sort(br[br.TreeID == tid].Z.to_numpy())
        tab = {k: np.zeros(len(z)) for k in whorl.insertion.FIELDS}
        tab.update(z=z, w=np.full(len(z), 5.0), touch=np.ones(len(z)))
        return tab
    return data


def test_final_positions_of_the_tuning_pass_equal_what_predict_does(monkeypatch):
    comps, br, sig = _loc_toy(n_trees=12)
    src = {t: "SE" for t in comps}
    m = whorl.WhorlModel(refine="score", loc={"sources": ["SE"], "tree_shift": True})
    monkeypatch.setattr(m, "_signal", lambda t: sig[t])
    monkeypatch.setattr(whorl.insertion, "insertion_data", _insertions_at(br))
    m.inner_comps = comps
    m.params_by_source = {"all": {"thr": 0.5, "gap": 0.2, "w": 0.0, "a": 1.0}}
    m.loc_model = m._fit_loc(src, br)
    assert m.loc_model is not None and "SE" in m.shift_ab
    m.heights = {t: 8.0 for t in comps}  # below the highest peaks, so the height cut acts
    for t in ("t0", "t5"):
        s = comps[t]["lgb"]
        cand = whorl.local_maxima(s)
        cand = cand[s[cand] >= whorl.PICK_FLOOR]
        at = m._final_positions(s, cand, comps[t], t, "SE", (m.shift_ab, m.loc_model))
        for thr, gap in ((0.5, 0.2), (0.05, 0.04), (0.8, 0.3)):
            idx = whorl.pick_peaks(s, thr, gap)
            z = m._localise(idx, s, m._positions(idx, s, t, comps[t]), t, "SE")
            np.testing.assert_allclose(at(idx), z[(z >= 0) & (z <= 8.0)], atol=1e-12)
        assert len(at(idx)) < len(idx)
        assert np.abs(at(idx) - whorl.refine(idx, s)[:len(at(idx))]).max() > 0.02  # peaks do move


def test_second_tuning_pass_scores_the_final_positions(monkeypatch):
    comps, br, _ = _loc_toy(n_trees=6, shift=0.07)  # peaks 7 cm below the labels: misses at 5 cm
    src = {t: "SE" for t in comps}
    m = whorl.WhorlModel(refine="score", tune_scope="official",
                         loc={"sources": ["FI"], "tree_shift": ["SE"]})
    monkeypatch.setattr(whorl.insertion, "insertion_data",
                        lambda tid, cache_dir=None: whorl.insertion._empty())
    m.heights = {t: 15.0 for t in comps}
    raw = m._tune(comps, src, br)["SE"]
    moved = m._tune(comps, src, br, final={t: ({"SE": np.array([0.07, 0.0])}, None)
                                           for t in comps})["SE"]
    assert raw["f1_inner"] < 0.2 and moved["f1_inner"] > 0.95


def test_cross_fitted_shift_and_localiser_never_see_the_tree_they_move(monkeypatch):
    comps, br, _ = _loc_toy(n_trees=12)
    names = {t: f"{whorl.io.SE_SITES[k % 3]}_{k:03d}" for k, t in enumerate(comps)}
    comps = {names[t]: c for t, c in comps.items()}
    br = br.assign(TreeID=br.TreeID.map(names))
    trees = pd.DataFrame({"TreeID": list(comps), "source": "SE"})
    src = dict(zip(trees.TreeID, trees.source))
    m = whorl.WhorlModel(refine="score", loc={"sources": ["SE"]})
    m.inner_comps = comps
    m.params_by_source = {"all": {"thr": 0.5, "gap": 0.2, "w": 0.0, "a": 1.0}}
    monkeypatch.setattr(m, "_fit_shift_loc", lambda peaks, src: ({}, frozenset(peaks)))
    out = m._cross_loc(trees, src, br)
    assert set(out) == set(comps)
    for t, (_, used) in out.items():
        site = t.split("_")[0]
        assert used and not any(u.split("_")[0] == site for u in used)  # inner folds are by site
    off = whorl.WhorlModel(refine="score")
    assert off._cross_loc(trees, src, br) == {t: ({}, None) for t in comps}


def test_weight_grid_for_one_and_several_net_groups():
    one = whorl.WhorlModel(cnn={"seeds": [0]})
    assert one.weight_grid([0], 1) == list(whorl.W_GRID) and one.weight_grid([], 1) == [0.0]
    assert whorl.WhorlModel(cnn={}, w_step=0.1).weight_grid([0], 1)[:3] == [0.0, 0.1, 0.2]
    two = whorl.WhorlModel(cnn=[{"seeds": [0]}, {"seeds": [1]}])
    g = two.weight_grid([0, 1], 2)
    assert len(g) == 15 and (0.0, 0.0) in g and (0.25, 0.75) in g and (1.0, 0.0) in g
    assert all(sum(w) <= 1 + 1e-9 for w in g)
    assert two.weight_grid([1], 2) == [(0.0, v) for v in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert len(whorl.WhorlModel(cnn=[{}, {}, {}], w_step=0.5).weight_grid([0, 1, 2], 3)) == 10


def test_combine_with_one_weight_per_net_group():
    comp = {"lgb": np.array([1.0, 0.0]), "cnn": np.array([0.0, 1.0]), "cnn1": np.array([0.5, 0.5]),
            "span": np.array([1.0, 0.5])}
    np.testing.assert_allclose(whorl.WhorlModel._combine(comp, [0.25, 0.5]),
                               np.array([0.25 + 0.25, (0.25 + 0.25) * 0.5]))
    np.testing.assert_allclose(whorl.WhorlModel._combine(comp, 0.5), [0.5, 0.25])
    one = {"lgb": comp["lgb"], "cnn": comp["cnn"]}
    assert (whorl.WhorlModel._combine(one, 0.25) == 0.75 * one["lgb"] + 0.25 * one["cnn"]).all()


def test_tuning_gives_weight_to_the_useful_net_group_and_respects_group_sources():
    rng = np.random.default_rng(5)
    comps, src, br = _comps_with_counts(rng)
    for t in list(comps)[:6]:
        src[t] = "SE"
    zc = (np.arange(1500) + 0.5) * whorl.DZ
    for t, c in comps.items():
        lab = br[br.TreeID == t].Z.to_numpy()
        c["cnn"] = c["lgb"][::-1].copy()  # useless
        c["cnn1"] = whorl.soft_target(zc, lab, 0.01)  # clean
        c["lgb"] = c["lgb"] * 0.3 + 0.5 * rng.random(len(zc))  # noisy
    m = whorl.WhorlModel(cnn=[{"seeds": [0]}, {"seeds": [1], "sources": ["FI"]}])
    best = m._tune(comps, src, br)
    alone = whorl.WhorlModel()._tune({t: {"lgb": c["lgb"]} for t, c in comps.items()}, src, br)
    assert best["FI"]["w"][1] > 0 and best["FI"]["f1_inner"] > alone["FI"]["f1_inner"] + 0.05
    assert best["SE"]["w"][1] == 0.0 and len(best["SE"]["w"]) == 2
    assert m.nets[1][2] == {"FI"} and "sources" not in m.nets[1][1]


def test_cached_views_hold_the_image_and_axis_shifted_histograms(tmp_path):
    x, y, z = _tree(seed=7, branches=(4.0, 6.5))
    laz = tmp_path / "201.laz"
    _write_cloud(laz, x, y, z)
    c = tmp_path / "c"
    whorl.whorl_data("201", laz, c, tmp_path / "s")
    whorl.seq_data("201", laz, c, tmp_path / "s")
    assert whorl.cache_views("201", laz, c, tmp_path / "s") == 1 + len(whorl.AXIS_SHIFTS)
    assert whorl.cache_views("201", laz, c, tmp_path / "s") == 0
    v0 = whorl.view_data("201", 0, c, img=True)
    cnt = v0["img_cnt"]
    assert cnt.shape == (len(v0["hist_s"]), whorl.N_AZ, len(whorl.IMG_EDGES) - 1)
    assert cnt.sum() <= len(z) and cnt[..., 1:].sum() > 0
    far = cnt[..., 1:].sum(-1) > 0
    assert (v0["img_smax"][far] >= whorl.IMG_EDGES[1]).all() and (v0["img_smax"][~far] == 0).all()
    v1 = whorl.view_data("201", 1, c)
    assert v1["hist_s"].shape == v0["hist_s"].shape and v1["ra"].shape == v0["ra"].shape
    assert not np.array_equal(v1["ra"], v0["ra"])
    assert abs(int(v1["hist_s"].sum()) - int(v0["hist_s"].sum())) < 0.01 * v0["hist_s"].sum()
    with pytest.raises(FileNotFoundError):
        whorl.view_data("202", 1, c)


def test_frames_stretch_heights_keep_counts_and_match_the_plain_caches_at_scale_one(tmp_path):
    x, y, z = _tree(seed=7, branches=(4.0, 6.5))
    laz = tmp_path / "201.laz"
    _write_cloud(laz, x, y, z)
    c, s = tmp_path / "c", tmp_path / "s"
    wd, ra = whorl.whorl_data("201", laz, c, s), whorl.seq_data("201", laz, c, s)
    whorl.cache_views("201", laz, c, s)
    assert whorl.cache_frames("201", laz, [1.0, 1.6], c, s) == 2 * (1 + len(whorl.AXIS_SHIFTS))
    assert whorl.cache_frames("201", laz, [1.0, 1.6], c, s) == 0
    f1, f16 = whorl.frame_data("201", 0, 1.0, c), whorl.frame_data("201", 0, 1.6, c)
    np.testing.assert_array_equal(f1["hist_s"], wd["hist_s"])
    np.testing.assert_array_equal(f1["ra"], ra)
    np.testing.assert_array_equal(f1["img_cnt"], whorl.view_data("201", 0, c, img=True)["img_cnt"])
    np.testing.assert_array_equal(whorl.frame_data("201", 2, 1.0, c)["ra"],
                                  whorl.view_data("201", 2, c)["ra"])
    n = len(wd["hist_s"])
    assert abs(len(f16["hist_s"]) - 1.6 * n) <= 2
    assert f16["hist_s"].sum() == wd["hist_s"].sum() and f16["ra"].sum() == ra.sum()
    # the branch whorl at 6.5 m sits at 6.5 * 1.6 m of the stretched tree
    sig1, sig16 = whorl.branch_signal(f1), whorl.branch_signal(f16)
    lo, hi = int(6.0 / whorl.DZ), int(7.0 / whorl.DZ)
    p1 = lo + np.argmax(sig1[lo:hi])
    p16 = int(1.6 * lo) + np.argmax(sig16[int(1.6 * lo):int(1.6 * hi)])
    assert abs(p16 - 1.6 * p1) <= 4
    assert f16["r_grid"][int(1.6 * 300)] == pytest.approx(f1["r_grid"][300], rel=0.02)
    assert "rel_cnt" in f1 and "rel_cnt" not in whorl.view_data("201", 0, c, img=True)
    with pytest.raises(FileNotFoundError):
        whorl.frame_data("201", 0, 1.3, c)


def test_period_from_the_branch_signal_and_tree_scale(monkeypatch):
    n = 2000
    hist = np.zeros((n, len(whorl.S_EDGES) - 1), np.int32)
    j = int(np.searchsorted(whorl.S_EDGES, 0.02))
    rng = np.random.default_rng(0)
    hist[:, j] = rng.poisson(3.0, n)
    hist[50::25, j] += 60  # a whorl every 0.25 m
    wd = {"hist_s": hist}
    assert whorl.period(wd) == pytest.approx(0.25, abs=0.015)
    assert np.isnan(whorl.period({"hist_s": np.zeros((300, len(whorl.S_EDGES) - 1), np.int32)}))
    monkeypatch.setattr(whorl, "whorl_data", lambda tid, cache_dir=None: wd)
    monkeypatch.setattr(whorl, "_PERIODS", {})
    assert whorl.tree_scale("a", "SE", {"SE": "period"}) == pytest.approx(whorl.PERIOD_REF / 0.25,
                                                                         abs=0.06)
    assert whorl.tree_scale("a", "SE", {"SE": 1.6}) == 1.6
    assert whorl.tree_scale("a", "FI", {"SE": 1.6}) == 1.0 and whorl.tree_scale("a", "FI", None) == 1.0
    monkeypatch.setattr(whorl, "PERIOD_REF", 10.0)
    monkeypatch.setattr(whorl, "_PERIODS", {})
    assert whorl.tree_scale("a", "SE", {"SE": "period"}) == whorl.SCALE_RANGE[1]


def test_a_curve_of_a_stretched_tree_is_read_back_at_the_tree_rows():
    v = np.zeros(480)
    v[320] = 1.0  # row 320 of the tree stretched by 1.6 is row 200 of the tree
    back = whorl.to_base_grid(v, 300, 1.6)
    assert len(back) == 300 and back.argmax() == 200
    np.testing.assert_allclose(whorl.to_base_grid(np.arange(300.0), 300, 1.0), np.arange(300.0))


def test_span_cut_only_for_the_listed_sources(monkeypatch):
    m = whorl.WhorlModel(span=True, span_mode="lower", span_sources=["FI"])
    monkeypatch.setattr(m, "_x", lambda tid, source: np.zeros((5, 1)))
    monkeypatch.setattr(m, "_span_prob", lambda sm, tid, source=None: np.array([0.0, 0.2, 1.0, 0.5, 0.5]))

    class Det:
        def predict(self, x):
            return np.full(len(x), 0.7)
    models = {"other": Det(), "span": object()}
    fi = m._components(models, "101", "FI")
    se = m._components(models, "road_001", "SE")
    assert np.allclose(fi["span"], [0.0, 0.2, 1.0, 1.0, 1.0]) and "span" not in se
    assert np.allclose(m._combine(se), 0.7)


def test_span_guard_clips_features_to_the_training_range_of_the_source():
    import pandas as pd

    from pcw import whorl as w
    xs = {"a": pd.DataFrame({"f": [0.0, 1.0], "g": [5.0, np.nan]}),
          "b": pd.DataFrame({"f": [2.0, 3.0], "g": [6.0, 7.0]}),
          "c": pd.DataFrame({"f": [10.0, 20.0], "g": [0.0, 0.0]})}
    r = w.span_ranges(xs, {"a": "SE", "b": "SE", "c": "FI"})
    assert r["SE"][0]["f"] == 0.0 and r["SE"][1]["f"] == 3.0 and r["SE"][0]["g"] == 5.0

    class M:
        span_range_ = r

    x = pd.DataFrame({"f": [-1.0, 1.5, 9.0], "g": [np.nan, 100.0, 6.5]})
    got = w.clip_span(x, M, "SE")
    assert got.f.tolist() == [0.0, 1.5, 3.0] and np.isnan(got.g[0]) and got.g[1] == 7.0
    assert w.clip_span(x, M, "NO") is x and w.clip_span(x, object(), "SE") is x


def test_keep_inner_keeps_the_inner_models_that_made_the_inner_scores(tmp_path):
    trees, st, br = _set(tmp_path)
    m = whorl.WhorlModel(cache_dir=tmp_path / "w", inner_folds=2,
                         params={"n_estimators": 30, "min_child_samples": 20, "n_jobs": 1})
    m.fit(trees, st, br)
    assert m.inner_models == []  # off by default
    m.keep_inner = True
    m.fit(trees, st, br)
    assert len(m.inner_models) == 2
    va = [t for ids, _ in m.inner_models for t in ids]
    assert sorted(va) == sorted(trees.TreeID)
    src = dict(zip(trees.TreeID, trees.source))
    for ids, models in m.inner_models:
        for t in ids:
            np.testing.assert_array_equal(m._components(models, t, src[t])["lgb"], m.inner_comps[t]["lgb"])
