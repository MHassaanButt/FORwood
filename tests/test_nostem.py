import numpy as np
import pandas as pd
import pytest

from pcw import decode, nostem, stem


def _rows(res_top, n_trees=40):
    u = np.linspace(0.0, 1.0, 41)
    return pd.concat([pd.DataFrame({"TreeID": f"plot{i}_tree1", "u": u,
                                    "res": np.where(u >= 0.78, res_top, 0.3)})
                      for i in range(n_trees)], ignore_index=True)


def test_top_correction_learns_a_top_offset_and_leaves_the_rest():
    c = nostem.TopCorrection().fit(_rows(-0.02))
    shrink = 40 / (40 + nostem.TOP_SHRINK)
    assert np.allclose(c.values[2:], -0.02 * shrink)
    assert np.all(c.delta([0.0, 0.5, 0.74]) == 0.0)  # residuals below the top quarter are ignored
    assert c.delta([0.9])[0] == pytest.approx(-0.02 * shrink)
    d = c.apply(np.array([1.0, 19.0]), np.array([0.2, 0.01]), 20.0)
    assert d[0] == 0.2 and d[1] == stem.D_FLOOR


def test_top_correction_shrinks_knots_seen_on_few_trees():
    few = nostem.TopCorrection().fit(_rows(-0.02, n_trees=2))
    many = nostem.TopCorrection().fit(_rows(-0.02, n_trees=40))
    assert abs(few.values[-1]) < abs(many.values[-1])
    assert nostem.TopCorrection().fit(_rows(0.0)).values == pytest.approx(np.zeros(5))


class _Fixed:
    def __init__(self, d):
        self.d = d

    def predict(self, source, height, tree_id=None):
        z = np.arange(0.0, height + 1e-9, 0.5)
        return None, z, np.full(len(z), self.d)


def test_profiles_of_the_mean_and_the_corrected_candidate():
    top = nostem.TopCorrection()
    top.values = np.array([0.0, 0.0, 0.0, 0.0, -0.01])
    fitted = {"a": _Fixed(0.2), "b": _Fixed(0.3), "current": _Fixed(0.1), "top": top}
    z, d = nostem.profile(fitted, "c", "plot1_tree1", 10.0)
    assert np.allclose(d, 0.25)
    z, d = nostem.profile(fitted, "d", "plot1_tree1", 10.0)
    assert np.allclose(d[z < 7.5], 0.3) and d[-1] == pytest.approx(0.29)
    with pytest.raises(ValueError):
        nostem.profile(fitted, "e", "plot1_tree1", 10.0)


def test_replace_no_rows_swaps_only_the_no_trees():
    base = pd.DataFrame({"TreeID": ["101", "101", "plot1_tree2", "plot1_tree2", "west_001"],
                         "Z": [0.0, 0.1, 0.0, 0.1, 0.0], "D": [0.3, 0.29, 0.4, 0.39, 0.2]})
    new = pd.DataFrame({"TreeID": ["plot1_tree2"] * 3, "Z": [0.0, 0.1, 0.2],
                        "D": [0.5, 0.49, 0.48]})
    out = nostem.replace_no_rows(base, new)
    assert list(out.TreeID) == ["101", "101", "plot1_tree2", "plot1_tree2", "plot1_tree2",
                                "west_001"]
    keep = out[out.TreeID != "plot1_tree2"].to_csv(index=False)
    assert keep == base[base.TreeID != "plot1_tree2"].to_csv(index=False)
    assert list(out[out.TreeID == "plot1_tree2"].D) == [0.5, 0.49, 0.48]
    with pytest.raises(ValueError):
        nostem.replace_no_rows(base, new.assign(TreeID="plot9_tree9"))


def test_full_train_smart_comb_at_the_minimum_gap_is_the_plain_comb():
    """Why the NO whorls of full_v10 equal full_v8: with g0 at the minimum gap and a falling slope
    the smart comb is the 0.10 m comb from the same start."""
    for h, st in ((21.15, 1.1155), (32.15, 1.6004)):
        a = decode.smart_comb(h, st, decode.GMIN, -0.1)
        b = decode.comb_at(h, st, decode.COMB_SPACING)
        assert np.allclose(a, b)


def test_c4_uses_the_class_model_and_falls_back_for_trees_it_cannot_measure(monkeypatch):
    fitted = {"c4_model": _Fixed(0.40), "current_centroid": _Fixed(0.20), "c4_min_n4": 100.0}
    data = {"plot1_tree1": {"n4_low": 500.0, "w4_low": 0.3},   # measurable
            "plot1_tree2": {"n4_low": 99.0, "w4_low": 0.3},    # fewer points than any training tree
            "plot1_tree3": {"n4_low": 100.0, "w4_low": 0.3},   # exactly the training minimum
            "plot1_tree4": {"n4_low": 900.0, "w4_low": float("nan")}}  # no slice with a width
    monkeypatch.setattr(nostem.stem_mod, "crown_data", lambda tid, *a, **k: data[tid])
    got = {t: nostem.c4_fallback(fitted, t) for t in data}
    assert got == {"plot1_tree1": False, "plot1_tree2": True, "plot1_tree3": False,
                   "plot1_tree4": True}
    assert np.allclose(nostem.profile(fitted, "c4", "plot1_tree1", 10.0)[1], 0.40)
    assert np.allclose(nostem.profile(fitted, "c4", "plot1_tree2", 10.0)[1], 0.20)
    assert np.allclose(nostem.profile(fitted, "c4", "plot1_tree4", 10.0)[1], 0.20)
    assert nostem.n4_low("plot1_tree2") == 99.0


def test_c4_threshold_is_the_training_minimum_of_the_no_trees(monkeypatch):
    class Stub:
        pass
    monkeypatch.setattr(nostem, "_fit_hidden", lambda name, trees, labels: Stub())
    monkeypatch.setattr(nostem, "fit_top_correction", lambda trees, labels: Stub())
    counts = {"plot1_tree1": 800.0, "plot1_tree2": 350.0, "plot2_tree1": 1200.0}
    monkeypatch.setattr(nostem.stem_mod, "crown_data", lambda tid, *a, **k: {"n4_low": counts[tid]})
    trees = pd.DataFrame({"TreeID": [*counts, "101"], "source": ["NO", "NO", "NO", "FI"]})
    assert nostem.fit_candidates(trees, {})["c4_min_n4"] == 350.0


def test_c4_offset_is_minus_the_weighted_mean_error_out_of_fold(monkeypatch):
    class Flat:
        def predict(self, source, height, tree_id=None):
            z = np.arange(0.0, height + 1e-9, 0.5)
            return None, z, np.full(len(z), 0.303)  # 3 mm thicker than the labels

    monkeypatch.setattr(nostem, "_fit_hidden", lambda name, trees, labels: Flat())
    monkeypatch.setattr(nostem.stem_mod, "crown_data",
                        lambda tid, *a, **k: {"n4_low": 1000.0, "w4_low": 0.3})
    ids = ["plot1_tree1", "plot2_tree1", "plot3_tree1", "plot4_tree1"]
    trees = pd.DataFrame({"TreeID": ids, "source": "NO", "height": [12.0, 14.0, 16.0, 18.0]})
    ref = pd.concat([pd.DataFrame({"TreeID": i, "Z": np.arange(0.2, h, 0.5), "D": 0.30})
                     for i, h in zip(ids, trees.height)])
    w = pd.Series(dict(zip(ids, [1.0, 1.0, 2.0, 2.0])))
    assert nostem.fit_offset(trees, {"v2": (ref, None)}, w) == pytest.approx(-0.003, abs=1e-9)


def test_c4_offset_candidate_shifts_the_c4_profile_and_needs_the_offset(monkeypatch):
    fitted = {"c4_model": _Fixed(0.40), "current_centroid": _Fixed(0.20), "c4_min_n4": 100.0}
    monkeypatch.setattr(nostem.stem_mod, "crown_data",
                        lambda tid, *a, **k: {"n4_low": 500.0, "w4_low": 0.3})
    with pytest.raises(ValueError):
        nostem.profile(fitted, "c4_offset", "plot1_tree1", 10.0)
    fitted["c4_offset_b"] = -0.003
    _z, d = nostem.profile(fitted, "c4_offset", "plot1_tree1", 10.0)
    assert np.allclose(d, 0.397)
    fitted["c4_offset_b"] = -0.5  # never below the floor
    assert np.allclose(nostem.profile(fitted, "c4_offset", "plot1_tree1", 10.0)[1], 0.005)


def test_mode_oracle_removes_errors_in_the_span_and_leaves_the_rest():
    z = np.array([1.3, 2.0, 3.0, 5.0, 8.0, 10.0, 12.0, 15.0])
    h = 18.0
    d_ref = 0.3 - 0.015 * z
    ref = pd.DataFrame({"TreeID": "a", "Z": z, "D": d_ref})
    # prediction = reference scaled by 1.1 with a tilt: e lies in the span of the two modes
    d_pred = d_ref * 1.1
    e = d_pred - d_ref
    rows = pd.DataFrame({"repeat": 0, "TreeID": "a", "z": z, "e": e, "H": h})
    o = nostem.mode_oracle(rows, ref).iloc[0]
    assert o.sse_left == pytest.approx(0.0, abs=1e-12) and o.scale == pytest.approx(0.1 / 1.1)
    # an error orthogonal to both modes stays
    x = nostem.mode_basis(z, d_ref, h)
    rng = np.random.default_rng(0)
    v = rng.normal(size=len(z))
    v -= x @ np.linalg.lstsq(x, v, rcond=None)[0]
    o2 = nostem.mode_oracle(rows.assign(e=1e-3 * v), ref.assign(D=d_ref - 1e-3 * v)).iloc[0]
    assert o2.sse > 0 and o2.sse_left > 0.5 * o2.sse


def test_mode_basis_tilt_changes_sign_at_a_quarter_of_the_height():
    b = nostem.mode_basis([0.0, 2.5, 5.0, 8.0], [1.0, 1.0, 1.0, 1.0], 10.0)
    assert np.allclose(b[:, 0], 1.0) and np.allclose(b[:, 1], [1.0, 0.0, -1.0, -1.0])


def _mode_cloud(radius=0.15, crown_base=6.0, h=15.0, seed=0, lean=0.0):
    rng = np.random.default_rng(seed)
    zs = rng.uniform(0, h * 0.8, 4000)
    th = rng.uniform(-np.pi, np.pi, 4000)
    xs, ys = radius * np.cos(th) + lean * zs, radius * np.sin(th)
    zc = rng.uniform(crown_base, h, 8000)
    rc = rng.uniform(0, 1, 8000) * 0.3 * (h - zc)  # a cone: radius 0.3 m per m below the top
    tc = rng.uniform(-np.pi, np.pi, 8000)
    x = np.r_[xs, rc * np.cos(tc) + lean * zc]
    y = np.r_[ys, rc * np.sin(tc)]
    z = np.r_[zs, zc]
    c = np.r_[np.full(4000, 4), np.full(8000, 5)]
    return x, y, z, c


def test_mode_features_read_the_stem_width_crown_base_and_envelope():
    f = nostem.mode_features(*_mode_cloud())
    assert f["w4"] == pytest.approx(0.30, abs=0.01)  # two opposing radii of 0.15 m
    assert f["w4_sd"] < 0.01
    assert f["lcb"] == pytest.approx(6.0 / 15.0, abs=0.05)
    assert f["env"] == pytest.approx(0.3 * 0.9, abs=0.05)  # the 0.9 quantile of a uniform radius


def test_mode_features_do_not_depend_on_point_order_and_follow_a_lean():
    x, y, z, c = _mode_cloud(lean=0.05, seed=3)
    a = nostem.mode_features(x, y, z, c)
    o = np.random.default_rng(1).permutation(len(z))
    b = nostem.mode_features(x[o], y[o], z[o], c[o])
    assert a == pytest.approx(b, nan_ok=True)
    assert a["w4"] == pytest.approx(0.30, abs=0.03)


def test_apply_modes_inverts_a_scale_error():
    z = np.array([1.3, 5.0, 10.0])
    d = np.array([0.3, 0.25, 0.2])
    assert np.allclose(nostem.apply_modes(z, d, 15.0, [0.1, 0.0]), 0.9 * d)
