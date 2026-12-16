import numpy as np
import pandas as pd
import pytest

from pcw import io, scoring


def _agg(rows, tol=0.05):
    return scoring.whorl_scores(pd.DataFrame([scoring.whorl_counts(p, t, tol) for p, t in rows]))


def test_perfect_whorls_score_one():
    z = [2.0, 3.0, 4.5]
    s = _agg([(z, z)])
    assert s["f1"] == 1.0 and s["match_mae"] == 0.0 and s["match_rmse"] == 0.0


def test_shift_beyond_tolerance_scores_zero():
    s = _agg([([2.2, 3.2], [2.0, 3.0])])
    assert s["f1"] == 0.0 and s["precision"] == 0.0 and s["recall"] == 0.0


def test_matching_is_one_to_one_and_optimal_not_greedy():
    # greedy by nearest would pair 1.00 with 1.04 and leave 1.06 unmatched against 1.09 ... 
    pred = [1.00, 1.06]
    true = [1.04, 1.09]
    err = scoring.match_whorls(pred, true, 0.05)
    assert len(err) == 2  # both pairs fit: 1.00-1.04 and 1.06-1.09
    assert np.allclose(sorted(np.abs(err)), [0.03, 0.04])


def test_one_prediction_cannot_match_two_labels():
    s = _agg([([2.0], [1.98, 2.02])])
    assert s["precision"] == 1.0 and s["recall"] == 0.5


def test_empty_cases_do_not_crash():
    assert _agg([([], [])])["f1"] == 0.0
    assert _agg([([], [1.0])])["recall"] == 0.0
    assert _agg([([1.0], [])])["precision"] == 0.0


def test_tolerance_boundary_inclusive():
    assert len(scoring.match_whorls([2.05], [2.0], 0.05 + 1e-9)) == 1
    assert len(scoring.match_whorls([2.06], [2.0], 0.05)) == 0


def test_pooled_counts_across_trees_and_signed_error():
    s = _agg([([2.01], [2.0]), ([5.0, 6.0], [5.03])])
    assert abs(s["precision"] - 2 / 3) < 1e-12 and s["recall"] == 1.0
    assert abs(s["match_bias"] - (0.01 - 0.03) / 2) < 1e-12


def test_weights_scale_tree_contributions():
    c = pd.DataFrame([scoring.whorl_counts([1.0], [1.0], 0.05),
                      scoring.whorl_counts([], [3.0], 0.05)])
    assert scoring.whorl_scores(c, [1, 3])["recall"] == pytest.approx(0.25)


def test_stem_perfect_profile_zero_error():
    z = np.linspace(0, 10, 101)
    d = 0.3 - 0.02 * z
    c = pd.DataFrame([scoring.stem_counts(z, d, [0.6, 1.3, 5.0], np.interp([0.6, 1.3, 5.0], z, d))])
    s = scoring.stem_scores(c)
    assert s["rmse"] < 1e-12 and s["bias"] < 1e-12


def test_stem_known_bias_and_rmse():
    c = pd.DataFrame([scoring.stem_counts([0, 10], [0.2, 0.2], [1, 2, 3, 4], [0.25] * 4)])
    s = scoring.stem_scores(c)
    assert s["bias"] == pytest.approx(-0.05) and s["rmse"] == pytest.approx(0.05)
    assert s["mae"] == pytest.approx(0.05)


def test_stem_interpolates_between_grid_points():
    # linear profile sampled on a coarse grid is exact at any height
    c = scoring.stem_counts([0, 10], [0.4, 0.2], [2.5], [0.35])
    assert c["sum_sq"] < 1e-24


def test_grids_contain_required_heights():
    for top in (7.3, 20.0, 31.37):
        d, o = scoring.dense_grid(top), scoring.official_grid(top)
        need = [0.0, 0.6, 1.3, 2.0] + list(range(3, int(top) + 1))
        for g in (d, o):
            assert all(np.isclose(g, v).any() for v in need)
            assert np.all(np.diff(g) > 0) and g.max() <= top + 1e-9
        assert len(d) > len(o)
    assert scoring.dense_grid(5.0)[6] == 0.6


def test_source_and_group_rules():
    assert io.source_from_name("411") == "FI"
    assert io.source_from_name("plot3_tree10") == "NO"
    assert io.source_from_name("west_004") == "SE"
    with pytest.raises(ValueError):
        io.source_from_name("tree_1")
    assert io.group_of("plot3_tree10") == "plot3" and io.group_of("road_002") == "road"
    assert io.group_of("411") == "411" and io.group_of("411", "hundreds") == "4"


def test_clean_labels_drops_negative_z_and_missing_d_only():
    stem = pd.DataFrame({"TreeID": ["a"] * 4, "Z": [-0.2, 0.6, 1.3, 2.0],
                         "D": [0.3, 0.3, np.nan, 0.2], "source": "FI"})
    branch = pd.DataFrame({"TreeID": ["a"], "Z": [99.0], "whorl_number": [7]})
    s, b, rep = io.clean_labels(stem, branch)
    assert list(s.Z) == [0.6, 2.0] and len(b) == 1
    assert rep["dropped_negative_z"] == 1 and rep["dropped_missing_d"] == 1


def _counts(rows, tol=0.05):
    return pd.DataFrame([scoring.whorl_counts(p, t, tol) for p, t in rows])


def test_per_tree_mean_differs_from_pooled():
    # tree a: 1 of 1 right (F1 1). tree b: 1 of 9 predictions right, 1 of 1 label (F1 0.2).
    c = _counts([([2.0], [2.0]), ([1.0 + i for i in range(9)], [1.0])])
    tree = scoring.whorl_scores_per_tree(c)
    assert tree["f1"] == pytest.approx((1.0 + 0.2) / 2)
    assert tree["precision"] == pytest.approx((1.0 + 1 / 9) / 2)
    assert tree["recall"] == pytest.approx(1.0)
    pooled = scoring.whorl_scores(c)
    assert pooled["precision"] == pytest.approx(2 / 10)
    assert tree["f1"] != pytest.approx(pooled["f1"])


def test_per_tree_zero_tp_counts_as_zero_and_errors_skip_it():
    c = _counts([([2.01], [2.0]), ([5.0], [9.0])])
    s = scoring.whorl_scores_per_tree(c)
    assert s["f1"] == pytest.approx(0.5)
    assert s["match_mae"] == pytest.approx(0.01)  # mean over trees with a match only
    assert s["match_rmse"] == pytest.approx(0.01)


def test_per_tree_matched_error_is_mean_of_tree_means():
    c = _counts([([1.01, 2.01, 3.01], [1.0, 2.0, 3.0]), ([1.04], [1.0])])
    s = scoring.whorl_scores_per_tree(c)
    assert s["match_mae"] == pytest.approx((0.01 + 0.04) / 2)
    assert scoring.whorl_scores(c)["match_mae"] == pytest.approx((0.03 + 0.04) / 4)


def test_per_tree_perfect_and_weighted():
    c = _counts([([1.0], [1.0]), ([5.0], [9.0])])
    assert scoring.whorl_scores_per_tree(c.iloc[:1])["f1"] == 1.0
    assert scoring.whorl_scores_per_tree(c, [3, 1])["f1"] == pytest.approx(0.75)


def test_per_tree_no_matches_anywhere_gives_nan_errors():
    s = scoring.whorl_scores_per_tree(_counts([([5.0], [9.0])]))
    assert s["f1"] == 0.0 and np.isnan(s["match_mae"])


def test_stem_per_tree_rmse_mean():
    c = pd.DataFrame([scoring.stem_counts([0, 10], [0.2, 0.2], [1, 2], [0.21, 0.21]),
                      scoring.stem_counts([0, 10], [0.2, 0.2], [1, 2, 3, 4], [0.23] * 4)])
    s = scoring.stem_scores(c)
    assert s["rmse_tree"] == pytest.approx((0.01 + 0.03) / 2)
    assert s["rmse"] == pytest.approx(np.sqrt((2 * 0.01**2 + 4 * 0.03**2) / 6))


def test_greedy_by_distance_can_lose_a_match_that_optimal_keeps():
    pred, true = [1.00, 1.06], [1.04, 1.09]
    assert len(scoring.match_whorls(pred, true, 0.05, "optimal")) == 2
    assert len(scoring.match_whorls(pred, true, 0.05, "greedy_distance")) == 1


def test_greedy_in_prediction_order_can_lose_a_match():
    pred, true = [1.00, 1.07], [1.03, 0.96]
    assert len(scoring.match_whorls(pred, true, 0.05, "optimal")) == 2
    assert len(scoring.match_whorls(pred, true, 0.05, "greedy_order")) == 1
    # greedy by distance takes 1.00 with 1.03 first (0.03), so it also keeps only one
    assert len(scoring.match_whorls(pred, true, 0.05, "greedy_distance")) == 1
    # in reverse order the greedy order method finds both
    assert len(scoring.match_whorls(pred[::-1], true, 0.05, "greedy_order")) == 2


def test_all_matching_methods_agree_on_easy_cases_and_stay_one_to_one():
    pred, true = [1.0, 2.0, 3.02], [1.01, 1.99, 3.0, 7.0]
    for m in ("optimal", "greedy_distance", "greedy_order"):
        err = scoring.match_whorls(pred, true, 0.05, m)
        assert len(err) == 3 and np.all(np.abs(err) <= 0.05)
    assert len(scoring.match_whorls([2.0], [1.98, 2.02], 0.05, "greedy_order")) == 1
    with pytest.raises(ValueError):
        scoring.match_whorls([1.0], [1.0], 0.05, "nearest")


def test_classify_errors_covers_every_type():
    lab = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 5.10])
    pred = np.array([1.01, 2.07, 3.0, 3.06, 7.0, 5.04])
    kp, kl = scoring.classify_errors(pred, lab)
    assert list(kp) == ["tp", "near_miss", "tp", "duplicate", "far_fp", "tp"]
    assert list(kl) == ["tp", "near_miss", "tp", "missed", "tp", "crowded"]
