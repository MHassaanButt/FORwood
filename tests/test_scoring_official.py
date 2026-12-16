import numpy as np
import pandas as pd
import pytest

from pcw import scoring


def test_predictions_more_than_5cm_above_the_top_label_are_ignored():
    labels = [1.0, 2.0, 3.0]
    pred = [1.0, 3.04, 3.06, 5.0]  # 3.06 and 5.0 are above 3.0 + 0.05
    assert list(scoring.scored_predictions(pred, labels)) == [1.0, 3.04]
    # tp 2 (1.0, 3.04), fp 0, fn 1 (2.0): F1 = 4 / 5
    assert scoring.tree_f1(pred, labels) == pytest.approx(0.8)


def test_exactly_5cm_above_the_top_label_still_counts():
    assert scoring.tree_f1([3.05], [3.0]) == pytest.approx(1.0)


def test_predictions_below_the_lowest_label_are_false_positives():
    # tp 2, fp 1 (0.5), fn 0: F1 = 4 / 5
    assert scoring.tree_f1([0.5, 2.0, 3.0], [2.0, 3.0]) == pytest.approx(0.8)


def test_missing_tree_and_no_match_score_zero():
    assert scoring.tree_f1(None, [1.0, 2.0]) == 0.0
    assert scoring.tree_f1([9.0], [1.0, 2.0]) == 0.0


def test_comb_runs_from_the_start_to_the_tree_top():
    assert np.allclose(scoring.comb(10.0, 2.0, 2.5), [2.0, 4.5, 7.0, 9.5])
    assert len(scoring.comb(5.0, 6.0, 0.5)) == 0


def test_comb_f1_by_hand():
    labels = [2.0, 4.0, 6.0]
    f = scoring.comb_f1_grid(10.0, labels, np.array([2.0, 1.0]), spacing=2.0)
    # start 2: teeth 2, 4, 6 kept (8 and 10 are ignored above 6.05): F1 1
    # start 1: teeth 1, 3, 5 kept, 7 ignored: no tooth within 5 cm: F1 0
    assert f[0] == pytest.approx(1.0) and f[1] == 0.0


def test_vectorised_comb_equals_the_general_scorer():
    rng = np.random.default_rng(0)
    for _ in range(40):
        h = rng.uniform(8, 30)
        lab = np.sort(rng.uniform(0.5, h, rng.integers(3, 40)))
        s = float(rng.choice(scoring.SPACING_GRID))
        starts = rng.uniform(0, 12, 7).round(2)
        fast = scoring.comb_f1_grid(h, lab, starts, s)
        slow = [scoring.tree_f1(scoring.comb(h, st, s), lab) for st in starts]
        assert np.allclose(fast, slow), (h, s)


def _cm_trees(n=6, seed=1):
    """Labels in whole centimetres, as the NO labels are."""
    rng = np.random.default_rng(seed)
    hs = rng.uniform(18, 32, n).round(2)
    return hs, [np.round(1.5 + np.cumsum(rng.uniform(0.1, 0.9, 40)), 2) for _ in hs]


def test_comb_tuner_and_scorer_agree_when_teeth_and_labels_sit_exactly_5cm_apart():
    hs, labs = _cm_trees()
    starts = np.round(np.arange(1.0, 2.0, 0.05), 4)  # whole centimetres: many pairs at 5 cm
    for s in (0.10, 0.11, 0.13):
        for h, lab in zip(hs, labs):
            fast = scoring.comb_f1_grid(h, lab, starts, s)
            slow = [scoring.tree_f1(scoring.comb(h, st, s), lab) for st in starts]
            np.testing.assert_allclose(fast, slow, atol=1e-12)


def test_within_counts_a_pair_exactly_at_the_tolerance_for_whole_cm_and_mm_labels():
    assert scoring.within(0.05, 0.05) and not scoring.within(0.0501, 0.05)
    assert scoring.within is scoring.within and scoring.TOL == 0.05
    rng = np.random.default_rng(0)
    for unit in (0.01, 0.001):  # labels in whole centimetres, in millimetres
        lab = np.round(rng.integers(100, 3000, 400) * unit, 3)
        for k in (-1, 1):
            pred = np.round(lab + k * 0.05, 3)  # every pair exactly 5 cm apart in decimal
            assert scoring.within(np.abs(pred - lab), 0.05).all()
            assert scoring.tree_f1(pred[:1], lab[:1]) == 1.0
            assert len(scoring.match_whorls(pred[:1], lab[:1], 0.05)) == 1
        # the scorer, one to one: whole cm teeth 5 cm from each label of a thinned series
        lab = np.round(np.arange(1.0, 20.0, 0.1), 3)[::2]  # 0.2 m apart
        assert scoring.tree_f1(np.round(lab + 0.05, 3), lab) == 1.0
        assert scoring.tree_f1(np.round(lab - 0.05, 3), lab) == 1.0
        assert scoring.tree_f1(np.round(lab + 0.051, 3), lab) == 0.0
    assert scoring.comb_f1_grid(20.0, [3.0, 3.2], np.array([2.95, 3.05]), 0.2).min() > 0.0


def test_tune_comb_reports_the_f1_the_scorer_gives():
    hs, labs = _cm_trees(n=4, seed=2)
    best = scoring.tune_comb(hs, labs, starts=np.round(np.arange(1.0, 2.5, 0.05), 4),
                              spacings=(0.10, 0.11, 0.12))
    got = np.mean([scoring.tree_f1(scoring.comb(h, best["start"], best["spacing"]), lab)
                   for h, lab in zip(hs, labs)])
    assert best["f1"] == pytest.approx(got, abs=1e-12)


def test_top_cut_and_matching_use_the_same_comparison():
    # a prediction 5 cm above the top label is scored and matched, whichever way the float falls
    for top in (2.3, 3.0, 7.37, 12.9):
        assert len(scoring.scored_predictions([round(top + 0.05, 2)], [top])) == 1
        assert scoring.tree_f1([top, round(top + 0.05, 2)], [top]) == pytest.approx(2 / 3)
        assert len(scoring.scored_predictions([round(top + 0.0501, 4)], [top])) == 0


def test_tune_comb_finds_the_generating_comb():
    heights = [15.0, 18.0, 20.0, 12.0]
    labels = [np.arange(3.0, h - 2, 0.4) for h in heights]
    best = scoring.tune_comb(heights, labels)
    assert best["spacing"] == pytest.approx(0.4) and best["f1"] == pytest.approx(1.0)
    off = (best["start"] - 3.0) % 0.4  # any start whose teeth sit within 5 cm of the labels ties
    assert min(off, 0.4 - off) <= 0.05 + 1e-9


def test_skill_formula():
    assert scoring.skill(0.6, 0.2) == pytest.approx(0.5)
    assert scoring.skill(0.3, 0.3) == 0.0
    assert scoring.skill(0.2, 0.3) == pytest.approx(-1 / 7)
    assert np.isnan(scoring.skill(1.0, 1.0))


def test_evaluation_heights_inside_the_reference_range():
    assert list(scoring.eval_heights(0.4, 5.3)) == [0.6, 1.3, 2.0, 3.0, 4.0, 5.0]
    assert list(scoring.eval_heights(1.0, 2.5)) == [1.3, 2.0]
    assert list(scoring.eval_heights(0.7, 1.1)) == []


def test_uncovered_heights_count_as_zero_diameter():
    ref_z, ref_d = [0.5, 5.0], [0.30, 0.21]
    line = lambda z: np.interp(z, ref_z, ref_d)
    pz = np.array([0.5, 3.0])
    e = scoring.stem_errors(pz, line(pz), ref_z, ref_d)
    # heights 0.6, 1.3, 2, 3 are covered and exact; 4 and 5 are not covered: error = -D
    assert np.allclose(e[:4], 0.0, atol=1e-12)
    assert np.allclose(e[4:], [-line(4.0), -line(5.0)])


def test_missing_tree_counts_zero_everywhere_and_rmse_is_pooled():
    ref = pd.DataFrame({"TreeID": ["a", "a", "b", "b"], "Z": [0.5, 3.2, 0.5, 2.1],
                        "D": [0.3, 0.3, 0.2, 0.2]})
    # tree a: heights 0.6, 1.3, 2, 3 (4 heights), exact. tree b missing: 0.6, 1.3, 2 at -0.2
    pred = {"a": (np.array([0.0, 4.0]), np.array([0.3, 0.3]))}
    rmse = scoring.stem_rmse(pred, ref, ["a", "b"])
    assert rmse == pytest.approx(np.sqrt(3 * 0.2**2 / 7))


def test_matching_is_the_same_optimal_one_to_one_rule():
    # 1.00 and 1.06 against labels 1.04 and 1.09: optimal gives two pairs, greedy one
    assert len(scoring.match_whorls([1.00, 1.06], [1.04, 1.09], 0.05)) == 2
    assert scoring.tree_f1([1.00, 1.06], [1.04, 1.09]) == pytest.approx(1.0)


def test_classify_follows_the_official_rule_and_reproduces_its_f1():
    lab = [1.0, 2.0, 3.0]
    pred = [0.5, 1.01, 2.07, 2.5, 3.04, 3.2]
    kp, kl = scoring.classify(pred, lab)
    assert list(kp) == ["below", "tp", "near_miss", "far_fp", "tp", "ignored"]
    assert list(kl) == ["tp", "near_miss", "tp"]
    tp, fp = (kp == "tp").sum(), ((kp != "tp") & (kp != "ignored")).sum()
    fn = (kl != "tp").sum()
    assert 2 * tp / (2 * tp + fp + fn) == pytest.approx(scoring.tree_f1(pred, lab))


def test_classify_without_labels_or_predictions():
    kp, kl = scoring.classify([1.0, 2.0], [])
    assert list(kp) == ["far_fp", "far_fp"] and len(kl) == 0
    kp, kl = scoring.classify([], [1.0])
    assert len(kp) == 0 and list(kl) == ["missed"]


def test_pairs_give_matched_and_near_miss_pairs():
    lab = np.array([1.0, 1.3, 1.6, 2.0])
    pred = np.array([1.02, 1.37, 1.92, 2.5, 0.5])
    i, j, k = scoring.pairs(pred, lab)
    got = sorted(zip(i.tolist(), j.tolist(), k.tolist()))
    # 1.02 matches 1.0; 1.37 is 0.07 from 1.3 (near miss); 1.92 is 0.08 from 2.0 (near miss);
    # 2.5 is ignored (above the top), 0.5 is below the lowest label
    assert got == [(0, 0, "tp"), (1, 1, "near_miss"), (2, 3, "near_miss")]
    assert len(scoring.pairs([], lab)[0]) == 0


# ---------------------------------------------------------------- Task 42 part A: edges through the zip
def _zip_f1(pred, labels, top=30.0, strict=False):
    """F1 of predictions read back from the branch file (format, csv, parse) as the CV scores them."""
    from pcw import submit
    z = submit.serialized_whorls({"t": np.asarray(pred, float)}, {"t": top})["t"]
    return (scoring.tree_f1_strict_below if strict else scoring.tree_f1)(z, labels)


def test_a_prediction_5cm_below_the_sole_label_matches_under_our_reading_only():
    assert _zip_f1([4.95], [5.0]) == pytest.approx(1.0)
    assert _zip_f1([4.95], [5.0], strict=True) == 0.0
    assert _zip_f1([4.94], [5.0]) == 0.0  # 6 cm below: a false positive either way


def test_a_prediction_5cm_below_the_lowest_of_several_labels():
    lab = [5.0, 5.3, 5.6]
    assert _zip_f1([4.95, 5.3, 5.6], lab) == pytest.approx(1.0)
    # strict: tp 2, fp 1, fn 1
    assert _zip_f1([4.95, 5.3, 5.6], lab, strict=True) == pytest.approx(4 / 6)
    # a prediction at or above the lowest label is the same under both readings
    assert _zip_f1([5.0, 5.3, 5.6, 5.65], lab, strict=True) == _zip_f1([5.0, 5.3, 5.6, 5.65], lab)


def test_5cm_above_the_top_counts_and_6cm_is_ignored_after_the_round_trip():
    lab = [5.0, 5.3]
    assert _zip_f1([5.0, 5.35], lab) == pytest.approx(1.0)  # 5.35 matches the top label
    assert _zip_f1([5.0, 5.3, 5.35], lab) == pytest.approx(0.8)  # scored, unmatched: fp
    assert _zip_f1([5.0, 5.3, 5.36], lab) == pytest.approx(1.0)  # ignored


def test_adding_a_prediction_can_rematch_a_pair_without_changing_its_f1_share():
    lab = np.array([5.0, 5.07])
    err1 = scoring.match_whorls(np.array([5.03]), lab, 0.05)
    assert np.allclose(err1, [0.03])  # 5.03 takes 5.00 (error 0.03 against 0.04)
    err2 = scoring.match_whorls(np.array([4.98, 5.03]), lab, 0.05)
    # two pairs exist only with 5.03 moved to 5.07: maximum pairs first, then the smallest total error
    assert sorted(np.round(err2, 6)) == [-0.04, -0.02]
    assert _zip_f1([5.03], lab) == pytest.approx(2 / 3) and _zip_f1([4.98, 5.03], lab) == 1.0


def test_an_uncovered_stem_height_counts_the_full_reference_diameter_after_the_round_trip():
    ref = pd.DataFrame({"Z": [0.3, 10.2], "D": [0.30, 0.10]})
    z = np.array([1.0, 9.5])
    e = scoring.tree_errors(z, np.interp(z, ref.Z, ref.D), ref)
    h = e.z.to_numpy()
    ref_d = np.interp(h, ref.Z, ref.D)
    out = (h < 1.0) | (h > 9.5)
    assert list(h[out]) == [0.6, 10.0]
    assert np.allclose(e.e[out], -ref_d[out]) and np.allclose(e.e[~out], 0.0, atol=1e-5)
