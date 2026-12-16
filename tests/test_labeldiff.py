import numpy as np
import pandas as pd
import pytest

from pcw import labeldiff as ld


def test_identical_whorl_sets_are_unchanged():
    d = ld.diff_whorls([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert not d["changed"] and d["matched"] == 3 and d["moved"] == 0


def test_added_removed_and_moved_whorls_are_counted():
    old = [1.0, 2.0, 3.0, 4.0]
    new = [1.0, 2.10, 3.04, 9.0]  # 2.0 moved 10 cm, 3.0 moved 4 cm, 4.0 removed, 9.0 added
    d = ld.diff_whorls(old, new)
    assert (d["removed"], d["added"], d["moved"], d["matched"]) == (1, 1, 1, 3)
    assert d["changed"] and sorted(np.round(d["shifts"], 2)) == [0.0, 0.04, 0.1]


def test_shift_sign_is_new_minus_old():
    d = ld.diff_whorls([5.0, 6.0], [5.02, 6.02])
    assert np.allclose(d["shifts"], 0.02) and d["moved"] == 0


def test_matching_is_one_to_one_not_greedy():
    # greedy by nearest would let 1.00 take 1.10 and leave 1.20 unmatched
    d = ld.diff_whorls([1.00, 1.15], [1.10, 1.25])
    assert d["matched"] == 2 and d["added"] == d["removed"] == 0


def test_empty_sides():
    assert ld.diff_whorls([], [1.0, 2.0])["added"] == 2
    assert ld.diff_whorls([1.0], [])["removed"] == 1
    assert not ld.diff_whorls([], [])["changed"]


def _stem(z, d):
    return pd.DataFrame({"Z": z, "D": d})


def test_stem_diff_rows_and_rmse():
    old = _stem([0.6, 1.3, 2.0, 3.0], [0.30, 0.28, 0.26, 0.24])
    new = _stem([0.6, 1.3, 2.0, 3.0], [0.30, 0.29, 0.26, 0.24])
    d = ld.diff_stem(old, new)
    assert d["changed"] == 1 and d["removed"] == d["added"] == 0 and d["tree_changed"]
    assert np.sqrt(d["sq"] / d["n"]) == pytest.approx(np.sqrt(0.01**2 / 4))
    same = ld.diff_stem(old, old)
    assert not same["tree_changed"] and same["sq"] == 0


def test_stem_diff_with_a_new_height_grid_uses_interpolation():
    old = _stem([1.0, 2.0, 3.0], [0.30, 0.25, 0.20])
    new = _stem([0.5, 1.5, 2.5, 3.5], [0.325, 0.275, 0.225, 0.175])  # the same straight line
    d = ld.diff_stem(old, new)
    assert d["removed"] == 3 and d["added"] == 4 and d["tree_changed"]
    assert d["sq"] < 1e-12  # the profiles agree where it matters


def _labels():
    stem = pd.DataFrame({"TreeID": ["101"] * 3 + ["plot1_tree1"] * 3 + ["road_001"] * 3,
                         "Z": [0.6, 1.3, 2.0] * 3, "D": [0.3, 0.28, 0.26] * 3})
    branch = pd.DataFrame({"TreeID": ["101"] * 3 + ["plot1_tree1"] * 3 + ["road_001"] * 3,
                           "Z": [5.0, 6.0, 7.0, 3.0, 4.0, 5.0, 2.0, 2.2, 2.4]})
    return stem, branch


def test_diff_labels_end_to_end_by_source():
    so, bo = _labels()
    sn, bn = so.copy(), bo.copy()
    bn.loc[bn.TreeID == "101", "Z"] = [5.0, 6.1, 7.0]  # one FI whorl moved by 10 cm
    sn.loc[(sn.TreeID == "road_001") & (sn.Z == 1.3), "D"] = 0.30  # one SE stem row changed
    extra = pd.DataFrame({"TreeID": ["202"] * 2, "Z": [1.0, 2.0], "D": [0.2, 0.19]})
    sn = pd.concat([sn[sn.TreeID != "plot1_tree1"], extra])  # NO tree removed, FI tree added
    bn = pd.concat([bn[bn.TreeID != "plot1_tree1"],
                    pd.DataFrame({"TreeID": ["202"], "Z": [3.0]})])
    trees, whorls, stems = ld.diff_labels(so, bo, sn, bn)
    tab = ld.summarise(trees, whorls, stems)
    assert tab.loc["FI", "trees_added"] == 1 and tab.loc["NO", "trees_removed"] == 1
    assert tab.loc["FI", "whorl_moved_gt5cm"] == 1 and tab.loc["FI", "whorl_trees_changed"] == 1
    assert tab.loc["SE", "whorl_trees_changed"] == 0 and tab.loc["SE", "stem_rows_changed"] == 1
    assert tab.loc["FI", "shift_mean"] == pytest.approx(0.1 / 3)
    assert tab.loc["ALL", "trees_compared"] == 2 and tab.loc["NO", "trees_compared"] == 0
    assert tab.loc["SE", "stem_rmse_pooled"] == pytest.approx(np.sqrt(0.02**2 / 3))


def test_identical_versions_report_no_change():
    so, bo = _labels()
    trees, whorls, stems = ld.diff_labels(so, bo, so, bo)
    tab = ld.summarise(trees, whorls, stems)
    assert tab.loc["ALL", ["trees_added", "trees_removed", "whorl_trees_changed",
                           "stem_trees_changed"]].sum() == 0
    assert tab.loc["ALL", "stem_rmse_pooled"] == 0


def test_unknown_names_are_grouped_not_fatal():
    assert ld.source_of("weird name") == "UNKNOWN" and ld.source_of("411") == "FI"
