import numpy as np
import pandas as pd
import pytest

from pcw import scoring


def test_errors_follow_the_official_rule():
    ref = pd.DataFrame({"Z": [0.2, 1.0, 3.5], "D": [0.30, 0.28, 0.20]})
    e = scoring.tree_errors(np.array([0.0, 2.5]), np.array([0.3, 0.3]), ref)
    assert list(e.z) == [0.6, 1.3, 2.0, 3.0]  # inside the reference range only
    ref_d = np.interp([0.6, 1.3, 2.0, 3.0], ref.Z, ref.D)
    # 3.0 is above the prediction's top (2.5): not extended, counted as D = 0
    assert np.allclose(e.e, [0.3 - ref_d[0], 0.3 - ref_d[1], 0.3 - ref_d[2], -ref_d[3]])


def test_score_pools_heights_and_weights_trees():
    err = pd.DataFrame({"TreeID": ["a"] * 3 + ["b"], "e": [0.1, 0.1, 0.1, 0.4]})
    assert scoring.score(err) == pytest.approx(np.sqrt((3 * 0.01 + 0.16) / 4))
    w = pd.Series({"a": 1.0, "b": 3.0})
    assert scoring.score(err, w) == pytest.approx(np.sqrt((3 * 0.01 + 3 * 0.16) / 6))
    with pytest.raises(ValueError):
        scoring.score(err, pd.Series({"a": 1.0}))


def test_test_weights_match_counts_and_follow_the_test_heights():
    trees = pd.DataFrame({"TreeID": [f"t{i}" for i in range(8)], "source": ["FI"] * 6 + ["SE"] * 2,
                          "height": [10, 12, 14, 26, 28, 30, 15, 20]})
    test = pd.DataFrame({"TreeID": ["x", "y", "z"], "source": ["FI", "FI", "SE"],
                         "height": [27.0, 29.0, 18.0]})
    w = scoring.test_weights(trees, test)
    assert w[[f"t{i}" for i in range(6)]].sum() == pytest.approx(2.0)
    assert w[["t6", "t7"]].sum() == pytest.approx(1.0)
    assert w["t4"] > 3 * w["t0"]  # the tall FI trees stand for the tall test trees
    flat = scoring.test_weights(trees, trees.assign(TreeID="c" + trees.TreeID))
    assert np.allclose(flat, 1.0, atol=0.25)  # same heights: weights near one
    assert scoring.TOL == 0.05


def test_upper_bias_learns_the_upper_residual_and_leaves_the_lower_stem():
    rows = pd.concat([pd.DataFrame({"TreeID": f"t{i}", "u": np.linspace(0, 1, 51),
                                    "res": np.where(np.linspace(0, 1, 51) >= 0.65, 0.02, 0.0)})
                      for i in range(20)])
    c = scoring.UpperBias(shrink=0.0).fit(rows)
    assert c.values[0] == 0 and c.values[-1] == pytest.approx(0.02)
    assert np.all(c.delta([0.1, 0.49]) == 0) and c.delta([0.9])[0] == pytest.approx(0.02)
    d = c.apply(np.array([2.0, 18.0]), np.array([0.3, 0.001]), 20.0)
    assert d[0] == 0.3 and d[1] == pytest.approx(0.021)
    few = scoring.UpperBias(shrink=5.0).fit(rows[rows.TreeID.isin(["t0", "t1"])])
    assert 0 < few.values[-1] < 0.02 * 2 / 7 + 1e-12


def test_band_bias_per_source_and_band():
    rng = np.random.default_rng(0)
    rows = pd.concat([pd.DataFrame({"TreeID": f"t{i}", "source": "FI" if i < 10 else "SE",
                                    "z": z, "u": z / 20, "res": np.where(z < 4, -0.004, 0.002)
                                    if i < 10 else 0.001})
                      for i in range(14) for z in [rng.uniform(0, 8, 40)]])
    c = scoring.BandBias(edges=(0, 2, 4, 6, 8), shrink=0.0).fit(rows)
    assert c.values["FI"] == pytest.approx([-0.004, -0.004, 0.002, 0.002])
    assert c.delta("FI", [0.5, 4.0, 7.5], 20.0) == pytest.approx([-0.004, -0.001, 0.002])
    assert c.delta("SE", [3.0], 20.0)[0] == pytest.approx(0.001)
    assert c.delta("NO", [3.0], 20.0)[0] == 0.0
    shr = scoring.BandBias(edges=(0, 2, 4, 6, 8), shrink=10.0).fit(rows)
    assert shr.values["FI"][0] == pytest.approx(-0.004 * 10 / 20)


def test_tree_errors_unserialized_scores_the_profile_as_given():
    import pandas as pd

    from pcw import scoring
    ref = pd.DataFrame({"Z": [0.6, 1.3, 2.0], "D": [0.3, 0.29, 0.28]})
    z = np.array([0.0, 0.6, 1.3, 2.0, 2.5])
    d = np.array([0.3, 0.3000049, 0.2900049, 0.2800049, 0.01])
    raw = scoring.tree_errors(z, d, ref, serialized=False).e.to_numpy()
    zipped = scoring.tree_errors(z, d, ref).e.to_numpy()
    assert np.allclose(raw, 4.9e-6) and np.allclose(zipped, 0.0)
