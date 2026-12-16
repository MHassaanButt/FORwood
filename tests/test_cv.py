import numpy as np
import pandas as pd
import pytest

from pcw import baselines, cv, io, scoring

CFG = {"seeds": [0, 1], "n_folds": 3, "tolerance": 0.05, "extra_tolerances": [0.1],
       "test_mix": {"FI": 6, "NO": 2, "SE": 2}}


def _data(n_fi=12, n_no=6, n_se=6, height=20.0):
    """Identical trees per source: a linear taper and whorls evenly spaced every 0.5 m."""
    ids = [str(100 + i) for i in range(n_fi)] + [f"plot{i // 2}_tree{i}" for i in range(n_no)] \
        + [f"{s}_00{i}" for i, s in zip(range(n_se), ["road", "west", "edge"] * 2)]
    trees = pd.DataFrame({"TreeID": ids})
    trees["source"] = trees.TreeID.map(io.source_from_name)
    trees["height"] = height
    stem, branch = [], []
    for t in ids:
        z = np.arange(0.6, 15.0, 1.0)
        stem.append(pd.DataFrame({"TreeID": t, "Z": z, "D": 0.3 - 0.01 * z}))
        branch.append(pd.DataFrame({"TreeID": t, "Z": np.arange(5.0, 15.0, 0.5)}))
    return trees, pd.concat(stem), pd.concat(branch)


def test_folds_do_not_split_groups_and_keep_every_tree():
    trees, _, _ = _data()
    for seed in (0, 1, 2):
        fold = cv.assign_folds(trees, 3, seed)
        assert (fold >= 0).all()
        groups = trees.TreeID.map(io.group_of)
        assert (pd.DataFrame({"g": groups, "f": fold}).groupby("g").f.nunique() == 1).all()


def test_folds_are_deterministic_and_vary_with_seed():
    trees, _, _ = _data()
    assert (cv.assign_folds(trees, 3, 0) == cv.assign_folds(trees, 3, 0)).all()
    assert any((cv.assign_folds(trees, 3, 0) != cv.assign_folds(trees, 3, s)).any()
               for s in (1, 2, 3))


def test_every_source_appears_in_most_test_folds():
    trees, _, _ = _data()
    fold = cv.assign_folds(trees, 3, 0)
    assert all(trees[fold == k].source.nunique() >= 2 for k in range(3))


def test_trivial_baseline_perfect_on_identical_trees():
    trees, stem, branch = _data()
    m = baselines.TrivialBaseline().fit(trees, stem, branch)
    wz, sz, sd = m.predict("FI", 20.0)
    assert np.allclose(wz, np.arange(5.0, 15.0, 0.5), atol=1e-9)
    ref = stem[stem.TreeID == "100"]
    c = pd.DataFrame([scoring.stem_counts(sz, sd, ref.Z, ref.D)])
    assert scoring.stem_scores(c)["rmse"] < 1e-9


def test_baseline_scales_with_tree_height():
    trees, stem, branch = _data()
    m = baselines.TrivialBaseline().fit(trees, stem, branch)
    _, sz, sd = m.predict("FI", 40.0)
    assert sz.max() == pytest.approx(40.0)
    assert np.interp(10.0, sz, sd) == pytest.approx(2 * np.interp(5.0, *m.predict("FI", 20.0)[1:]),
                                                    rel=0.05)


def test_baseline_diameters_positive_and_whorls_inside_tree():
    trees, stem, branch = _data()
    wz, _sz, sd = baselines.TrivialBaseline().fit(trees, stem, branch).predict("NO", 33.0)
    assert (sd > 0).all() and wz.min() >= 0 and wz.max() <= 33.0


def test_end_to_end_cv_and_weights():
    trees, stem, branch = _data()
    wc, sc, wp, sp, pts, off = cv.collect(baselines.TrivialBaseline, trees, stem, branch, CFG)
    _long, agg = cv.summarise(wc, sc, CFG, trees, off)
    got = agg.set_index(["scope", "metric"])
    assert got.loc[("all", "f1"), "mean"] == pytest.approx(1.0)
    assert got.loc[("all", "f1"), "std"] == pytest.approx(0.0)
    assert got.loc[("testmix", "stem_rmse_dense"), "mean"] < 1e-9
    assert got.loc[("testmix", "stem_rmse_official"), "mean"] < 1e-3  # grid loses a little
    assert {"all", "FI", "NO", "SE", "testmix", "SE_lt15"} == set(agg.scope)
    assert got.loc[("all", "f1_pooled"), "mean"] == pytest.approx(1.0)
    assert got.loc[("FI", "off_f1"), "mean"] == pytest.approx(1.0)
    assert got.loc[("all", "off_stem_rmse"), "mean"] < 1e-9
    assert len(off) == len(trees) * len(CFG["seeds"]) and (off.stem_n > 0).all()
    assert len(wp) > 0 and (wp.groupby(["repeat", "TreeID"]).whorl_number.min() == 1).all()
    assert sp.D.gt(0).all()
    assert len(pts) == len(stem) * len(CFG["seeds"]) and (pts.D_pred > 0).all()


def test_official_f1_at_every_tolerance_and_rescoring_of_saved_predictions():
    trees, stem, branch = _data()
    # whorls 6 cm off the labels and three more above the top label (14.5 m)
    class Off(baselines.TrivialBaseline):
        def predict(self, source, height, tree_id=None):
            wz, sz, sd = super().predict(source, height)
            return np.r_[wz + 0.06, 14.58, 14.7, 16.0], sz, sd
    wc, sc, wp, _sp, _pts, off = cv.collect(Off, trees, stem, branch, CFG)
    got = cv.summarise(wc, sc, CFG, trees, off)[1].set_index(["scope", "metric"])["mean"]
    assert got[("FI", "off_f1")] == 0.0  # nothing within 5 cm
    # at 0.1 m: 20 matches of 20 labels; 14.58 is scored (a false positive), 14.7 and 16 are not
    assert got[("FI", "off_f1_tol0.1")] == pytest.approx(40 / 41)
    assert got[("FI", "f1_tol0.1")] < got[("FI", "off_f1_tol0.1")]  # the local rule counts them all
    rows = cv.rescore(wp, trees, branch, CFG, tols=(0.05, 0.1))
    assert len(rows) == len(trees) * len(CFG["seeds"])
    m = rows.merge(off, on=["repeat", "TreeID"], suffixes=("", "_run"))
    assert np.allclose(m["f1_tol0.05"], m.f1) and np.allclose(m["f1_tol0.1"], m["f1_tol0.1_run"])
    assert np.allclose(m.f1_comb, m.f1_comb_run)
    s = cv.rescored_summary(rows)
    assert s.loc[(0, "FI"), "f1_tol0.1"] == pytest.approx(40 / 41)
    assert np.isnan(s.loc[(0, "FI"), "skill"])  # the comb is perfect on these identical trees
    hand = pd.DataFrame({"repeat": 0, "TreeID": ["1", "plot1_tree1", "road_001"],
                         "source": ["FI", "NO", "SE"], "f1_comb": [0.4, 0.3, 0.5],
                         "f1_tol0.05": [0.7, 0.3, 0.75]})
    s = cv.rescored_summary(hand)
    assert s.loc[(0, "FI"), "skill"] == pytest.approx(0.5)
    assert s.loc[(0, "all"), "skill"] == pytest.approx((0.5 + 0.0 + 0.5) / 3)
    empty = cv.rescore(wp[wp.TreeID != "100"], trees, branch, CFG, tols=(0.1,))
    assert (empty[empty.TreeID == "100"]["f1_tol0.1"] == 0).all()


def test_test_weights_match_the_test_mix():
    trees, _, _ = _data()
    w = cv.test_weights(trees, CFG["test_mix"])
    n = trees.source.value_counts()
    assert sum(w[s] * n[s] for s in w.index) == pytest.approx(10)
    assert w["FI"] * n["FI"] / 10 == pytest.approx(0.6)


def test_scores_drop_when_labels_move_away_from_the_prediction():
    trees, stem, branch = _data()
    m = baselines.TrivialBaseline().fit(trees, stem, branch)
    wz, _, _ = m.predict("FI", 20.0)
    true = branch[branch.TreeID == "100"].Z.to_numpy()
    good = pd.DataFrame([scoring.whorl_counts(wz, true, 0.05)])
    bad = pd.DataFrame([scoring.whorl_counts(wz, true + 0.3, 0.05)])
    assert scoring.whorl_scores(good)["f1"] == 1.0 and scoring.whorl_scores(bad)["f1"] < 1.0


def test_config_files_parse_with_source_keys():
    # regression: an unquoted NO in yaml is read as the boolean False
    from pathlib import Path

    import yaml
    files = sorted(Path("configs").glob("*.yaml"))
    assert files
    for f in files:
        cfg = yaml.safe_load(f.read_text())
        assert set(cfg["test_mix"]) == set(io.SOURCES), f


def test_se_site_folds_hold_out_one_site_and_keep_others_in_training():
    trees, _, _ = _data()
    f = cv.se_site_folds(trees)
    se = trees.source == "SE"
    assert (f[~se.to_numpy()] == -1).all()
    sites = trees.TreeID[se].str.split("_").str[0]
    assert (pd.DataFrame({"s": sites, "f": f[se.to_numpy()]}).groupby("s").f.nunique() == 1).all()
    assert len(set(f[se.to_numpy()])) == sites.nunique()


def test_collect_with_site_split_scores_only_se_trees():
    trees, stem, branch = _data()
    cfg = {**CFG, "split": "se_loso", "seeds": [0]}
    wc, sc, *_ = cv.collect(baselines.TrivialBaseline, trees, stem, branch, cfg)
    assert set(wc.source) == {"SE"} and set(sc.source) == {"SE"}
    _, agg = cv.summarise(wc, sc, cfg, trees)
    got = agg.set_index(["scope", "metric"])["mean"]
    assert got[("SE", "f1")] == pytest.approx(1.0)


def test_se_within_folds_keep_fi_and_no_folds_and_spread_each_site():
    trees, _, _ = _data()
    extra = [f"{s}_1{i}" for s in ("road", "west", "edge") for i in range(2)]
    trees = pd.concat([trees, pd.DataFrame({"TreeID": extra, "source": "SE", "height": 20.0})],
                      ignore_index=True)
    se = (trees.source == "SE").to_numpy()
    for seed in (0, 1):
        f = cv.se_within_folds(trees, 3, seed)
        assert (f[~se] == cv.assign_folds(trees, 3, seed)[~se]).all()
        assert (f >= 0).all()
        sites = trees.TreeID[se].str.split("_").str[0]
        # every site (4 trees each) has trees in at least two folds: sites are not held out
        assert (pd.DataFrame({"s": sites, "f": f[se]}).groupby("s").f.nunique() >= 2).all()
    assert (cv.folds_for(trees, {**CFG, "split": "se_within"}, 0)
            == cv.se_within_folds(trees, 3, 0)).all()
    with pytest.raises(ValueError):
        cv.folds_for(trees, {**CFG, "split": "nonsense"}, 0)
