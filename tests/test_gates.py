import numpy as np
import pandas as pd
import pytest

from pcw import gaprule, gates, whorl

ZC = (np.arange(1500) + 0.5) * whorl.DZ
LAB = np.arange(1.0, 14.0, 0.3)


def _comps(n=9, seed=0):
    rng = np.random.default_rng(seed)
    comps, src, rows = {}, {}, []
    for k in range(n):
        t = f"t{k}"
        lgb = whorl.soft_target(ZC, LAB, 0.01) * 0.9 + 0.02 * rng.random(len(ZC))
        comps[t] = {"lgb": lgb, "span": np.ones(len(ZC)), "cnn": lgb[::-1].copy()}
        src[t] = "SE" if k % 3 else "FI"
        rows.append(pd.DataFrame({"TreeID": t, "Z": LAB}))
    return comps, src, pd.concat(rows)


TEST = {"h0": _comps(1, seed=7)[0]["t0"], "h1": _comps(1, seed=8)[0]["t0"]}


class _Toy(whorl.WhorlModel):
    """A fitted model in all but its detectors: components come from TEST."""

    def _components(self, models, tid, source):
        return TEST[tid]


def _fitted():
    comps, src, br = _comps()
    m = _Toy(refine="score", cnn={"seeds": [0]})
    m.inner_comps = comps
    m.params_by_source = m._tune(comps, src, br)
    m.models = {"other": None}
    return m, src, br


def _te():
    return pd.DataFrame({"TreeID": ["h0", "h1"], "source": ["SE", "FI"], "height": [15.0, 15.0]})


def test_fixed_weight_replaces_the_tuned_one_for_its_source_only():
    comps, src, br = _comps()
    free = whorl.WhorlModel(cnn={"seeds": [0]})._tune(comps, src, br)
    fixed = whorl.WhorlModel(cnn={"seeds": [0]}, fixed_w={"SE": 0.5})._tune(comps, src, br)
    assert free["SE"]["w"] == 0.0 and fixed["SE"]["w"] == 0.5 and fixed["FI"] == free["FI"]
    with pytest.raises(ValueError):
        whorl.WhorlModel(cnn=[{"seeds": [0]}, {"seeds": [1]}], fixed_w={"SE": 0.5})


def test_gap_rule_tuning_and_prediction():
    m, src, br = _fitted()
    m.gap_rule = ["SE"]
    r = m._tune_rule(src, br)["SE"]
    assert set(r) == {"thr", "rule", "f1_inner", "f1_off"} and r["f1_inner"] >= r["f1_off"]
    assert r["rule"] == gaprule.OFF  # clean peaks: nothing to gain, the off setting wins the tie
    p = m.params_by_source["SE"]
    s = m._combine(TEST["h0"], p["w"], p["a"])
    m.rule_by_source = {"SE": {"thr": p["thr"], "rule": (0.0, 1.6, 0.03)}}
    want = gaprule.apply(s, whorl.pick_peaks(s, p["thr"], p["gap"]), 0.0, 1.6, 0.03)
    np.testing.assert_allclose(m.predict_whorls("SE", 15.0, "h0"), whorl.refine(want, s))


def test_saved_fold_predicts_as_the_fitted_model(tmp_path):
    m = _fitted()[0]
    want = gates.predict_rows({"model": m, "test_ids": ["h0", "h1"], "test_src": ["SE", "FI"],
                               "test_h": [15.0, 15.0], "repeat": 1, "fold": 3})
    f = tmp_path / "f.pkl"
    gates.save_fold(f, m, _te(), 1, 3)
    assert m.models == {"other": None} and (f.stat().st_mode & 0o777) == 0o600
    st = gates.load_fold(f)
    assert st["repeat"] == 1 and st["fold"] == 3 and set(st["test"]) == {"h0", "h1"}
    assert gates.predict_rows(st) == want and len(want) > 20
    with pytest.raises(KeyError):
        st["model"]._components({}, "t0", "SE")


def test_variants_change_a_copy_only(tmp_path):
    m, src, br = _fitted()
    gates.save_fold(tmp_path / "f.pkl", m, _te(), 0, 0)
    st = gates.load_fold(tmp_path / "f.pkl")
    before = gates.predict_rows(st)
    v = gates.with_fixed_w(st, src, br, "SE", 0.75)
    assert v.params_by_source["SE"]["w"] == 0.75 and st["model"].params_by_source["SE"]["w"] == 0
    g = gates.with_gap(st, "SE", 0.6)
    assert g.params_by_source["SE"]["gap"] == 0.6
    wide = [r for r in gates.predict_rows(st, g) if r[3] == "SE"]
    assert len(wide) < len([r for r in before if r[3] == "SE"])
    r = gates.with_rule(st, src, br, ["SE"])
    assert set(r.rule_by_source) == {"SE"} and not st["model"].rule_by_source
    assert gates.predict_rows(st) == before


def test_height_weights_follow_the_test_density_and_average_one():
    train = np.array([10.0, 12.0, 15.0, 20.0, 24.0])
    w = gates.height_weights(train, [9.0, 10.0, 10.5, 11.0])  # test trees are short
    assert w.mean() == pytest.approx(1.0) and (np.diff(w) < 0).all() and w[0] > 3 * w[-1]
    np.testing.assert_allclose(gates.height_weights(train, train), 1.0)  # same heights: flat


def test_tuning_weights_move_the_choice_toward_the_heavy_trees_and_default_to_none():
    comps, src, br = _comps()
    base = whorl.WhorlModel(cnn={"seeds": [0]})._tune(comps, src, br)["SE"]
    m = whorl.WhorlModel(cnn={"seeds": [0]})
    m.tune_weights = {}
    assert m._tune(comps, src, br)["SE"] == base  # an empty dict is the unweighted path
    m.tune_weights = {t: 1.0 for t in comps}
    assert m._tune(comps, src, br)["SE"]["f1_inner"] == pytest.approx(base["f1_inner"], abs=1e-9)
    heavy = [t for t in comps if src[t] == "SE"][:1]
    m.tune_weights = {t: (50.0 if t in heavy else 1.0) for t in comps}
    got = m._tune(comps, src, br)["SE"]
    assert got["f1_inner"] >= base["f1_inner"] - 1e-12  # the heavy tree is fitted at least as well
    m.power_sources = {"SE"}
    assert m._tune(comps, src, br)["SE"]["a"] in whorl.POW_GRID
    assert whorl.WhorlModel(cnn={"seeds": [0]})._tune(comps, src, br)["SE"]["a"] == 1.0


def test_height_weighted_variant_changes_a_copy_only(tmp_path):
    m, src, br = _fitted()
    gates.save_fold(tmp_path / "f.pkl", m, _te(), 0, 0)
    st = gates.load_fold(tmp_path / "f.pkl")
    w = {t: 1.0 + k for k, t in enumerate(t for t in src if src[t] == "SE")}
    v = gates.with_height_weights(st, src, br, w, power=True)
    assert v.tune_weights == w and v.power_sources == {"SE"}
    assert not st["model"].tune_weights and not st["model"].power_sources
    assert set(v.params_by_source["SE"]) >= {"thr", "gap", "w", "a"}


def test_fixed_threshold_is_used_and_top_teeth_reach_the_top():
    comps, src, br = _comps()
    m = whorl.WhorlModel(cnn={"seeds": [0]})
    m.fixed_thr = {"SE": 0.6}
    got = m._tune(comps, src, br)
    assert got["SE"]["thr"] == 0.6 and got["FI"] == whorl.WhorlModel(cnn={"seeds": [0]})._tune(
        comps, src, br)["FI"]
    z = gates.top_teeth([1.0, 2.0, 3.0], 3.5, 0.2)
    np.testing.assert_allclose(z, [1.0, 2.0, 3.0, 3.2, 3.4])
    assert len(gates.top_teeth([], 5.0, 0.2)) == 0
