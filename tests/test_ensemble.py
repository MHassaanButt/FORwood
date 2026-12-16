import laspy
import numpy as np
import pandas as pd
import pytest

from pcw import dataversion, ensemble, gates, whorl

ZC = (np.arange(1500) + 0.5) * whorl.DZ
LAB = np.arange(1.0, 14.0, 0.3)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(dataversion, "cache_dir", lambda name: tmp_path / name)
    monkeypatch.setattr(dataversion, "data_version", lambda root=None: "test")
    return tmp_path


def _cloud(path, seed=0, h=8.0, rings=(1.5, 2.5, 3.5, 4.5, 5.5), n=40000):
    """A leaning cone stem with point rings of branches at known heights."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(0, h, n)
    r = 0.12 * (1 - z / (h + 1))
    a = rng.uniform(0, 2 * np.pi, len(z))
    x, y = r * np.cos(a) + 0.02 * z, r * np.sin(a)
    pts = [np.c_[x, y, z]]
    for zr in rings:
        m = n // 60
        rad = rng.uniform(0.1, 0.8, m)
        b = rng.uniform(0, 2 * np.pi, m)
        pts.append(np.c_[rad * np.cos(b) + 0.02 * zr, rad * np.sin(b),
                         zr + 0.01 * rng.standard_normal(m)])
    p = np.vstack(pts)
    hdr = laspy.LasHeader(point_format=0, version="1.2")
    hdr.scales = [0.001] * 3
    hdr.offsets = [0, 0, 0]
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = p[:, 0], p[:, 1], p[:, 2]
    las.write(str(path))
    return path


def test_on_grid_keeps_the_bin_centres_and_pads_with_zero():
    h = np.linspace(0, 1, 50)
    g = ensemble.on_grid(h, "t", 80)
    assert np.allclose(g[:50], h) and np.all(g[50:] == 0)
    assert np.all(ensemble.on_grid(np.zeros(0), "t", 7) == 0)


def test_net_key_ignores_order_and_changes_with_seed_and_trees(cache):
    a = ensemble.net_key(["b", "a"], 0)
    assert a == ensemble.net_key(["a", "b"], 0)
    assert a != ensemble.net_key(["a", "b"], 1) and a != ensemble.net_key(["a"], 0)


def test_blend_weight_zero_is_the_old_score_and_the_blend_comes_before_the_span():
    rng = np.random.default_rng(0)
    comp = {"lgb": rng.random(100), "cnn": rng.random(100), "span": rng.random(100),
            whorl.ENS_NAME: rng.random(100)}
    old = (0.5 * comp["lgb"] + 0.5 * comp["cnn"]) * comp["span"]
    assert np.array_equal(whorl.WhorlModel._combine(comp, 0.5, 1.0), old)
    assert np.array_equal(whorl.WhorlModel._combine(comp, 0.5, 1.0, 0.0), old)
    mix = whorl.WhorlModel._combine(comp, 0.5, 1.0, 0.25)
    ours = 0.5 * comp["lgb"] + 0.5 * comp["cnn"]
    assert np.allclose(mix, (0.75 * ours + 0.25 * comp[whorl.ENS_NAME]) * comp["span"])


def _comps(n=9, seed=0, good_jk=True):
    rng = np.random.default_rng(seed)
    comps, src, rows = {}, {}, []
    for k in range(n):
        t = f"t{k}"
        lgb = 0.3 * rng.random(len(ZC))  # our score carries no signal
        jk = whorl.soft_target(ZC, LAB, 0.01) if good_jk else rng.random(len(ZC))
        comps[t] = {"lgb": lgb, "span": np.ones(len(ZC)), whorl.ENS_NAME: jk}
        src[t] = "SE" if k % 3 else "FI"
        rows.append(pd.DataFrame({"TreeID": t, "Z": LAB}))
    return comps, src, pd.concat(rows)


def test_tuning_takes_the_blend_weight_only_with_a_grid_and_the_heat():
    comps, src, br = _comps()
    m = whorl.WhorlModel(refine="score")
    assert "wj" not in m._tune(comps, src, br)["SE"]  # no grid: the old settings
    m.ens_grid = ensemble.ENS_GRID
    p = m._tune(comps, src, br)
    assert p["SE"]["wj"] > 0 and p["SE"]["f1_inner"] > 0.9  # noise alone (wj 0) cannot reach it
    no_heat = {t: {k: v for k, v in c.items() if k != whorl.ENS_NAME} for t, c in comps.items()}
    assert "wj" not in m._tune(no_heat, src, br)["SE"]


class _Toy(whorl.WhorlModel):
    def _components(self, models, tid, source):
        raise KeyError(tid)


def test_fold_variant_with_the_heat_retunes_its_source_and_grid_zero_keeps_the_fold(tmp_path):
    comps, src, br = _comps()
    m = _Toy(refine="score")
    m.inner_comps = {t: {k: v for k, v in c.items() if k != whorl.ENS_NAME}
                     for t, c in comps.items()}
    m.params_by_source = m._tune(m.inner_comps, src, br)
    m.heights = {"h0": 15.0, "h1": 15.0}
    test = {"h0": dict(m.inner_comps["t1"]), "h1": dict(m.inner_comps["t0"])}
    st = {"model": gates.frozen(m, test), "test": test, "test_ids": ["h0", "h1"],
          "test_src": ["SE", "FI"], "test_h": [15.0, 15.0], "repeat": 0, "fold": 0}
    heat = {"tr": {t: c[whorl.ENS_NAME][:1400] for t, c in comps.items()},
            "te": {"h0": comps["t1"][whorl.ENS_NAME], "h1": comps["t0"][whorl.ENS_NAME]}}
    base = gates.predict_rows(st, sources=("SE",))
    same = gates.with_ensemble(st, src, br, "SE", heat, (0.0,))
    assert gates.predict_rows(st, same, sources=("SE",)) == base
    v = gates.with_ensemble(st, src, br, "SE", heat, ensemble.ENS_GRID)
    assert v.params_by_source["SE"]["wj"] > 0
    assert v.params_by_source["FI"] == m.params_by_source["FI"]  # other sources untouched
    z = np.array([r[4] for r in gates.predict_rows(st, v, sources=("SE",))])
    z = z[(z > LAB.min() - 0.05) & (z < LAB.max() + 0.05)]  # tuning scores only these
    assert len(z) and np.abs(z[:, None] - LAB[None, :]).min(axis=1).max() < 0.02
    assert whorl.ENS_NAME not in st["test"]["h0"]  # the saved fold is not changed
    fixed = gates.with_ensemble(st, src, br, "SE", heat, ensemble.ENS_GRID, fixed_thr=0.4)
    assert fixed.params_by_source["SE"]["thr"] == 0.4


def test_features_of_a_synthetic_cloud_are_cached_with_meta(cache, tmp_path):
    f = _cloud(tmp_path / "1.laz")
    assert ensemble.cache_features("1", f).startswith("bins")
    assert ensemble.cache_features("1", f) == "cached"
    d = ensemble.load_features("1")
    assert d["X"].shape[0] == len(d["zb"]) and np.isfinite(d["X"]).all()
    assert np.allclose(d["zb"][:3], [0.005, 0.015, 0.025])
    r13 = np.interp(1.3, d["sz"], d["sr"])
    assert 0.07 < r13 < 0.14  # true radius at 1.3 m: 0.12 * (1 - 1.3 / 9) = 0.103


def test_heat_is_trained_once_cached_and_reused(cache, tmp_path, monkeypatch):
    monkeypatch.setitem(ensemble.NET_CFG, "epochs", 1)
    monkeypatch.setitem(ensemble.NET_CFG, "steps_per_epoch", 2)
    monkeypatch.setitem(ensemble.NET_CFG, "crop", 128)
    monkeypatch.setitem(ensemble.NET_CFG, "width", 16)
    for i in range(3):
        ensemble.cache_features(f"{i + 1}", _cloud(tmp_path / f"{i + 1}.laz", seed=i, n=8000))
    lab = {t: np.array([1.5, 2.5, 3.5, 4.5, 5.5]) for t in ("1", "2", "3")}
    h = ensemble.fit_heat(["1", "2"], ["3"], lab, seed=0, device="cpu")
    assert len(h["3"]) == len(ensemble.load_features("3")["zb"])
    assert ((h["3"] >= 0) & (h["3"] <= 1)).all()
    again = ensemble.fit_heat(["2", "1"], ["3", "1"], lab, seed=0, device="cpu", train_ok=False)
    assert np.array_equal(again["3"], h["3"]) and len(again["1"])
    with pytest.raises(RuntimeError):
        ensemble.fit_heat(["1", "2"], ["3"], lab, seed=1, device="cpu", train_ok=False)


def test_fold_sets_cover_the_trees_and_hold_the_inner_splits():
    ids = [f"{100 + i}" for i in range(20)] + [f"plot{p}_tree{i}" for p in range(5) for i in range(3)] \
        + [f"{s}_{i}" for s in ("west", "edge", "north", "center", "road") for i in range(3)]
    trees = pd.DataFrame({"TreeID": ids})
    trees["source"] = ["FI" if t[0].isdigit() else "NO" if t.startswith("plot") else "SE" for t in ids]
    cfg = {"model": "whorl", "n_folds": 5, "fi_group": "tree", "whorl": {}}
    out = ensemble.sets(trees, cfg, "std", [0])
    assert len(out) == 5
    assert sorted(t for s in out for t in s["test"]) == sorted(ids)
    for s in out:
        assert not set(s["train"]) & set(s["test"]) and len(s["inner"]) == 3
        assert sorted(t for _, b in s["inner"] for t in b) == sorted(s["train"])
        jobs = ensemble.set_jobs(s)
        assert len(jobs) == 4 and jobs[-1] == (s["train"], s["test"])


def test_stem_weights_pick_the_mix_with_the_lowest_weighted_error():
    rows = []
    for t, w in (("101", 1.0), ("102", 3.0)):
        for z in (0.6, 1.3, 2.0):
            # c6 too high, c4 too low by the same amount: the half and half mix is exact
            rows += [{"member": "c6", "TreeID": t, "source": "FI", "z": z, "e": 0.01},
                     {"member": "c4", "TreeID": t, "source": "FI", "z": z, "e": -0.01},
                     {"member": "jk", "TreeID": t, "source": "FI", "z": z, "e": 0.05}]
    err = pd.DataFrame(rows)
    wt = ensemble.tune_stem_weights(err, pd.Series({"101": 1.0, "102": 3.0}))
    assert wt["FI"] == (0.5, 0.5, 0.0)
    assert len(ensemble.STEM_GRID) == 15 and all(sum(c) == 1 for c in ensemble.STEM_GRID)


def test_error_overlap_counts_misses_and_far_false_positives_both_ways():
    lab = np.array([1.0, 2.0, 3.0, 4.0])
    ours = np.array([1.0, 2.0, 2.6])  # misses 3 and 4; 2.6 is a far false positive
    theirs = np.array([1.0, 3.0, 3.5])  # misses 2 and 4; 3.5 is far
    o = ensemble.error_overlap(ours, theirs, lab)
    assert o["miss_ours"] == 2 and o["miss_ours_theirs_hit"] == 1  # they get 3.0
    assert o["far_ours"] == 1 and o["far_ours_theirs_clear"] == 1  # nothing of theirs near 2.6
    assert o["miss_theirs"] == 2 and o["miss_theirs_ours_hit"] == 1  # we get 2.0
    assert o["far_theirs"] == 1 and o["far_theirs_ours_clear"] == 1


def _stem_rows():
    rows = []
    for rep in (0, 1):
        for t, s in (("101", "FI"), ("201", "FI"), ("road_001", "SE"), ("plot1_tree1", "NO")):
            for z in (0.6, 1.3, 2.0):
                for m, e in (("c6", 0.02), ("c4", -0.02), ("jk", 0.04)):
                    rows.append({"member": m, "repeat": rep, "fold": 0, "TreeID": t, "source": s,
                                 "H": 10.0, "z": z, "e": e})
    return pd.DataFrame(rows)


def test_stem_variants_average_the_errors_with_the_fold_weights():
    wts = pd.DataFrame([{"repeat": r, "fold": 0, "source": s, "w_c6": 0.5, "w_c4": 0.5, "w_jk": 0.0}
                        for r in (0, 1) for s in ("FI", "SE", "NO")])
    v = ensemble.stem_variants(_stem_rows(), wts)
    assert np.allclose(v["a3"].e, 0.0) and np.allclose(v["ens"].e, 0.0)
    assert np.allclose(v["jk"].e, 0.04) and len(v["c6"]) == 24
    with pytest.raises(RuntimeError):
        ensemble.stem_variants(_stem_rows(), wts[wts.source != "NO"])


def test_paired_all_gains_when_every_group_improves_and_drops_the_best_group():
    from pcw import stemcand
    v = ensemble.stem_variants(_stem_rows(), pd.DataFrame(
        [{"repeat": r, "fold": 0, "source": s, "w_c6": 0.5, "w_c4": 0.5, "w_jk": 0.0}
         for r in (0, 1) for s in ("FI", "SE", "NO")]))
    w = pd.Series(1.0, index=["101", "201", "road_001", "plot1_tree1"])
    base, cand = stemcand.group_table(v["c6"], w), stemcand.group_table(v["ens"], w)
    r = ensemble.paired_all(base, cand, n_boot=200)
    assert r["gain"] == pytest.approx(0.02) and r["share"] == 1.0 and r["pass"]
    assert ensemble.paired_all(cand, base, n_boot=200)["pass"] is False


class _Served(whorl.WhorlModel):
    def __init__(self, served, **kw):
        super().__init__(**kw)
        self.served = served
        self.models = {}

    def _components(self, models, tid, source):
        return self.served[tid]


def test_final_whorls_blend_the_member_for_the_test_trees_and_leave_the_model_alone():
    comps, src, br = _comps()
    m = _Served({}, refine="score")
    m.inner_comps = {t: {k: v for k, v in c.items() if k != whorl.ENS_NAME} for t, c in comps.items()}
    m.params_by_source = m._tune(m.inner_comps, src, br)
    m.served = {"h0": dict(m.inner_comps["t1"])}
    heat = {"tr": {t: c[whorl.ENS_NAME][:1400] for t, c in comps.items()},
            "te": {"h0": comps["t1"][whorl.ENS_NAME]}}
    own = {"h0": np.asarray(m.predict_whorls("SE", 15.0, "h0"), float)}
    zero, _ = ensemble.final_whorls(m, src, br, "SE", heat, {"h0": 15.0}, grid=(0.0,))
    assert np.array_equal(zero["h0"], own["h0"])  # weight 0 is the model itself
    blend, par = ensemble.final_whorls(m, src, br, "SE", heat, {"h0": 15.0})
    assert par["wj"] > 0 and len(blend["h0"]) > 0
    assert "wj" not in m.params_by_source["SE"]  # the final model is not changed
    assert np.array_equal(np.asarray(m.predict_whorls("SE", 15.0, "h0"), float), own["h0"])


def _script():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("ens_script", Path("scripts") / "ensemble.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_whorl_rejects_sources_other_than_se(capsys):
    # regression: build_whorl accepted FI or NO and would have built an unchecked zip
    mod = _script()
    assert mod.parse(["build_whorl", "--whorl", "SE"]).whorl == ["SE"]
    for bad in (["FI"], ["SE", "NO"], []):
        with pytest.raises(SystemExit):
            mod.parse(["build_whorl", "--whorl", *bad])
        assert "build_whorl --whorl takes only SE" in capsys.readouterr().err
    assert mod.parse(["build", "--stem", "FI"]).stem == ["FI"]


def test_stem_lines_swap_replaces_only_the_c6_member_with_the_same_weights(monkeypatch):
    from pcw import cv, stemcand, submit
    from pcw import stem as stem_mod
    trees = pd.DataFrame({"TreeID": ["101", "102", "103"], "source": "FI", "height": 20.0})
    z = np.array([0.0, 0.6, 1.3, 2.0])
    member = {"q30": 0.30, None: 0.20, "joint": 0.26}  # constant D of each model, by radius

    class Fake:
        def __init__(self, radius=None, **kw):
            self.d = member[radius]

        def fit(self, *a):
            return self

    monkeypatch.setattr(stem_mod, "StemModel", lambda **kw: Fake(kw.get("radius")))
    monkeypatch.setattr(submit, "predict_trees",
                        lambda m, names, h: ({}, {t: (z, np.full(len(z), m.d)) for t in names}, {}))
    monkeypatch.setattr(ensemble, "member_errors", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(ensemble, "tune_stem_weights", lambda e, w: {"FI": (0.5, 0.25, 0.25)})
    monkeypatch.setattr(ensemble, "jk_stem", lambda *a, **k: (lambda t, s: (z, np.full(len(z), 0.10)), {}))
    monkeypatch.setattr(cv, "folds_for", lambda *a, **k: np.array([0, 1, 2]))
    monkeypatch.setattr(stemcand, "STEM_KW", {})
    labels = {"v1": (None, None), "v2": (None, None)}
    heights = {"201": 20.0, "202": 18.0}
    lines, wt, c6, sw = ensemble.stem_lines("FI", trees, labels, heights, None, swap_radius="joint")
    d = {float(x.split(",")[2]) for x in lines}
    d_sw = {float(x.split(",")[2]) for x in sw}
    assert d == {0.5 * 0.30 + 0.25 * 0.20 + 0.25 * 0.10}
    assert d_sw == {0.5 * 0.26 + 0.25 * 0.20 + 0.25 * 0.10}
    assert {float(x.split(",")[2]) for x in c6} == {0.30} and wt == (0.5, 0.25, 0.25)
    assert ensemble.stem_lines("FI", trees, labels, heights, None)[3] is None
