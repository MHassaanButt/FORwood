import numpy as np
import pandas as pd
import pytest

from pcw import inner, stem, stemcand


def _q_data(n, base=0.10, spread=0.02):
    """q10 to q50 radii that rise by `spread` from q10 to q50."""
    return {f"q{q}": np.full(n, base + spread * (q - 10) / 40) for q in inner.QUANTILES}


def _item(h=20.0, n=80, level=lambda z: 30.0, seed=0, track_off=0.0, spread=0.02):
    """One tree: slices every 0.25 m, quantile radii, and a label whose radius is the quantile radius
    at level(z) (label D given every 0.5 m)."""
    rng = np.random.default_rng(seed)
    z = np.arange(0.125, 0.25 * n, 0.25)
    base = 0.10 + rng.normal(0, 0.003, len(z))
    data = {f"q{q}": base + spread * (q - 10) / 40 for q in inner.QUANTILES}
    lev = np.array([level(v) for v in z])
    y = base + spread * (lev - 10) / 40
    geo = {"z": z, "ok": np.ones(len(z), bool), "r_raw": y + track_off, "cover": np.full(len(z), 0.8)}
    zr = np.arange(0.0, 0.25 * n, 0.5)
    ref = pd.DataFrame({"TreeID": "t", "Z": zr, "D": 2 * np.interp(zr, z, y)})
    return geo, data, h, ref


def test_radius_at_level_interpolates_between_the_quantile_radii():
    d = _q_data(3)
    assert radius_at(d, 10)[0] == pytest.approx(0.10)
    assert radius_at(d, 50)[0] == pytest.approx(0.12)
    assert radius_at(d, 35)[0] == pytest.approx(0.1125)
    assert radius_at(d, 5)[0] == pytest.approx(0.10)  # clipped to the range
    out = stemcand.radius_at_level(d, np.array([10.0, 30.0, 50.0]))
    assert out == pytest.approx([0.10, 0.11, 0.12])


def radius_at(d, level):
    return stemcand.radius_at_level(d, level)


def test_ramp_recovers_a_falling_level_and_keeps_it_non_increasing():
    level = lambda z: float(np.interp(z, [2, 8, 12, 19], [48, 38, 28, 18]))
    items = [_item(n=100, level=level, seed=i) for i in range(10)]
    r = stemcand.RampRadius().fit(items)
    assert r.levels == pytest.approx([48, 38, 28, 18], abs=1.0)
    assert np.all(np.diff(r.levels) <= 0)
    g = r.geo(items[0][0], items[0][1], 20.0)
    assert np.all(np.diff(r.level(np.linspace(0, 25, 50))) <= 1e-9)
    assert g["ok"].all() and np.isfinite(g["r_raw"]).all()
    # a rising bias in the labels cannot give a rising ramp
    up = lambda z: float(np.interp(z, [2, 8, 12, 19], [20, 30, 40, 50]))
    r2 = stemcand.RampRadius().fit([_item(n=100, level=up, seed=i) for i in range(10)])
    assert np.all(np.diff(r2.levels) <= 0)


def test_ramp_keeps_the_prior_where_a_band_has_too_few_slices():
    r = stemcand.RampRadius().fit([_item(n=20, level=lambda z: 40.0, seed=i) for i in range(6)])
    assert r.levels[0] == pytest.approx(40.0, abs=1.0)  # the 0 to 4 m band is fitted
    assert r.levels[1] == 40.0 and r.levels[3] == min(40.0, stemcand.BAND_PRIOR[3])  # prior, then non increasing


def test_blend_recovers_a_weight_that_falls_with_relative_height():
    items = []
    for i in range(12):
        geo, data, h, ref = _item(n=80, seed=i)
        geo["cover"] = np.random.default_rng(i).uniform(0.3, 1.0, len(geo["z"]))
        q30 = data["q30"]
        track = q30 + 0.01
        u = geo["z"] / h
        w = 0.8 - 0.5 * u
        y = w * track + (1 - w) * q30
        geo = {**geo, "r_raw": track}
        ref = pd.DataFrame({"TreeID": "t", "Z": geo["z"], "D": 2 * y})
        items.append((geo, data, h, ref))
    b = stemcand.BlendRadius().fit(items)
    assert b.coef == pytest.approx([0.8, 0.0, -0.5], abs=0.05)
    g = b.geo(items[0][0], items[0][1], items[0][2])
    assert g["r_raw"] == pytest.approx(items[0][3].D.to_numpy() / 2, abs=2e-4)
    # a slice without a q30 radius is dropped, as for the q30 variant
    d = dict(items[0][1])
    d["q30"] = d["q30"].copy()
    d["q30"][3] = np.nan
    assert not b.geo(items[0][0], d, 20.0)["ok"][3]


def test_anchor_scales_the_taper_on_the_last_segment():
    z = np.arange(0.5, 12.0, 0.25)
    d = 0.3 * (1 - z / 20.0) ** 1.2
    d = d * (1 + 0.04 * np.sin(z * 7))  # a ripple on the last fits
    n = 80
    zg = np.arange(0.125, 0.25 * n, 0.25)
    ok = np.zeros(n, bool)
    r = np.full(n, np.nan)
    for zf, df in zip(z, d):
        i = int(np.argmin(np.abs(zg - zf)))
        ok[i], r[i] = True, df / 2
    geo = {"z": zg, "ok": ok, "r_raw": r, "n_in": np.where(ok, 300.0, np.nan),
           "cover": np.where(ok, 0.8, np.nan)}
    grid = np.arange(0.0, 20.0, 0.5)
    plain, info = stem.build_profile(geo, 20.0, grid, 1.2)
    anch, _ = stem.build_profile(geo, 20.0, grid, 1.2, anchor=2.0)
    above = (grid > info["hi"]) & (plain > 0.01)
    ratio = anch[above] / plain[above]
    assert np.allclose(ratio, ratio[0]) and abs(ratio[0] - 1) > 1e-4  # one scale change, not a shape change
    seg = info["z"] >= info["hi"] - 2.0
    expect = np.average(info["s"][seg] / stem.taper_curve(info["z"][seg], info["a"], info["b"], 20.0),
                        weights=info["w"][seg])
    assert anch[above][0] == pytest.approx(expect * stem.taper_curve(grid[above][0], info["a"],
                                                                      info["b"], 20.0))
    assert np.allclose(anch[grid <= info["hi"]], plain[grid <= info["hi"]])


def _no_set(gamma0=0.25, n=14, seed=0):
    rng = np.random.default_rng(seed)
    curve = np.linspace(1.6, 0.0, len(stem.U_SHAPE)) ** 1.3 + 0.02
    curve = curve / np.interp(0.05, stem.U_SHAPE, curve)  # D / D13 near the base
    feats, heights, groups, rows = {}, {}, {}, []
    for i in range(n):
        h = float(rng.uniform(22, 32))
        f = {"H": h, "w95_50": rng.uniform(1, 3), "w95_70": rng.uniform(1, 3),
             "w95_90": rng.uniform(1, 3), "w4_low": rng.uniform(0.2, 0.45)}
        s = 0.01 * h + 0.2 * f["w4_low"] + 0.01 * f["w95_70"]
        z = np.arange(0.0, h, 0.5)
        u = z / h
        d = s * np.interp(u, stem.U_SHAPE, curve) * (1 + gamma0 * (u - 0.5))
        t = f"plot{i // 2}_tree{i}"
        feats[t], heights[t], groups[t] = f, h, f"plot{i // 2}"
        rows.append(pd.DataFrame({"TreeID": t, "Z": z, "D": d}))
    return feats, heights, groups, pd.concat(rows, ignore_index=True), curve


def test_no_joint_recovers_scale_and_taper_term():
    feats, heights, groups, ref, curve = _no_set(gamma0=0.25)
    w = pd.Series(1.0, index=list(feats))
    m = stemcand.NoJoint(alpha=1e-6, lams=(0.01, 0.1, np.inf)).fit(feats, heights, ref, w, groups, curve)
    assert m.gamma == pytest.approx(0.25, abs=0.03) and np.isfinite(m.lam)
    t = next(iter(feats))
    z = np.arange(0.0, heights[t], 0.5)
    got = m.predict(feats[t], z, heights[t])
    want = ref[ref.TreeID == t].D.to_numpy()
    assert np.abs(got - want).max() < 0.01 * want.max()


def test_no_joint_switches_the_taper_term_off_when_there_is_none():
    feats, heights, groups, ref, curve = _no_set(gamma0=0.0, seed=2)
    rng = np.random.default_rng(5)
    ref = ref.assign(D=ref.D + rng.normal(0, 0.01, len(ref)))
    w = pd.Series(1.0, index=list(feats))
    m = stemcand.NoJoint(alpha=1e-6, lams=(1.0, 10.0, np.inf)).fit(feats, heights, ref, w, groups, curve)
    assert abs(m.gamma) < 0.06  # off, or shrunk to almost nothing


def test_no_joint_weights_pull_the_fit_to_the_heavy_trees():
    feats, heights, groups, ref, curve = _no_set(gamma0=0.0, seed=3)
    ids = list(feats)
    ref = ref.copy()
    heavy = ids[:3]
    ref.loc[ref.TreeID.isin(heavy), "D"] *= 1.2
    w1 = pd.Series(1.0, index=ids)
    w2 = pd.Series(np.where(pd.Index(ids).isin(heavy), 20.0, 1.0), index=ids)
    a = stemcand.NoJoint(lams=(np.inf,)).fit(feats, heights, ref, w1, groups, curve)
    b = stemcand.NoJoint(lams=(np.inf,)).fit(feats, heights, ref, w2, groups, curve)
    assert b.scale(feats[heavy[0]]) > a.scale(feats[heavy[0]])


def _tab(sse_base, sse_cand, wn=None):
    """Group tables with FI blocks f1..f6, SE sites s1..s5, NO plots p1..p8."""
    idx = ([("FI", f"f{i}") for i in range(6)] + [("SE", f"s{i}") for i in range(5)]
           + [("NO", f"p{i}") for i in range(8)])
    idx = pd.MultiIndex.from_tuples(idx, names=["source", "group"])
    wn = np.full(len(idx), 100.0) if wn is None else wn
    return (pd.DataFrame({"sse": sse_base, "wn": wn}, index=idx),
            pd.DataFrame({"sse": sse_cand, "wn": wn}, index=idx))


def test_paired_test_passes_an_even_gain_and_fails_a_gain_from_one_group():
    n = 19
    base_sse = np.full(n, 0.02)
    cand = base_sse.copy()
    cand[6:11] *= 0.5  # SE halved in every site
    b, c = _tab(base_sse, cand)
    r = stemcand.paired_test(b, c, "SE", n_boot=500)
    assert r["gain"] > 1e-4 and r["share"] > 0.99 and r["drop_gain"] > 1e-4 and r["pass"]
    cand = base_sse.copy()
    cand[6] *= 0.0  # the whole gain is one site
    cand[7:11] *= 1.02
    b, c = _tab(base_sse, cand)
    r = stemcand.paired_test(b, c, "SE", n_boot=500)
    assert r["drop_group"] == "s0" and r["drop_gain"] < r["gain"] and not r["pass"]


def test_paired_test_rejects_a_loss_and_a_gain_below_the_bar():
    base_sse = np.full(19, 0.02)
    worse = base_sse.copy()
    worse[6:11] *= 1.3
    b, c = _tab(base_sse, worse)
    r = stemcand.paired_test(b, c, "SE", n_boot=300)
    assert r["gain"] < 0 and r["share"] < 0.05 and not r["pass"]
    tiny = base_sse.copy()
    tiny[6:11] *= 0.999
    b, c = _tab(base_sse, tiny)
    r = stemcand.paired_test(b, c, "SE", n_boot=300)
    assert 0 < r["gain"] < 1e-4 and not r["pass_gain"] and not r["pass"]


def test_paired_test_only_changes_the_named_source_and_is_reproducible():
    base_sse = np.linspace(0.01, 0.03, 19)
    cand = base_sse * 0.8
    b, c = _tab(base_sse, cand)
    one = stemcand.paired_test(b, c, "FI", n_boot=200, seed=3)
    again = stemcand.paired_test(b, c, "FI", n_boot=200, seed=3)
    assert one == again
    only_fi = stemcand.swap(b, c, "FI")
    assert (only_fi.sse.to_numpy()[6:] == b.sse.to_numpy()[6:]).all()
    assert stemcand.pooled_rmse(only_fi) < stemcand.pooled_rmse(b)


def test_group_table_averages_repeats_and_groups_fi_by_hundreds_digit():
    err = pd.DataFrame({"repeat": [0, 0, 0, 1, 1, 1], "TreeID": ["101", "150", "west_001"] * 2,
                        "e": [0.1, 0.2, 0.3, 0.2, 0.2, 0.3]})
    w = pd.Series({"101": 1.0, "150": 2.0, "west_001": 1.0})
    t = stemcand.group_table(err, w)
    assert t.loc[("FI", "1"), "sse"] == pytest.approx((0.01 + 0.08 + 0.04 + 0.08) / 2)
    assert t.loc[("FI", "1"), "wn"] == pytest.approx(3.0)
    assert t.loc[("SE", "west"), "sse"] == pytest.approx(0.09)


def test_switch_takes_q30_below_the_switch_height_and_the_tracked_radius_above():
    geo, data, h, _ = _item(h=20.0, n=80, track_off=0.02)
    r = stemcand.SwitchRadius(s=0.5)
    g = r.geo(geo, data, h)
    low = geo["z"] < 10.0
    assert g["r_raw"][low] == pytest.approx(data["q30"][low])
    assert g["r_raw"][~low] == pytest.approx(geo["r_raw"][~low])
    assert r.params() == {"switch": 0.5}
    # a slice without q30 is dropped below the switch, kept above it
    d = dict(data)
    d["q30"] = d["q30"].copy()
    d["q30"][[2, 70]] = np.nan
    g2 = r.geo(geo, d, h)
    assert not g2["ok"][2] and g2["ok"][70]
    # s = 0 is the tracked radius everywhere, s = 1 the q30 radius below the top
    assert stemcand.SwitchRadius(0.0).geo(geo, data, h)["r_raw"] == pytest.approx(geo["r_raw"])
    assert stemcand.SwitchRadius(1.0).geo(geo, data, h)["r_raw"] == pytest.approx(data["q30"])


def test_stem_model_accepts_the_switch_radius_with_its_height():
    m = stem.StemModel(radius="switch", radius_cfg={"s": 0.6})
    assert m.radius == "switch" and m.radius_cfg == {"s": 0.6}
    with pytest.raises(ValueError):
        stem.StemModel(radius="nope")


def _switch_set():
    ids = [f"{100 + i}" for i in range(9)] + [f"road_{i:03d}" for i in range(3)] \
        + [f"west_{i:03d}" for i in range(3)]
    src = ["FI"] * 9 + ["SE"] * 6
    trees = pd.DataFrame({"TreeID": ids, "source": src, "height": 20.0})
    zr = np.array([0.6, 1.3, 2.0, 3.0, 4.0, 5.0])
    st2 = pd.concat([pd.DataFrame({"TreeID": t, "Z": zr, "D": 0.3 - 0.01 * zr}) for t in ids],
                    ignore_index=True)
    return trees, st2, pd.Series(1.0, index=ids)


def test_choose_switch_finds_the_height_with_the_lowest_inner_error_on_the_named_source():
    trees, st2, w = _switch_set()

    def fake(best_fi, best_se):
        def fp(tr, s):
            assert set(tr.TreeID) < set(trees.TreeID)  # fitted on inner training trees only
            def pred(t, src, h):
                ref = st2[st2.TreeID == t]
                off = s - (best_fi if src == "FI" else best_se)
                return ref.Z.to_numpy(), ref.D.to_numpy() + 0.01 * off
            return pred
        return fp

    s, mse = stemcand.choose_switch(trees, None, None, st2, w, {}, seed=0, fit_predict=fake(0.6, 0.4))
    assert s == 0.6 and mse[0.6] == pytest.approx(0.0, abs=1e-12)
    assert set(mse) == set(stemcand.SWITCH_GRID)
    s_se, _ = stemcand.choose_switch(trees, None, None, st2, w, {}, seed=0, source="SE",
                                     fit_predict=fake(0.6, 0.4))
    assert s_se == 0.4
    # ties go to the lower height
    s_tie, _ = stemcand.choose_switch(trees, None, None, st2, w, {}, seed=0,
                                      fit_predict=lambda tr, s: (lambda t, src, h: (
                                          st2[st2.TreeID == t].Z.to_numpy(),
                                          st2[st2.TreeID == t].D.to_numpy())))
    assert s_tie == min(stemcand.SWITCH_GRID)
