import numpy as np
import pytest

from pcw import decode, scoring


def test_start_height_line_is_recovered_and_clipped():
    h = np.array([20.0, 25.0, 30.0, 35.0])
    ab = decode.fit_start(h, 0.5 + 0.04 * h)
    assert ab[0] == pytest.approx(0.5) and ab[1] == pytest.approx(0.04)
    assert decode.start_height(ab, 30.0) == pytest.approx(1.7)
    assert decode.start_height((50.0, 0.0), 30.0) == 30.0
    assert decode.fit_start([20.0, 20.0], [1.0, 2.0]) == (1.5, 0.0)


def test_smart_comb_spacing_follows_relative_height():
    z = decode.smart_comb(20.0, 2.0, 0.5, 0.0)
    assert np.allclose(np.diff(z), 0.5) and z[0] == 2.0 and z[-1] <= 20.0
    z = decode.smart_comb(20.0, 2.0, 0.6, -0.4)  # gaps shrink toward the top
    d = np.diff(z)
    assert d[0] > d[-1] and np.all(np.diff(d) < 0)
    assert np.all(np.diff(decode.smart_comb(20.0, 1.0, 0.01, 0.0)) >= decode.GMIN - 1e-9)


def test_tuned_smart_comb_is_never_worse_than_the_plain_comb_at_the_same_start():
    rng = np.random.default_rng(0)
    heights = [20.0, 24.0, 28.0, 31.0]
    labels = [np.sort(rng.uniform(1.5, h, int(2 * h))) for h in heights]
    ab = decode.fit_start(heights, [z[0] for z in labels])
    best = decode.tune_smart_comb(heights, labels, ab)
    plain = np.mean([scoring.tree_f1(decode.smart_comb(h, decode.start_height(ab, h), 0.11, 0.0),
                                      lab) for h, lab in zip(heights, labels)])
    assert best["f1"] >= plain - 1e-12


def test_comb_at_twice_the_tolerance_matches_every_label_in_the_span():
    rng = np.random.default_rng(1)
    lab = np.cumsum(rng.uniform(0.3, 0.7, 40)) + 1.0
    h = float(lab[-1]) + 0.5
    z = decode.comb_at(h, lab[0] - 0.03)
    assert np.allclose(np.diff(z), 0.10) and z[0] == pytest.approx(lab[0] - 0.03)
    n_teeth = int(np.sum(z <= lab[-1] + scoring.TOL))
    assert scoring.tree_f1(z, lab) == pytest.approx(2 * len(lab) / (n_teeth + len(lab)))
    assert decode.comb_at(5.0, -1.0)[0] == 0.0


def test_comb_offset_moves_the_start_to_the_lowest_labels():
    heights = [20.0, 24.0, 28.0]
    labels = [np.arange(2.0, h, 0.5) for h in heights]
    best = decode.tune_comb_offset(heights, labels, (1.0, 0.0))  # start line 1 m too low
    assert best["offset"] == pytest.approx(1.0) and best["spacing"] == pytest.approx(0.10)
    assert best["f1"] == pytest.approx(np.mean([scoring.tree_f1(
        decode.comb_at(h, 2.0), lab) for h, lab in zip(heights, labels)]))


def test_gap_prior_peaks_at_the_common_gap():
    labels = [np.arange(1.0, 20.0, 0.5), np.arange(2.0, 15.0, 0.5)]
    lp = decode.gap_log_prior(labels)
    assert len(lp) == round((decode.GMAX - decode.GMIN) / decode.DZ) + 1
    i = int(np.argmax(lp))
    assert decode.GMIN + i * decode.DZ == pytest.approx(0.5, abs=0.011) and lp.max() == 0.0
    assert lp[0] < lp[i] - 2


def _score(labels, n=2500, width=0.01, noise=0.0, seed=0):
    zc = (np.arange(n) + 0.5) * decode.DZ
    s = np.exp(-0.5 * (np.abs(zc[:, None] - np.asarray(labels)[None, :]).min(axis=1) / width) ** 2)
    return s + noise * np.random.default_rng(seed).random(n)


def test_dp_follows_strong_evidence():
    lab = np.array([2.0, 2.4, 3.1, 3.5, 4.3, 5.0, 5.4, 6.2])
    logp = decode.gap_log_prior([np.arange(0, 20, 0.5)])
    idx = decode.dp_decode(_score(lab, n=700), 150, logp, w=3.0, theta=0.3, beta=0.1)
    z = (idx + 0.5) * decode.DZ
    assert scoring.tree_f1(z, lab) > 0.85


def test_dp_without_evidence_is_a_comb_at_the_prior_mode():
    logp = decode.gap_log_prior([np.arange(0, 20, 0.5)])
    idx = decode.dp_decode(np.zeros(2000), 100, logp, w=0.0, theta=0.0, beta=1.0)
    gaps = np.diff(idx) * decode.DZ
    assert np.allclose(gaps, 0.5, atol=0.011) and idx[0] >= 100 and idx[-1] >= 2000 - 150


def test_dp_with_no_prior_packs_whorls_at_the_minimum_gap():
    logp = decode.gap_log_prior([np.arange(0, 20, 0.5)])
    idx = decode.dp_decode(np.full(1000, 0.5), 0, logp, w=1.0, theta=0.0, beta=0.0)
    assert np.all(np.diff(idx) == round(decode.GMIN / decode.DZ))


def test_dp_respects_the_start_and_gap_limits_and_handles_short_input():
    logp = decode.gap_log_prior([np.arange(0, 20, 0.5)])
    s = np.random.default_rng(1).random(1500)
    idx = decode.dp_decode(s, 300, logp, w=1.0, theta=0.2, beta=0.3)
    g = np.diff(idx) * decode.DZ
    assert idx[0] >= 300 and g.min() >= decode.GMIN - 1e-9 and g.max() <= decode.GMAX + 1e-9
    assert len(decode.dp_decode(np.zeros(5), 0, logp, 1.0, 0.0, 0.0)) >= 0


def test_tune_dp_picks_a_setting_that_uses_the_evidence():
    lab = np.arange(2.0, 18.0, 0.45)
    scores = [_score(lab, n=2000, noise=0.05, seed=k) for k in range(3)]
    logp = decode.gap_log_prior([lab])
    best = decode.tune_dp(scores, [20.0] * 3, [lab] * 3, (1.7, 0.0), logp,
                          grid=[(1.0, 0.0, 0.0), (3.0, 0.3, 0.3)])
    assert best["theta"] == 0.3 and best["f1"] > 0.9


# ---------------------------------------------------------------- structured decoding
def _brute(emit, prior, height, beta):
    """All valid whorl sets of a tiny problem with their totals (the empty set has total 0)."""
    import itertools
    n = len(emit)
    ub = prior.u_bin((np.arange(n) + 0.5) * decode.DZ / height)
    out = [((), 0.0)]
    for r in range(1, n + 1):
        for s in itertools.combinations(range(n), r):
            tot, prev, ok = emit[s[0]], prior.n_prev, True
            for a, b in zip(s[:-1], s[1:]):
                g = b - a - prior.imin
                if not 0 <= g < prior.n_gap:
                    ok = False
                    break
                tot += beta * prior.table[ub[b], prev, g] + emit[b]
                prev = prior.gap_bin[g]
            if ok:
                out.append((s, tot))
    return out


def _tiny_prior(seed=0):
    rng = np.random.default_rng(seed)
    table = -rng.uniform(0, 2, (2, 3, 3))  # 2 height bands, 2 previous bands + none, gaps 2 to 4
    return decode.GapPrior.from_table(table, imin=2, prev_edges=[1], u_edges=[0.5])


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_chain_decode_finds_the_best_sequence_of_a_tiny_problem(seed):
    rng = np.random.default_rng(seed)
    prior = _tiny_prior(seed)
    emit = rng.normal(0.0, 1.5, 11)
    h = len(emit) * decode.DZ
    sets = _brute(emit, prior, h, beta=0.7)
    best = max(sets, key=lambda x: x[1])
    got = decode.chain_decode(emit, prior, h, beta=0.7)
    assert tuple(got) == best[0]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_chain_marginals_match_the_sum_over_all_sequences(seed):
    rng = np.random.default_rng(seed)
    prior = _tiny_prior(seed)
    emit = rng.normal(0.0, 1.5, 11)
    h = len(emit) * decode.DZ
    sets = _brute(emit, prior, h, beta=0.7)
    z = sum(np.exp(t) for _, t in sets)
    want = np.array([sum(np.exp(t) for s, t in sets if i in s) / z for i in range(len(emit))])
    np.testing.assert_allclose(decode.chain_marginals(emit, prior, h, beta=0.7), want, rtol=1e-8)


def test_chain_decode_returns_nothing_when_no_whorl_pays():
    prior = _tiny_prior()
    assert len(decode.chain_decode(np.full(9, -1.0), prior, 0.09, 1.0)) == 0
    assert len(decode.chain_decode(np.empty(0), prior, 1.0, 1.0)) == 0
    assert decode.chain_marginals(np.full(9, -30.0), prior, 0.09, 1.0).max() < 1e-9


def test_gap_prior_learns_height_band_and_previous_gap():
    # gaps of 0.40 m in the lower half and 0.20 m above; within the upper half a 0.20 m gap is
    # followed by 0.24 m and the other way round
    labs, hs = [], []
    for k in range(12):
        low = 1.0 + 0.40 * np.arange(11)
        up = low[-1] + np.cumsum(np.tile([0.20, 0.24], 10))
        labs.append(np.r_[low, up] + 0.01 * k)
        hs.append(11.0)
    p = decode.GapPrior(u_edges=(0.46,), n_prev=2, shrink=1.0).fit(labs, hs)

    def g(row):
        return (np.argmax(row) + p.imin) * decode.DZ

    assert p.table.shape[0] == 2 and p.n_prev == 2
    assert g(p.table[0, p.n_prev]) == pytest.approx(0.40, abs=0.011)
    short, long_ = p.gap_bin[20 - p.imin], p.gap_bin[24 - p.imin]
    assert short != long_
    assert g(p.table[1, short]) == pytest.approx(0.24, abs=0.011)
    assert g(p.table[1, long_]) == pytest.approx(0.20, abs=0.011)
    assert p.table.max() == 0.0 and np.isfinite(p.table).all()
    flat = decode.GapPrior(cond_u=False, cond_prev=False).fit(labs, hs)
    assert flat.table.shape[:2] == (1, 2) and (flat.gap_bin == 0).all()


def _regular_tree(n=1200, gap=30, weak=(5,), p_hi=0.9, p_weak=0.2):
    """Probability curve with a bump every gap bins; the bumps listed in weak are faint."""
    pos = np.arange(60, n - 30, gap)
    zc = np.arange(n)
    prob = np.full(n, 0.01)
    for k, c in enumerate(pos):
        prob = np.maximum(prob, (p_weak if k in weak else p_hi) * np.exp(-0.5 * ((zc - c) / 2.0) ** 2))
    return prob, pos


def test_chain_inserts_a_faint_whorl_only_when_the_spacing_prior_asks_for_it():
    prob, pos = _regular_tree()
    labs = [(pos + 0.5) * decode.DZ]
    prior = decode.GapPrior(cond_u=False, cond_prev=False, shrink=1.0).fit(labs, [12.0])
    emit = decode.chain_emission(prob, 0.45)
    without = decode.chain_decode(emit, prior, 12.0, beta=0.0)
    with_prior = decode.chain_decode(emit, prior, 12.0, beta=1.5)
    assert pos[5] not in without and len(without) == len(pos) - 1
    np.testing.assert_array_equal(with_prior, pos)
    m = decode.chain_marginals(emit, prior, 12.0, beta=1.5)
    assert decode.window_mass(m)[pos[5]] > 0.5 > prob[pos[5]]


def test_nms_keeps_the_stronger_of_two_close_maxima_in_score_order():
    s = -0.001 * np.arange(100.0)  # falling floor, so the flat end is not a maximum
    s[[10, 14, 40, 80]] = [0.5, 0.9, 0.7, 0.2]
    np.testing.assert_array_equal(decode.nms(s, 0.06), [14, 40, 80, 0])
    np.testing.assert_array_equal(decode.nms(s, 0.03), [14, 40, 10, 80, 0])


def test_greedy_hits_gives_each_label_to_one_position():
    np.testing.assert_array_equal(decode.greedy_hits([1.00, 1.03, 2.2, 1.96], [1.01, 2.0]),
                                  [1, 0, 0, 1])
    assert decode.greedy_hits([1.0], []).sum() == 0


def test_calibration_is_monotone_and_reflects_hit_rates():
    rng = np.random.default_rng(0)
    scores, labs = [], []
    for _ in range(20):
        s = np.zeros(1000)
        pos = np.arange(50, 950, 30)
        real = rng.random(len(pos)) < 0.5
        s[pos] = np.where(real, 0.8, 0.3) + rng.normal(0, 0.01, len(pos))
        hit = np.where(real, rng.random(len(pos)) < 0.9, rng.random(len(pos)) < 0.2)
        scores.append(s)
        labs.append((pos[hit] + 0.5) * decode.DZ)
    iso = decode.fit_calibration(scores, labs)
    lo, hi = iso.predict([0.3, 0.8])
    assert 0.1 < lo < 0.3 and 0.8 < hi <= 1.0
    assert (np.diff(iso.predict(np.linspace(0, 1, 50))) >= 0).all()


def test_counted_weight_is_the_share_of_trees_scored_that_close_to_the_top():
    tops = decode.top_weights([10.0, 10.0, 20.0], [[9.45], [8.95], [17.95]])
    np.testing.assert_allclose(tops, [0.5, 1.0, 2.0])
    np.testing.assert_allclose(decode.counted_weight([9.8, 9.4, 8.5, 7.0], 10.0, tops),
                               [0, 1 / 3, 2 / 3, 1])
    assert decode.counted_weight([1.0], 10.0, np.empty(0))[0] == 1.0


def test_expected_f1_select_takes_the_prefix_with_the_highest_expected_f1():
    p = np.zeros(200)
    p[[20, 60, 100, 140]] = [0.9, 0.8, 0.1, 0.45]
    # n_hat 2: F = 1.8/3, 3.4/4, 4.3/5 (0.86), 4.5/6 -> first three by probability
    np.testing.assert_array_equal(decode.expected_f1_select(p, 2.0, 0.10), [20, 60, 140])
    np.testing.assert_array_equal(decode.expected_f1_select(p, 2.0, 0.10, kappa=0.2), [20, 60])
    w = np.ones(200)
    w[100] = 0.0  # an unscored whorl costs nothing but gains nothing: the prefix stops before it
    np.testing.assert_array_equal(decode.expected_f1_select(p, 2.0, 0.10, w), [20, 60, 140])
    assert len(decode.expected_f1_select(np.zeros(50), 3.0, 0.10)) == 0


def test_expected_f1_decoder_fits_a_count_model_and_recovers_clear_whorls():
    rng = np.random.default_rng(1)
    probs, labs, hs = [], [], []
    for k in range(12):
        prob, pos = _regular_tree(n=900 + 30 * k, weak=())
        noise = rng.choice(np.setdiff1d(np.arange(70, 800), pos), 8, replace=False)
        prob[noise] = np.maximum(prob[noise], 0.15)
        probs.append(prob)
        labs.append((pos + 0.5) * decode.DZ)
        hs.append(len(prob) * decode.DZ)
    ef = decode.ExpectedF1().fit(probs, hs, labs)
    assert ef.c1 > 0 and ef.f1_inner > 0.99
    assert abs(ef.n_hat(probs[0], hs[0]) - len(labs[0])) < 2
    np.testing.assert_array_equal(ef.decode(probs[3], hs[3]),
                                  np.rint(labs[3] / decode.DZ - 0.5).astype(int))


def test_window_mass_counts_the_posterior_within_reach():
    m = np.zeros(100)
    m[[30, 33]] = [0.6, 0.3]
    w = decode.window_mass(m, half=5, smooth=0.01)
    assert w[31] == pytest.approx(0.9) and w[50] == pytest.approx(0.0, abs=1e-9)


def test_tune_chain_prefers_the_prior_when_whorls_are_regular_and_some_are_faint():
    probs, labs, hs = [], [], []
    for k in range(4):
        prob, pos = _regular_tree(weak=(3 + k, 9, 20))
        probs.append(prob)
        labs.append((pos + 0.5) * decode.DZ)
        hs.append(12.0)
    prior = decode.GapPrior(cond_u=False, cond_prev=False, shrink=1.0).fit(labs, hs)
    best = decode.tune_chain(probs, hs, labs, prior)
    assert best["beta"] > 0 and best["f1"] == pytest.approx(1.0)
    assert decode.mean_f1(labs[0], labs[0]) == 1.0


def test_calibrated_curve_keeps_the_maximum_of_the_score_on_a_flat_step():
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip").fit([0.0, 0.5, 0.6, 1.0], [0.0, 0.7, 0.7, 0.7])
    s = np.array([0.1, 0.52, 0.58, 0.55, 0.1])
    p = decode.calibrated(iso, s)
    assert int(np.argmax(p)) == 2 and abs(p[2] - 0.7) < 0.01 and (p >= 0).all() and (p <= 1).all()


def test_comb_cm_teeth_are_whole_centimetres_from_the_rounded_start():
    z = decode.comb_cm(20.004, 1.5349, 0.11)
    assert z[0] == 1.53 and np.allclose(np.diff(z), 0.11) and z[-1] <= 20.004 < z[-1] + 0.11
    np.testing.assert_allclose(np.round(z * 100), z * 100, atol=1e-9)  # whole centimetres
    assert decode.comb_cm(5.0, -0.4, 0.10)[0] == 0.0 and len(decode.comb_cm(5.0, 6.0, 0.10)) == 0
    with pytest.raises(ValueError):
        decode.comb_cm(5.0, 1.0, 0.105)


def test_tuned_comb_cm_counts_teeth_exactly_5cm_from_labels_and_is_a_decoder():
    from pcw import scoring
    hs = [20.0, 22.0, 25.0, 18.0]
    labs = [np.round(2.0 + np.arange(0, h - 3, 0.1) + (k % 2) * 0.05, 2) for k, h in enumerate(hs)]
    ab = decode.fit_start(hs, [lab[0] for lab in labs])
    best = decode.tune_comb_cm(hs, labs, ab)
    assert best["spacing"] in decode.CM_SPACINGS
    got = np.mean([scoring.tree_f1(decode.comb_cm(h, decode.start_height(ab, h) + best["offset"],
                                                   best["spacing"]), lab)
                   for h, lab in zip(hs, labs)])
    assert best["f1"] == pytest.approx(got, abs=1e-12) and best["f1"] > 0.8
    # teeth every 10 cm against labels every 10 cm offset by 5 cm: all exactly 5 cm apart, all match
    assert scoring.tree_f1(decode.comb_cm(10.0, 2.05, 0.10), np.round(np.arange(2.0, 9.0, 0.1), 2)) > 0.95
