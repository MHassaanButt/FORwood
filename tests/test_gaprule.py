import numpy as np

from pcw import gaprule

N = 800


def _score(peaks, values, n=N):
    s = np.zeros(n)
    for i, v in zip(peaks, values):
        s[i] = v
    return s


def test_off_setting_and_short_lists_leave_the_peaks_alone():
    idx = np.array([300, 100, 200])
    s = _score(idx, [0.9, 0.9, 0.9])
    assert list(gaprule.apply(s, idx, *gaprule.OFF)) == [100, 200, 300]
    assert list(gaprule.apply(s, idx[:2], 0.5, 1.6, 0.03)) == [100, 300]
    assert gaprule.OFF in gaprule.RULE_GRID and len(gaprule.RULE_GRID) == 4 * (1 + 3 * 3)
    assert len(set(gaprule.RULE_GRID)) == len(gaprule.RULE_GRID)


def test_local_spacing_is_the_median_gap_nearby_or_the_global_median():
    z = np.array([1.0, 1.3, 1.6, 1.9, 2.2, 6.0, 6.5])
    m = gaprule.local_spacing(z, np.array([1.5, 6.25]))
    assert np.isclose(m[0], 0.3)
    assert np.isclose(m[1], np.median(np.diff(z)))  # under three gaps within 1.5 m of 6.25


def test_suppression_drops_the_weaker_of_a_close_pair():
    regular = list(range(100, 701, 30))
    idx = np.array(sorted(regular + [405]))
    s = _score(idx, [0.9] * len(idx))
    s[405], s[400] = 0.5, 0.95
    out = gaprule.apply(s, idx, 0.5, 0.0, 0.03)
    assert 405 not in out and 400 in out and len(out) == len(regular)
    assert 405 in gaprule.apply(s, idx, 0.1, 0.0, 0.03)  # 5 cm is above 0.1 of 30 cm


def test_fill_adds_the_strongest_weak_maximum_inside_a_wide_gap():
    regular = [i for i in range(100, 701, 30) if i != 400]  # one whorl missing: a 60 cm gap
    s = _score(regular, [0.9] * len(regular))
    s[398], s[404] = 0.07, 0.05  # weak maxima in the gap
    s[375] = 0.2  # strong but within 0.35 of the spacing of an end
    out = gaprule.apply(s, np.array(regular), 0.0, 1.6, 0.03)
    assert 398 in out and 404 not in out and 375 not in out and len(out) == len(regular) + 1
    assert list(gaprule.apply(s, np.array(regular), 0.0, 1.6, 0.1)) == regular  # tlow too high
    assert list(gaprule.apply(s, np.array(regular), 0.0, 2.1, 0.03)) == regular  # gap 2 x only


def test_fill_candidates_need_a_strict_maximum_over_two_bins_each_side():
    s = np.array([0, 0.2, 0.1, 0.3, 0.1, 0, 0, 0.5, 0.5, 0, 0, 0, 0.4, 0, 0, 0, 0.04, 0, 0])
    assert list(gaprule.fill_candidates(s, 0.05)) == [3, 12]  # ties and low maxima left out
