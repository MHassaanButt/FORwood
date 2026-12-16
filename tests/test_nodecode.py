import itertools

import numpy as np
import pandas as pd
import pytest

from pcw import nodecode as nd


def test_uniform_mass_spreads_each_tooth_over_its_11_cm_and_keeps_the_total():
    m = nd.tooth_mass([0.30, 0.41], [0.5, 0.2], rows=100)
    assert m.sum() == pytest.approx(0.7)
    assert np.allclose(m[25:36], 0.5 / 11) and np.allclose(m[36:47], 0.2 / 11)
    assert m[24] == 0 and m[47] == 0


def test_heat_mass_follows_the_heat_and_falls_back_to_uniform_without_heat():
    heat = np.zeros(100)
    heat[32] = 1.0  # rows 32 covers [32, 33) cm: positions 32 and 33 share it
    m = nd.tooth_mass([0.30], [0.6], rows=100, heat=heat)
    assert m[32] == pytest.approx(0.3) and m[33] == pytest.approx(0.3) and m.sum() == pytest.approx(0.6)
    m0 = nd.tooth_mass([0.30], [0.6], rows=100, heat=np.zeros(100))
    assert np.allclose(m0[25:36], 0.6 / 11)


def test_mass_outside_the_tree_is_dropped():
    m = nd.tooth_mass([0.02], [1.1], rows=50)
    assert m.sum() == pytest.approx(1.1 * 8 / 11)


def test_window_mass_at_a_tooth_centre_is_its_probability():
    m = nd.tooth_mass([0.30, 0.41], [0.5, 0.2], rows=100)
    w = nd.window_mass(m)
    assert w[30] == pytest.approx(0.5) and w[41] == pytest.approx(0.2)
    assert w[35] == pytest.approx(0.5 * 6 / 11 + 0.2 * 5 / 11)


def _brute(w, k, gap):
    best = -np.inf
    for c in itertools.combinations(range(len(w)), k):
        if all(b - a >= gap for a, b in zip(c, c[1:])):
            best = max(best, sum(w[i] for i in c))
    return best


@pytest.mark.parametrize("seed", range(6))
def test_schedule_finds_the_best_set_of_spaced_centres(seed):
    rng = np.random.default_rng(seed)
    w = rng.random(14)
    for k in (1, 2, 3):
        got = nd.schedule(w, k, gap=4)
        assert len(got) == k and np.all(np.diff(got) >= 4)
        assert w[got].sum() == pytest.approx(_brute(w, k, 4))


def test_schedule_cuts_k_to_what_fits():
    assert list(nd.schedule(np.ones(12), 5, gap=11)) == [0, 11]
    assert len(nd.schedule(np.ones(5), 0)) == 0


def test_b1_with_uniform_mass_on_an_11_cm_comb_keeps_the_shipped_teeth():
    z = np.arange(30, 300, 11) / 100.0
    rng = np.random.default_rng(1)
    p = rng.random(len(z))
    keep = p > 0.6
    got = nd.b1_centres(z, p, keep, h=3.2)
    assert np.allclose(got, np.sort(z[keep]))


def test_b1_with_heat_moves_a_centre_to_the_peak():
    z = np.array([1.00, 1.11, 1.22])
    p = np.array([0.1, 0.9, 0.1])
    heat = np.zeros(200)
    heat[114:116] = 1.0  # the middle tooth's mass sits at 1.14 to 1.16 m
    got = nd.b1_centres(z, p, p > 0.5, h=1.9, heat=heat)
    # 1.19 m covers that mass and 8 of the 11 cm of the upper tooth (uniform, it has no heat)
    assert np.allclose(got, [1.19])
    got = nd.b1_centres(z, p * [0, 1, 0], p > 0.5, h=1.9, heat=heat)
    assert len(got) == 1 and 1.11 <= got[0] <= 1.19  # any centre whose window holds the peak


def test_end_probs_are_empirical_shares_and_leave_the_tree_out():
    s = {"a": (0.0, 1.0), "b": (0.2, 2.0), "c": (0.4, 3.0)}
    pb, pt = nd.end_probs([1.15, 1.35], h=10.0, start_h=1.0, samples=s)
    # z + 5 cm - start: 0.20 and 0.40 -> r1 <= 0.20: a, b; <= 0.40: all
    assert np.allclose(pb, [2 / 3, 1.0])
    pb, pt = nd.end_probs([8.0, 9.04], h=10.0, start_h=1.0, samples=s, leave="a")
    # h - z + 5 cm: 2.05 and 1.01 -> dtop <= 2.05: b; <= 1.01: none (a left out)
    assert np.allclose(pt, [0.5, 0.0])


def test_end_zones():
    z = np.arange(10) * 0.11
    keep = np.zeros(10, bool)
    keep[[3, 5, 7]] = True
    bot, top = nd.end_zones(z, keep)
    assert list(np.flatnonzero(bot)) == [0, 1, 2, 3, 4] and list(np.flatnonzero(top)) == [6, 7, 8, 9]
    b1, t1 = nd.end_zones(z, keep & (np.arange(10) == 3))
    assert b1.all() and t1.all()


def test_b2_keeps_the_interior_and_redecides_the_ends():
    z = np.arange(10) * 0.11 + 1.0
    keep = np.zeros(10, bool)
    keep[[3, 5, 7]] = True
    q = np.full(10, 0.0)
    q[[1, 9]] = 0.9  # add 1 and 9, drop 3 and 7 (q 0); 5 is interior and stays
    got = nd.b2_decode(z, None, keep, thr=0.2, q=q)
    assert np.allclose(got, z[[1, 5, 9]])


def test_b2_shift_moves_an_end_tooth_to_a_better_position_within_5_cm():
    z = np.array([1.00, 1.11, 1.22, 1.33])
    keep = np.array([True, False, True, True])
    q = np.where(keep, 0.9, 0.0)

    def qs(c):
        return np.where(np.asarray(c) == 103, 0.95, 0.5)

    got = nd.b2_decode(z, None, keep, thr=0.2, q=q, qshift=qs)
    assert np.allclose(got, [1.03, 1.22, 1.33])


def test_rule_needs_every_repeat_and_the_drop_bar():
    rows = []
    for r in range(3):
        for i, plot in enumerate(["p1", "p1", "p2", "p3", "p4", "p5"]):
            base = 0.4
            rows.append({"repeat": r, "TreeID": f"t{i}", "plot": plot, "decoder": "b", "f1": base})
            rows.append({"repeat": r, "TreeID": f"t{i}", "plot": plot, "decoder": "c",
                         "f1": base + (0.02 if r < 2 else -0.001)})
    out = nd.rule(pd.DataFrame(rows), "b", "c")
    assert out["pass_gain"] and not out["pass_repeats"] and not out["pass"]
