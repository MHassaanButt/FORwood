import numpy as np
import pytest

from pcw import insertion

R = 0.10


def _geo(top=6.0):
    zc = np.arange(0.0, top, 0.1)
    n = len(zc)
    return {"z": zc, "cx": np.zeros(n), "cy": np.zeros(n), "r": np.full(n, R)}


def _tree(heights, slope=0.3, seed=0, per_branch=4, distal=()):
    """A stem of radius R and, at each height, per_branch branches leaving the surface upward
    with the given slope (dz/ds). distal: heights of branches seen only from 0.10 m outward."""
    rng = np.random.default_rng(seed)
    pts = []
    zs = rng.uniform(0, 6.0, 40000)
    a = rng.uniform(-np.pi, np.pi, len(zs))
    pts.append(np.c_[R * np.cos(a), R * np.sin(a), zs])
    for hz, s0 in [(h, 0.0) for h in heights] + [(h, 0.10) for h in distal]:
        for b in range(per_branch):
            az = rng.uniform(-np.pi, np.pi) if s0 else 2 * np.pi * b / per_branch
            s = np.arange(s0, 0.4, 0.004) + 0.001
            rr = R + s
            pts.append(np.c_[rr * np.cos(az), rr * np.sin(az), hz + slope * s])
    p = np.vstack(pts)
    return p[:, 0], p[:, 1], p[:, 2]


def test_insertions_of_touching_branches_sit_at_their_heights():
    x, y, z = _tree([2.0, 2.5, 3.1])
    tab = insertion.branch_insertions(x, y, z, _geo())
    t = tab["z"][tab["touch"] > 0]
    for h in (2.0, 2.5, 3.1):
        near = t[np.abs(t - h) < 0.05]
        assert len(near) >= 3
        assert np.median(near) == pytest.approx(h, abs=0.015)


def test_distal_pieces_are_traced_back_to_the_surface():
    x, y, z = _tree([], distal=[2.0], slope=0.5)
    tab = insertion.branch_insertions(x, y, z, _geo())
    d = tab["z"][tab["touch"] == 0]
    assert len(d) >= 1 and np.median(d) == pytest.approx(2.0, abs=0.02)


def test_estimate_moves_a_peak_to_the_insertions_and_falls_back_without_them():
    x, y, z = _tree([2.0, 2.5])
    tab = insertion.branch_insertions(x, y, z, _geo())
    est, moved = insertion.estimate(tab, [2.03, 2.47, 4.0])
    assert moved.tolist() == [True, True, False]
    assert est[0] == pytest.approx(2.0, abs=0.015) and est[1] == pytest.approx(2.5, abs=0.015)
    assert est[2] == 4.0


def test_features_have_a_fixed_width_and_see_the_offset():
    x, y, z = _tree([2.0])
    tab = insertion.branch_insertions(x, y, z, _geo())
    f = insertion.features(tab, [1.97, 4.0])
    n = 2 * insertion.FEAT_HALF + 1
    assert f.shape == (2, 2 * n + 6)
    assert np.argmax(f[0, :n]) == insertion.FEAT_HALF + 3  # density peak 3 cm above the peak
    assert f[0, 2 * n + 2] == pytest.approx(0.03, abs=0.015) and f[1, 2 * n + 3] == 0


def test_an_empty_cloud_gives_an_empty_table():
    tab = insertion.branch_insertions(np.empty(0), np.empty(0), np.empty(0), _geo())
    assert all(len(v) == 0 for v in tab.values())
    assert insertion.features(tab, [1.0]).shape[0] == 1


def test_tree_offset_is_the_median_move_of_the_peaks():
    x, y, z = _tree([2.0, 2.5, 3.0])
    tab = insertion.branch_insertions(x, y, z, _geo())
    assert insertion.tree_offset(tab, [1.98, 2.48, 2.98, 5.0]) == pytest.approx(0.02, abs=0.01)
    assert insertion.tree_offset(tab, [5.0]) == 0.0
