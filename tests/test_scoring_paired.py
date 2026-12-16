import numpy as np
import pandas as pd
import pytest

from pcw import scoring


def _trees(diffs: dict, base=0.4, weight=None):
    rows = []
    for group, ds in diffs.items():
        for i, d in enumerate(ds):
            rows.append({"TreeID": f"{group}_{i}", "group": group, "base": base, "cand": base + d})
    out = pd.DataFrame(rows)
    return out if weight is None else out.assign(weight=out.TreeID.map(weight))


def test_paired_test_passes_a_broad_gain_and_fails_a_gain_from_one_group():
    broad = _trees({p: [0.01, 0.012] for p in range(10)})
    r = scoring.paired_group_test(broad, 0.005, n_boot=500)
    assert r["pass"] and r["gain"] == pytest.approx(0.011) and r["share"] == 1.0
    one = _trees({**{p: [0.0, 0.0] for p in range(9)}, 9: [0.2, 0.2]})
    r = scoring.paired_group_test(one, 0.005, n_boot=500)
    assert r["gain"] == pytest.approx(0.02) and r["drop_group"] == 9
    assert r["drop_gain"] == pytest.approx(0.0) and not r["pass_drop"] and not r["pass"]


def test_paired_test_share_falls_with_mixed_signs_and_a_loss_fails():
    mixed = _trees({p: [0.02 if p % 2 else -0.015] for p in range(10)})
    r = scoring.paired_group_test(mixed, 0.005, n_boot=2000)
    assert 0.5 < r["share"] < 0.95
    loss = _trees({p: [-0.01] for p in range(6)})
    r = scoring.paired_group_test(loss, 0.005, n_boot=200)
    assert not r["pass"] and r["share"] == 0.0


def test_weights_move_the_gain_and_strata_keep_every_group():
    d = _trees({"a": [0.03, 0.03], "b": [-0.01, -0.01]})
    assert scoring.paired_group_test(d, 0.0, n_boot=10)["gain"] == pytest.approx(0.01)
    w = {"a_0": 1.0, "a_1": 1.0, "b_0": 3.0, "b_1": 3.0}
    r = scoring.paired_group_test(_trees({"a": [0.03, 0.03], "b": [-0.01, -0.01]}, weight=w),
                                  0.0, n_boot=200, strata=True)
    assert r["gain"] == pytest.approx((2 * 0.03 - 6 * 0.01) / 8)
    # trees resampled inside groups: no tree spread, so every resample gives the gain
    assert r["boot_sd"] == pytest.approx(0.0, abs=1e-12)
    assert r["drop_group"] == "a" and r["drop_gain"] == pytest.approx(-0.01)


def test_mix_weights_follow_the_site_counts_and_drop_unlisted_sites():
    ids = ["edge_001", "edge_002", "west_001", "north_001", "road_001"]
    w = scoring.mix_weights(ids)
    assert w["edge_001"] == pytest.approx(2.0) and w["west_001"] == pytest.approx(4.0)
    assert w["north_001"] == pytest.approx(2.0) and w["road_001"] == 0.0
    assert w.sum() == pytest.approx(10.0)
    assert np.isclose(w.loc[["edge_001", "edge_002"]].sum(), scoring.SITE_MIX["edge"])
