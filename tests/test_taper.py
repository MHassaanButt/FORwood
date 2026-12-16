import numpy as np
import pytest

from pcw import taper


def test_taper_nor_by_hand_and_shape():
    # the R code at h = 1.3, dbh = 25 cm, h_top = 20 m, written out
    b1, b2, b3, b4, b5, b6, b7, b8 = taper.SPRUCE
    x = 1.3 / 20
    e = b4 * x**2 + b5 * np.log(x + 0.001) + b6 * np.sqrt(x) + b7 * np.exp(x) + b8 * 25 / 20
    ref = b1 * 25**b2 * b3**25 * ((1 - np.sqrt(x)) / (1 - np.sqrt(0.2))) ** e
    assert taper.taper_nor([1.3], 0.25, 20.0)[0] == pytest.approx(ref / 100)
    assert abs(taper.taper_nor([1.3], 0.25, 20.0)[0] - 0.25) < 0.02  # near dbh at breast height
    d = taper.taper_nor(np.linspace(0.5, 20, 40), 0.25, 20.0)
    assert np.all(np.diff(d) <= 1e-12) and d[-1] == pytest.approx(0.0, abs=1e-9)


def test_under_bark_is_thinner_and_anchor_hits_d13():
    z = np.array([1.3, 5.0, 10.0])
    ob, ub = taper.taper_nor(z, 0.3, 25.0), taper.taper_nor(z, 0.3, 25.0, with_bark=False)
    assert np.all(ub < ob) and np.all(ob - ub < 0.03)
    assert taper.nor_profile([1.3], 25.0, 0.3, anchor=True)[0] == pytest.approx(0.3)
