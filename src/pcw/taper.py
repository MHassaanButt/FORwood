"""External taper: the Norway spruce taper model of taperNOR.

Hansen, Rahlf, Astrup and Gobakken (2023), Scandinavian Journal of Forest Research,
doi 10.1080/02827581.2023.2243821 (correction doi 10.1080/02827581.2024.2358467), as implemented in the
R package taperNOR (SmartForest-no/taperNOR, MIT licence): a Kozak (1988) type variable exponent taper
equation with the spruce coefficients of taperNOR(), over bark, and the spruce bark thickness model of
barkNOR(). Diameters in metres here (the package works in centimetres, bark in millimetres).
"""
from __future__ import annotations

import numpy as np

SPRUCE = (1.0625010, 0.9590684, 0.9982461, 2.2909135, -0.5201230, 3.8808849, -2.1078922, 0.1695809)
SPRUCE_BARK = (2.32391608, 0.06830421, 0.39936183)  # bark (mm) = b0 + b1 dbh (cm) + b2 d (cm)


def taper_nor(h, dbh: float, h_top: float, with_bark: bool = True) -> np.ndarray:
    """Diameter (m) at heights h (m) of a spruce with diameter dbh (m, over bark at 1.3 m) and height
    h_top (m). Over bark, or under bark with with_bark False."""
    b1, b2, b3, b4, b5, b6, b7, b8 = SPRUCE
    h = np.asarray(h, float)
    x = np.clip(h / h_top, 0.0, 1.0)
    dcm = dbh * 100.0
    expo = b4 * x**2 + b5 * np.log(x + 0.001) + b6 * np.sqrt(x) + b7 * np.exp(x) + b8 * (dcm / h_top)
    d = b1 * dcm**b2 * b3**dcm * ((1 - np.sqrt(x)) / (1 - np.sqrt(0.2))) ** expo
    if not with_bark:
        c0, c1, c2 = SPRUCE_BARK
        d = np.maximum(d - (c0 + c1 * dcm + c2 * d) / 10.0, 0.0)
    return d / 100.0


def nor_profile(grid, height: float, d13: float, with_bark: bool = True,
                anchor: bool = False) -> np.ndarray:
    """taperNOR profile for a tree whose diameter at 1.3 m is d13. anchor: rescale so the profile
    passes exactly through d13 at 1.3 m (the model's own value there differs slightly)."""
    d = taper_nor(grid, d13, height, with_bark)
    if anchor:
        d = d * d13 / max(float(taper_nor([1.3], d13, height, with_bark)[0]), 1e-6)
    return d
