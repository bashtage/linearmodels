"""tF critical values of Lee, McCrary, Moreira and Porter (2022)."""

from functools import lru_cache
from math import isfinite, sqrt

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr, ndtri

# Confidence level -> (significance level, F at which the critical value stops
# falling and stays constant). The curve below is computed from Appendix B.3 of
# the paper; only these plateau points come from an offline numerical size
# search (tf-inference 0.1.0, ``calibrate``), which needs too much quadrature
# to run here. At every level except 0.96 the search kept the plateau that
# Property (C) of the paper gives; at 0.96 it moved it earlier, from 140.75.
_LEVELS: dict[float, tuple[float, float]] = {
    0.75: (0.25, 3.265871233471566),
    0.8: (0.2, 6.154597216985797),
    0.85: (0.15, 13.701434186863356),
    0.875: (0.125, 21.146296690664602),
    0.9: (0.1, 33.665956431489995),
    0.925: (0.075, 56.51596441692038),
    0.94: (0.06, 80.45037359373394),
    0.95: (0.05, 104.67075038975145),
    0.96: (0.04, 134.28386729582988),
    0.97: (0.03, 164.93910675626424),
    0.975: (0.025, 179.11730244636962),
    0.98: (0.02, 196.66906382025346),
    0.99: (0.01, 252.3426585519165),
    0.995: (0.005, 309.36809070892633),
    0.998: (0.002, 386.2528966656767),
    0.999: (0.001, 445.2701837491997),
    0.9995: (0.0005, 504.86144285989695),
    0.9999: (0.0001, 644.9077041789053),
}


@lru_cache(maxsize=len(_LEVELS))
def _tf_curve(level: float) -> tuple[float, float, PchipInterpolator]:
    """
    Construct the decreasing branch of the tF critical-value curve.

    Implements Appendix B.3: start just above the chi-square boundary q from
    the closed-form approximation, then extend with the inverse map until the
    plateau is passed. The interpolated quantity is (F - q) * c(F)**2, which
    stays finite as c(F) diverges at q.
    """
    alpha, plateau = _LEVELS[level]
    q = float(ndtri(alpha / 2) ** 2)

    def inverse_map(f: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        strength = f / (c - np.sqrt(f))
        quantile = -ndtri(alpha - ndtr(-np.sqrt(f) - strength))
        root_f = strength + quantile
        return root_f**2, root_f * quantile / strength

    b = 3 * q - q**2 / 2 + q**3 / 6
    start = q + 1e-4
    first = np.array([start])
    end = float(inverse_map(first, np.sqrt(q**3 / (first - q) - b))[0][0])
    f = np.linspace(start, end, 256, endpoint=False)
    c = np.sqrt(q**3 / (f - q) - b)
    f_parts, c_parts = [f], [c]
    while True:
        extend = (c > np.sqrt(f)) & (f < plateau)
        if not extend.any():
            break
        next_f, next_c = inverse_map(f[extend], c[extend])
        if not np.all(np.isfinite(next_f) & (next_f > f[extend])):
            raise RuntimeError("The tF inverse map failed to extend its domain.")
        f, c = next_f, next_c
        f_parts.append(f)
        c_parts.append(c)
    f, c = np.concatenate(f_parts), np.concatenate(c_parts)
    order = np.argsort(f)
    f, c = f[order], c[order]
    keep = np.r_[True, np.diff(f) > 0]
    f, c = f[keep], c[keep]
    if np.any(np.diff(c) > 1e-8 * c[:-1]):
        raise RuntimeError("The tF critical-value curve is not decreasing.")
    spline = PchipInterpolator(np.r_[q, f], np.r_[q**3, (f - q) * c**2])
    return q, plateau, spline


def _tf_critical_value(f_stat: float, level: float = 0.95) -> float:
    """Critical value for the absolute t statistic given the first-stage F."""
    if not isfinite(f_stat) or f_stat < 0:
        raise ValueError("The first-stage F statistic must be finite and nonnegative.")
    if level not in _LEVELS:
        supported = ", ".join(str(key) for key in _LEVELS)
        raise ValueError(f"level must be one of {supported}.")
    q, plateau, spline = _tf_curve(level)
    if f_stat <= q:
        return float("inf")
    f_stat = min(f_stat, plateau)
    return sqrt(float(spline(f_stat)) / (f_stat - q))
