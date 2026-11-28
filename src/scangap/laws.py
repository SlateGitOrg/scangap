"""True time-to-fix distributions used by the generator and by the truth file."""

from __future__ import annotations

import math

import numpy as np

from .constants import LAWS, SLOW_FACTOR, SLOW_SEVERITY, SLOW_UNIT

_LN2 = math.log(2.0)


def time_factor(severity: str, business_unit: str) -> float:
    """Scale applied to the fix-time law of one severity in one business unit."""
    if severity == SLOW_SEVERITY and business_unit == SLOW_UNIT:
        return SLOW_FACTOR
    return 1.0


def _weibull_scale(law: dict[str, float | str], factor: float) -> float:
    return float(law["median"]) / _LN2 ** (1.0 / float(law["shape"])) * factor


def sample(severity: str, factor: float, rng: np.random.Generator) -> float:
    """Draw one true fix time (days since first detection)."""
    law = LAWS[severity]
    if law["family"] == "weibull":
        return float(rng.weibull(float(law["shape"])) * _weibull_scale(law, factor))
    mu = math.log(float(law["median"]) * factor)
    return float(rng.lognormal(mu, float(law["sigma"])))


def cdf(severity: str, factor: float, t: np.ndarray) -> np.ndarray:
    """True CDF of the fix time on a grid of days."""
    t = np.asarray(t, dtype=float)
    law = LAWS[severity]
    if law["family"] == "weibull":
        scale = _weibull_scale(law, factor)
        return 1.0 - np.exp(-((np.maximum(t, 0.0) / scale) ** float(law["shape"])))
    mu = math.log(float(law["median"]) * factor)
    sigma = float(law["sigma"])
    out = np.zeros_like(t)
    pos = t > 0
    z = (np.log(t[pos]) - mu) / (sigma * math.sqrt(2.0))
    out[pos] = 0.5 * (1.0 + np.array([math.erf(v) for v in z]))
    return out


def rmst(cdf_values: np.ndarray, grid: np.ndarray) -> float:
    """Restricted mean of the fix time: the integral of the survival function over the grid."""
    surv = 1.0 - np.asarray(cdf_values, dtype=float)
    return float(np.sum((surv[1:] + surv[:-1]) * np.diff(grid)) / 2.0)
