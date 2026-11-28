import math

import numpy as np
import pytest

from scangap import laws


def test_medians_match_the_specified_laws():
    for sev, median in (("critical", 12.0), ("high", 28.0), ("medium", 60.0)):
        assert laws.cdf(sev, 1.0, np.array([median]))[0] == pytest.approx(0.5, abs=1e-6)


def test_slow_unit_scales_the_high_law_only():
    assert laws.time_factor("high", "payments-core") == 2.0
    assert laws.time_factor("critical", "payments-core") == 1.0
    assert laws.time_factor("high", "treasury") == 1.0
    assert laws.cdf("high", 2.0, np.array([56.0]))[0] == pytest.approx(0.5, abs=1e-6)


def test_samples_follow_the_cdf():
    rng = np.random.default_rng(1)
    draws = np.array([laws.sample("medium", 1.0, rng) for _ in range(4000)])
    assert np.mean(draws <= 90) == pytest.approx(
        laws.cdf("medium", 1.0, np.array([90.0]))[0], abs=0.03
    )
    draws = np.array([laws.sample("critical", 1.0, rng) for _ in range(4000)])
    assert np.median(draws) == pytest.approx(12.0, rel=0.06)


def test_rmst_of_exponential_like_cdf():
    grid = np.linspace(0, 50, 5001)
    cdf = 1 - np.exp(-grid / 10)
    assert laws.rmst(cdf, grid) == pytest.approx(10 * (1 - math.exp(-5)), abs=1e-3)
