import numpy as np
import pytest

from scangap.turnbull import innermost_intervals, turnbull

INF = np.inf


def test_hand_fixture_two_thirds_one_third():
    fit = turnbull([0, 0, 1, 0], [1, 1, 2, 2])
    assert fit.left.tolist() == [0.0, 1.0]
    assert fit.right.tolist() == [1.0, 2.0]
    assert fit.mass == pytest.approx([2 / 3, 1 / 3], abs=1e-8)
    assert fit.converged


def test_hand_fixture_half_half():
    fit = turnbull([0, 1, 0], [1, 2, 2])
    assert fit.mass == pytest.approx([0.5, 0.5], abs=1e-8)


def test_exact_and_right_censored_match_kaplan_meier():
    events = [2, 3, 3, 5, 7, 7, 10, 12]
    censored = [4, 8, 11]
    left = [e - 1 for e in events] + censored
    right = [*events, INF, INF, INF]
    fit = turnbull(left, right)
    # Hand-computed Kaplan-Meier survival at the event days 2, 3, 5, 7, 10, 12.
    survival = [10 / 11, 8 / 11, 48 / 77, 32 / 77, 64 / 231, 0.0]
    days = np.array([2, 3, 5, 7, 10, 12])
    assert fit.f_low(days) == pytest.approx(1 - np.array(survival), abs=1e-8)
    assert fit.f_high(days) == pytest.approx(1 - np.array(survival), abs=1e-8)


def test_masses_sum_to_one_and_bounds_are_ordered_and_monotone():
    rng = np.random.default_rng(3)
    start = rng.integers(0, 40, 300).astype(float)
    width = rng.choice([1.0, 7.0, 14.0], 300)
    right = start + width
    right[rng.random(300) < 0.2] = INF
    fit = turnbull(start, right)
    assert fit.mass.sum() == pytest.approx(1.0, abs=1e-9)
    t = np.linspace(-1, 70, 400)
    low, high = fit.f_low(t), fit.f_high(t)
    assert np.all(low <= high + 1e-12)
    assert np.all(np.diff(low) >= -1e-12)
    assert np.all(np.diff(high) >= -1e-12)
    assert low[0] == 0.0


def test_weights_equal_repeated_rows():
    left, right = [0, 1, 0, 2], [3, 3, 2, 5]
    repeated = turnbull(left + [0, 0, 1], right + [3, 3, 3])
    weighted = turnbull(left, right, weights=[3, 2, 1, 1])
    assert weighted.mass == pytest.approx(repeated.mass, abs=1e-8)
    assert weighted.total_weight == 7


def test_innermost_intervals_break_ties_with_right_endpoints_first():
    left, right = innermost_intervals(np.array([0.0, 1.0]), np.array([1.0, 2.0]))
    assert left.tolist() == [0.0, 1.0]
    assert right.tolist() == [1.0, 2.0]


def test_mass_stays_inside_innermost_intervals_and_f_bounds_straddle():
    # Both observations are the same wide interval: the data cannot say where inside it.
    fit = turnbull([0, 0], [10, 10])
    assert fit.left.tolist() == [0.0] and fit.right.tolist() == [10.0]
    assert fit.f_low(5.0) == 0.0
    assert fit.f_high(5.0) == pytest.approx(1.0)
    assert fit.f_low(10.0) == pytest.approx(1.0)


def test_all_right_censored_gives_vacuous_bounds():
    fit = turnbull([5, 9], [INF, INF])
    assert fit.f_low(1000.0) == 0.0
    assert fit.median_bounds()[1] == INF


def test_rmst_bounds_hand_fixture():
    fit = turnbull([0, 0, 1, 0], [1, 1, 2, 2])
    optimistic, conservative = fit.rmst_bounds(2.0)
    assert optimistic == pytest.approx(2 / 3 * 0 + 1 / 3 * 1, abs=1e-8)
    assert conservative == pytest.approx(2 / 3 * 1 + 1 / 3 * 2, abs=1e-8)
    # Truncation at tau = 1 caps both bounds.
    assert fit.rmst_bounds(1.0)[1] == pytest.approx(1.0, abs=1e-8)


def test_median_bounds_name_the_interval_where_mass_crosses_half():
    fit = turnbull([0, 1, 2, 3], [1, 2, 3, 4])
    assert fit.median_bounds() == (1.0, 2.0)
    assert fit.quantile_bounds(0.9) == (3.0, 4.0)


def test_input_validation():
    with pytest.raises(ValueError):
        turnbull([], [])
    with pytest.raises(ValueError):
        turnbull([1.0], [1.0])
    with pytest.raises(ValueError):
        turnbull([0.0], [1.0], weights=[0.0])
    with pytest.raises(ValueError):
        turnbull([0.0, 1.0], [1.0])


def test_iteration_cap_is_reported():
    fit = turnbull([0, 0, 1, 0], [1, 1, 2, 2], max_iter=2)
    assert fit.iterations == 2
    assert not fit.converged
