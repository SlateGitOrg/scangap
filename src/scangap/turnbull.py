"""Turnbull NPMLE for interval-censored data.

Each observation is an interval (L, R] that contains the unknown event time; R = inf marks a
right-censored observation. The NPMLE puts its mass on the *innermost intervals* of the data and is
not unique inside them, so the distribution function is reported as bounds rather than a curve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_TOL = 1e-10
DEFAULT_MAX_ITER = 20_000
_TINY = 1e-300


@dataclass(frozen=True)
class TurnbullFit:
    """Masses on the innermost intervals (left, right], in increasing order."""

    left: np.ndarray
    right: np.ndarray
    mass: np.ndarray
    total_weight: float
    iterations: int
    converged: bool

    def f_low(self, t: float | np.ndarray) -> float | np.ndarray:
        """Mass of intervals lying wholly at or below t: the smallest F(t) the data allow."""
        cum = np.concatenate(([0.0], np.cumsum(self.mass)))
        return cum[np.searchsorted(self.right, np.asarray(t, dtype=float), side="right")]

    def f_high(self, t: float | np.ndarray) -> float | np.ndarray:
        """Mass of intervals starting below t: the largest F(t) the data allow."""
        cum = np.concatenate(([0.0], np.cumsum(self.mass)))
        return cum[np.searchsorted(self.left, np.asarray(t, dtype=float), side="left")]

    def rmst_bounds(self, tau: float) -> tuple[float, float]:
        """Restricted mean of min(T, tau) as (optimistic, conservative).

        The optimistic bound puts every interval's mass at its left end, the conservative bound at
        its right end.
        """
        optimistic = float(np.sum(self.mass * np.minimum(self.left, tau)))
        conservative = float(np.sum(self.mass * np.minimum(self.right, tau)))
        return optimistic, conservative

    def quantile_bounds(self, q: float) -> tuple[float, float]:
        """Interval (low, high) holding the q-quantile; high is inf when the tail holds it."""
        cum = np.cumsum(self.mass)
        j = int(np.searchsorted(cum, q - 1e-9, side="left"))
        j = min(j, len(cum) - 1)
        return float(self.left[j]), float(self.right[j])

    def median_bounds(self) -> tuple[float, float]:
        return self.quantile_bounds(0.5)


def innermost_intervals(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Innermost intervals (l, r]: a left endpoint immediately followed by a right endpoint.

    Endpoints are sorted with right endpoints before left endpoints at equal values, because the
    intervals are open on the left and closed on the right.
    """
    rights = np.unique(right)
    lefts = np.unique(left)
    values = np.concatenate([rights, lefts])
    kinds = np.concatenate(
        [np.zeros(len(rights), dtype=np.int8), np.ones(len(lefts), dtype=np.int8)]
    )
    order = np.lexsort((kinds, values))
    values, kinds = values[order], kinds[order]
    idx = np.flatnonzero((kinds[:-1] == 1) & (kinds[1:] == 0))
    return values[idx], values[idx + 1]


def fit_unique(
    left: np.ndarray,
    right: np.ndarray,
    weights: np.ndarray,
    *,
    tol: float = DEFAULT_TOL,
    max_iter: int = DEFAULT_MAX_ITER,
) -> TurnbullFit:
    """Self-consistency EM on distinct (L, R) pairs with positive weights."""
    in_left, in_right = innermost_intervals(left, right)
    m = len(in_left)
    # An observation (L, R] contains the contiguous run of innermost intervals lo..hi-1.
    lo = np.searchsorted(in_left, left, side="left")
    hi = np.searchsorted(in_right, right, side="right")
    total = float(weights.sum())
    p = np.full(m, 1.0 / m)
    converged = False
    iterations = 0
    while iterations < max_iter:
        iterations += 1
        cum = np.concatenate(([0.0], np.cumsum(p)))
        lik = np.maximum(cum[hi] - cum[lo], _TINY)
        q = weights / lik
        diff = np.bincount(lo, weights=q, minlength=m + 1) - np.bincount(
            hi, weights=q, minlength=m + 1
        )
        new = p * np.cumsum(diff[:m]) / total
        delta = float(np.max(np.abs(new - p)))
        p = new
        if delta < tol:
            converged = True
            break
    p = p / p.sum()
    return TurnbullFit(in_left, in_right, p, total, iterations, converged)


def turnbull(
    left: np.ndarray | list[float],
    right: np.ndarray | list[float],
    weights: np.ndarray | list[float] | None = None,
    *,
    tol: float = DEFAULT_TOL,
    max_iter: int = DEFAULT_MAX_ITER,
) -> TurnbullFit:
    """Fit the Turnbull NPMLE to intervals (left, right] with optional case weights."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.ndim != 1 or left.shape != right.shape:
        raise ValueError("left and right must be one-dimensional arrays of equal length")
    if left.size == 0:
        raise ValueError("no observations")
    if not np.all(np.isfinite(left)):
        raise ValueError("left endpoints must be finite")
    if not np.all(right > left):
        raise ValueError("every interval needs right > left")
    w = np.ones(left.size) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != left.shape or np.any(w <= 0):
        raise ValueError("weights must be positive and match the observations")
    pairs, inverse = np.unique(np.column_stack([left, right]), axis=0, return_inverse=True)
    agg = np.bincount(inverse.ravel(), weights=w, minlength=len(pairs))
    return fit_unique(pairs[:, 0], pairs[:, 1], agg, tol=tol, max_iter=max_iter)
