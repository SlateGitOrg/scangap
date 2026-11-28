"""Cluster bootstrap comparison of each group's restricted mean time to remediate with the rest."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .turnbull import fit_unique

# The bootstrap refits thousands of models, so it stops EM earlier than the headline fit.
BOOT_TOL = 1e-7
BOOT_MAX_ITER = 5_000


class _Pool:
    """Resampled pair weights per group, one block per replicate (block 0 is the observed data)."""

    def __init__(self, left, right, weights: np.ndarray, tau: float) -> None:
        self.left, self.right, self.weights, self.tau = left, right, weights, tau
        self._own: dict[tuple[int, int], float] = {}
        self.not_converged = 0  # fits that stopped at the iteration cap

    def rmst(self, w: np.ndarray) -> float:
        keep = w > 0
        if not keep.any():
            return float("nan")
        fit = fit_unique(
            self.left[keep], self.right[keep], w[keep], tol=BOOT_TOL, max_iter=BOOT_MAX_ITER
        )
        if not fit.converged:
            self.not_converged += 1
        opt, cons = fit.rmst_bounds(self.tau)
        return (opt + cons) / 2.0  # midpoint of the RMST bounds; `sla` reports both bounds

    def own(self, rep: int, g: int) -> float:
        if (rep, g) not in self._own:
            self._own[(rep, g)] = self.rmst(self.weights[rep, g])
        return self._own[(rep, g)]

    def difference(self, rep: int, g: int, excluded: list[int]) -> float:
        total = self.weights[rep].sum(axis=0) - self.weights[rep, g]
        for e in excluded:
            total = total - self.weights[rep, e]
        return self.own(rep, g) - self.rmst(total)

    def rest(self, rep: int, g: int, excluded: list[int]) -> float:
        total = self.weights[rep].sum(axis=0) - self.weights[rep, g]
        for e in excluded:
            total = total - self.weights[rep, e]
        return self.rmst(total)


def compare_groups(
    episodes: pd.DataFrame,
    assets: pd.DataFrame,
    *,
    by: str,
    severity: str,
    tau: int = 90,
    boot: int = 200,
    seed: int = 5,
    alpha: float = 0.05,
    min_episodes: int = 5,
    stepdown: bool = True,
) -> dict:
    """RMST_tau difference of each group from the rest of the fleet, with a cluster bootstrap.

    Assets are the resampling unit (fixes on one host are correlated) and are resampled within
    their group. The percentile interval has level 1 - alpha / k for the k groups tested.

    A group that is much slower drags the fleet average up and makes every other group look fast.
    With `stepdown` the group with the largest flagged difference is therefore removed from the
    reference once flagged, and the others are tested again against what is left. The second and
    later rounds reuse the per-test level 1 - alpha / k with no sequential correction, so the
    Bonferroni family-wise guarantee holds only for the first round (and for `stepdown=False`).

    Each unit's RMST (`estimate`, `rest`, `difference` and every bootstrap replicate) is the
    midpoint of the Turnbull RMST bounds, one number per fit; `sla` reports the bounds themselves.
    `non_converged_fits` counts the EM fits (observed and bootstrap, tolerance 1e-7, at most 5000
    iterations) that hit the iteration cap instead of converging.
    """
    if by not in assets.columns:
        raise ValueError(f"cannot compare by {by!r}")
    est = episodes[(episodes["severity"] == severity) & (~episodes["prevalent"])]
    est = est.merge(assets[["asset_id", by]], on="asset_id", how="left")
    if est[by].isna().any():
        raise ValueError("episodes on assets missing from assets.csv")

    asset_ids = assets["asset_id"].tolist()
    asset_pos = {a: i for i, a in enumerate(asset_ids)}
    labels = sorted(assets[by].unique())
    code = {u: i for i, u in enumerate(labels)}
    asset_group = np.array([code[u] for u in assets[by]])
    ep_asset = np.array([asset_pos[a] for a in est["asset_id"]])
    ep_group = np.array([code[u] for u in est[by]])
    n_groups = len(labels)

    sizes = np.bincount(ep_group, minlength=n_groups)
    tested = [g for g in range(n_groups) if sizes[g] >= min_episodes]
    if len(tested) < 2 or sizes.sum() - sizes[tested].max() < min_episodes:
        raise ValueError("not enough episodes to compare")
    k = len(tested)
    per_test = alpha / k

    pairs, pair_id = np.unique(est[["L", "R"]].to_numpy(float), axis=0, return_inverse=True)
    pair_id = pair_id.ravel()
    n_pairs = len(pairs)

    def pair_weights(case_weight: np.ndarray) -> np.ndarray:
        flat = np.bincount(
            ep_group * n_pairs + pair_id, weights=case_weight, minlength=n_groups * n_pairs
        )
        return flat.reshape(n_groups, n_pairs)

    blocks = np.empty((boot + 1, n_groups, n_pairs))
    blocks[0] = pair_weights(np.ones(len(est)))
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(asset_group == g) for g in range(n_groups)]
    for r in range(1, boot + 1):
        counts = np.zeros(len(asset_ids))
        for idx in members:
            counts[idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
        blocks[r] = pair_weights(counts[ep_asset])
    pool = _Pool(pairs[:, 0], pairs[:, 1], blocks, float(tau))

    def evaluate(g: int, excluded: list[int]) -> dict:
        diffs = np.array([pool.difference(r, g, excluded) for r in range(boot + 1)])
        boots = diffs[1:][np.isfinite(diffs[1:])]
        if boots.size:
            lo = float(np.quantile(boots, per_test / 2))
            hi = float(np.quantile(boots, 1 - per_test / 2))
        else:
            lo = hi = float("nan")
        return {
            "group": labels[g],
            "assets": int(np.sum(asset_group == g)),
            "episodes": int(sizes[g]),
            "estimate": float(pool.own(0, g)),
            "rest": float(pool.rest(0, g, excluded)),
            "difference": float(diffs[0]),
            "ci_low": lo,
            "ci_high": hi,
            "flagged": bool(boots.size and (lo > 0 or hi < 0)),
            "reference_excludes": [labels[e] for e in excluded],
        }

    excluded: list[int] = []
    final: dict[int, dict] = {}
    while True:
        remaining = [g for g in tested if g not in excluded]
        rows = {g: evaluate(g, excluded) for g in remaining}
        final.update(rows)
        flagged = [g for g in remaining if rows[g]["flagged"]]
        if not stepdown or not flagged or len(remaining) < 3:
            break
        worst = max(flagged, key=lambda g: (abs(rows[g]["difference"]), -g))
        excluded.append(worst)

    return {
        "by": by,
        "severity": severity,
        "metric": f"rmst{tau}",
        "tau": tau,
        "boot": boot,
        "seed": seed,
        "alpha": alpha,
        "k": k,
        "level": 1.0 - per_test,
        "stepdown": stepdown,
        "non_converged_fits": pool.not_converged,
        "skipped": [labels[g] for g in range(n_groups) if g not in tested],
        "groups": [final[g] for g in tested],
    }
