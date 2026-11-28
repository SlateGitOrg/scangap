"""SLA compliance and time-to-remediate summaries per group."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .comparators import compliance, mean_time, midpoint_times, naive_times
from .constants import RMST_TAU, SEVERITIES, SLA_DAYS
from .turnbull import TurnbullFit, turnbull


def _num(x: float) -> float | None:
    """JSON-safe number: inf and nan become None."""
    return float(x) if np.isfinite(x) else None


def fit_episodes(df: pd.DataFrame) -> TurnbullFit:
    return turnbull(df["L"].to_numpy(float), df["R"].to_numpy(float))


def summarize(
    episodes: pd.DataFrame,
    *,
    by: str = "severity",
    severity: str | None = None,
    tau: int = RMST_TAU,
) -> list[dict]:
    """One row per group of non-prevalent episodes, prevalent ones counted separately.

    `episodes` is the full episode table (with a `business_unit` column when grouping by it).
    Grouping by anything other than severity needs `severity` so a single SLA applies.
    """
    if by not in episodes.columns:
        raise ValueError(f"cannot group by {by!r}")
    if by != "severity" and severity not in SLA_DAYS:
        raise ValueError("grouping by anything but severity needs --severity")
    frame = episodes if severity is None else episodes[episodes["severity"] == severity]
    values = sorted(frame[by].unique())
    if by == "severity":
        values = [s for s in SEVERITIES if s in set(values)]
    rows = []
    for value in values:
        grp = frame[frame[by] == value]
        est = grp[~grp["prevalent"]]
        if est.empty:
            continue
        sev = value if by == "severity" else severity
        sla_days = SLA_DAYS[sev]
        fit = fit_episodes(est)
        naive, mid = naive_times(est), midpoint_times(est)
        med_low, med_high = fit.median_bounds()
        opt, cons = fit.rmst_bounds(tau)
        rows.append(
            {
                "group": value,
                "severity": sev,
                "sla_days": sla_days,
                "episodes": int(len(est)),
                "closed": int(est["closed"].sum()),
                "right_censored": int((~est["closed"]).sum()),
                "excluded_prevalent": int(grp["prevalent"].sum()),
                "sla_compliance": {
                    "turnbull_low": float(fit.f_low(sla_days)),
                    "turnbull_high": float(fit.f_high(sla_days)),
                    "naive": _num(compliance(naive, sla_days)),
                    "midpoint": _num(compliance(mid, sla_days)),
                },
                "median_days": {"low": _num(med_low), "high": _num(med_high)},
                "time_to_remediate": {
                    "tau": tau,
                    "rmst_optimistic": opt,
                    "rmst_conservative": cons,
                    "naive_mean": _num(mean_time(naive)),
                    "midpoint_mean": _num(mean_time(mid)),
                },
                "turnbull": {"iterations": fit.iterations, "converged": fit.converged},
            }
        )
    return rows
