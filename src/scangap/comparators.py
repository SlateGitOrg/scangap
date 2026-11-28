"""The two conventional figures computed from the same episodes: naive and midpoint."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _closed(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["closed"]]


def naive_times(df: pd.DataFrame) -> np.ndarray:
    """Closed episodes only, fix time taken as the first scan without the finding (R)."""
    return _closed(df)["R"].to_numpy(dtype=float)


def midpoint_times(df: pd.DataFrame) -> np.ndarray:
    """Closed episodes only, fix time taken as the middle of (L, R]."""
    c = _closed(df)
    return ((c["L"] + c["R"]) / 2.0).to_numpy(dtype=float)


def compliance(times: np.ndarray, sla_days: float) -> float:
    """Share of closed findings fixed within the SLA; nan when nothing is closed."""
    if times.size == 0:
        return float("nan")
    return float(np.mean(times <= sla_days))


def mean_time(times: np.ndarray) -> float:
    return float(np.mean(times)) if times.size else float("nan")
