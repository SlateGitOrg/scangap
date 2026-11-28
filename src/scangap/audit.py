"""Audit of the data behind the figures: regressions, deferred closures and coverage gaps."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import DEFAULT_GAP_DAYS
from .dataio import Dataset, iso_date
from .episodes import EpisodeSet


def coverage_gaps(data: Dataset, gap_days: int = DEFAULT_GAP_DAYS) -> pd.DataFrame:
    """Assets whose consecutive authenticated scans are more than `gap_days` apart."""
    scans = data.scans[data.scans["auth_ok"]].sort_values(["asset_id", "day", "scan_id"])
    rows = []
    for asset_id, grp in scans.groupby("asset_id", sort=True):
        days = grp["day"].to_numpy()
        for i in np.flatnonzero(np.diff(days) > gap_days):
            rows.append(
                {
                    "asset_id": asset_id,
                    "from_date": iso_date(days[i]),
                    "to_date": iso_date(days[i + 1]),
                    "days": int(days[i + 1] - days[i]),
                }
            )
    cols = ["asset_id", "from_date", "to_date", "days"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["from_date", "asset_id"], kind="stable").reset_index(drop=True)


def audit(data: Dataset, episodes: EpisodeSet, gap_days: int = DEFAULT_GAP_DAYS) -> dict:
    gaps = coverage_gaps(data, gap_days)
    return {
        "reopen_days": episodes.reopen_days,
        "gap_days": gap_days,
        "counts": {
            "voided_closures": int(len(episodes.voided)),
            "deferred_closures": int(len(episodes.deferred)),
            "coverage_gaps": int(len(gaps)),
            "assets_with_gaps": int(gaps["asset_id"].nunique()),
        },
        "voided_closures": episodes.voided.to_dict("records"),
        "deferred_closures": episodes.deferred.to_dict("records"),
        "coverage_gaps": gaps.to_dict("records"),
    }
