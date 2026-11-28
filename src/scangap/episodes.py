"""Episodes of one finding on one asset, built from weekly scan snapshots.

Each scan of an asset is `present`, `absent` (authenticated scan without the finding) or `unknown`
(no scan, or a scan whose authentication failed). An episode closes at the first authenticated
absence, so its fix time is only known to lie in (L, R], where L is the last present scan and R the
first authenticated absence, both in days since first detection.

Findings already present in an asset's first authenticated scan are `prevalent`: their age is
unknown, so they are excluded from estimation. (Only authenticated scans report findings, so when an
asset's first scan or scans failed authentication, the first authenticated one is where its window
starts.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constants import DEFAULT_REOPEN_DAYS
from .dataio import Dataset, iso_date

EPISODE_COLUMNS = [
    "asset_id",
    "vuln_id",
    "package",
    "severity",
    "first_detected",
    "last_present",
    "closure_date",
    "L",
    "R",
    "closed",
    "prevalent",
    "regressions",
]
VOIDED_COLUMNS = [
    "asset_id",
    "vuln_id",
    "package",
    "severity",
    "last_present",
    "closure_date",
    "returned_date",
    "days_to_return",
]
DEFERRED_COLUMNS = [
    "asset_id",
    "vuln_id",
    "package",
    "severity",
    "last_present",
    "closure_date",
    "unauthenticated_scans",
    "unauthenticated_scan_dates",
    "voided",
]


@dataclass
class EpisodeSet:
    episodes: pd.DataFrame
    voided: pd.DataFrame
    deferred: pd.DataFrame
    reopen_days: int

    @property
    def estimation(self) -> pd.DataFrame:
        """Episodes used for estimation: findings already present at the first scan are out."""
        return self.episodes[~self.episodes["prevalent"]]


def _validate(data: Dataset) -> pd.DataFrame:
    scans = data.scans
    if scans["scan_id"].duplicated().any():
        raise ValueError("scans.csv: duplicate scan_id")
    unknown_assets = set(scans["asset_id"]) - set(data.assets["asset_id"])
    if unknown_assets:
        raise ValueError(f"scans.csv: assets not in assets.csv: {sorted(unknown_assets)[:3]}")
    obs = data.observations
    joined = obs.merge(scans[["scan_id", "auth_ok"]], on="scan_id", how="left")
    if joined["auth_ok"].isna().any():
        raise ValueError("observations.csv: scan_id not in scans.csv")
    if not joined["auth_ok"].astype(bool).all():
        raise ValueError("observations.csv: finding reported by an unauthenticated scan")
    if obs.duplicated(["scan_id", "vuln_id", "package"]).any():
        raise ValueError("observations.csv: duplicate finding in one scan")
    return scans.sort_values(["asset_id", "day", "scan_id"], kind="stable").reset_index(drop=True)


def _walk(positions, days, nxt, reopen_days: int):
    """Walk the present scans of one finding on one asset.

    Returns the episodes as (first, last, absent or None, voided closures) and every closure as
    (last present, first authenticated absence, position where the finding came back or None).
    Closures that were not voided carry back = None.
    """
    found: list[tuple] = []
    closures: list[tuple] = []
    first = last = int(positions[0])
    voided = 0
    for p in positions[1:]:
        p = int(p)
        a = int(nxt[last])
        if a < p:  # an authenticated scan without the finding lies between two present scans
            if days[p] - days[a] <= reopen_days:
                closures.append((last, a, p))
                voided += 1
                last = p
                continue
            closures.append((last, a, None))
            found.append((first, last, a, voided))
            first = last = p
            voided = 0
        else:
            last = p
    a = int(nxt[last])
    if a < len(days):
        closures.append((last, a, None))
        found.append((first, last, a, voided))
    else:
        found.append((first, last, None, voided))
    return found, closures


def build_episodes(data: Dataset, reopen_days: int = DEFAULT_REOPEN_DAYS) -> EpisodeSet:
    """Turn scans and observations into interval-censored episodes."""
    if reopen_days < 0:
        raise ValueError("reopen_days must be >= 0")
    scans = _validate(data)
    scans["pos"] = scans.groupby("asset_id", sort=False).cumcount()
    obs = data.observations.merge(
        scans[["scan_id", "asset_id", "pos", "day"]], on="scan_id", how="inner"
    )

    per_asset: dict[str, tuple[np.ndarray, int, np.ndarray]] = {}
    for asset_id, grp in scans.groupby("asset_id", sort=False):
        days = grp["day"].to_numpy()
        auth = grp["auth_ok"].to_numpy(dtype=bool)
        auth_pos = np.flatnonzero(auth)
        # next_auth[i]: first authenticated position after i, or len(days) when there is none.
        nxt = np.append(auth_pos, len(days))[
            np.searchsorted(auth_pos, np.arange(len(days)), "right")
        ]
        # Findings can only be reported by authenticated scans, so the first authenticated scan is
        # where the asset's window really starts: what it already shows is prevalent.
        first_auth = int(auth_pos[0]) if len(auth_pos) else len(days)
        per_asset[str(asset_id)] = (days, first_auth, nxt)

    obs = obs.sort_values(["asset_id", "vuln_id", "package", "pos"], kind="stable")
    keys = obs[["asset_id", "vuln_id", "package"]].to_numpy(dtype=object)
    pos_all = obs["pos"].to_numpy()
    sev_all = obs["severity"].to_numpy(dtype=object)
    change = np.ones(len(obs), dtype=bool)
    if len(obs) > 1:
        change[1:] = (keys[1:] != keys[:-1]).any(axis=1)
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], len(obs))

    episodes: list[tuple] = []
    voided: list[tuple] = []
    deferred: list[tuple] = []

    for s, e in zip(starts, ends, strict=True):
        asset_id, vuln_id, package = keys[s]
        severity = sev_all[s]
        days, first_auth, nxt = per_asset[asset_id]
        found, regressions = _walk(pos_all[s:e], days, nxt, reopen_days)
        who = (asset_id, vuln_id, package, severity)
        for first, last, absent, n_reg in found:
            d0 = days[first]
            episodes.append(
                (
                    *who,
                    iso_date(d0),
                    iso_date(days[last]),
                    None if absent is None else iso_date(days[absent]),
                    float(days[last] - d0),
                    float("inf") if absent is None else float(days[absent] - d0),
                    absent is not None,
                    first == first_auth,
                    n_reg,
                )
            )
        for last, absent, back in regressions:
            if back is not None:
                voided.append(
                    (
                        *who,
                        iso_date(days[last]),
                        iso_date(days[absent]),
                        iso_date(days[back]),
                        int(days[back] - days[absent]),
                    )
                )
            if absent - last > 1:
                unauth = range(last + 1, absent)
                deferred.append(
                    (
                        *who,
                        iso_date(days[last]),
                        iso_date(days[absent]),
                        len(unauth),
                        ";".join(iso_date(days[i]) for i in unauth),
                        back is not None,
                    )
                )

    ep = pd.DataFrame(episodes, columns=EPISODE_COLUMNS)
    vo = pd.DataFrame(voided, columns=VOIDED_COLUMNS)
    de = pd.DataFrame(deferred, columns=DEFERRED_COLUMNS)
    ep = ep.sort_values(["asset_id", "vuln_id", "package", "first_detected"], kind="stable")
    vo = vo.sort_values(["closure_date", "asset_id", "vuln_id", "package"], kind="stable")
    de = de.sort_values(["closure_date", "asset_id", "vuln_id", "package"], kind="stable")
    return EpisodeSet(
        ep.reset_index(drop=True), vo.reset_index(drop=True), de.reset_index(drop=True), reopen_days
    )
