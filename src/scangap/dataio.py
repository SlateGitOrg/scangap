"""Loading and validating the scan CSVs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

_BOOL = {"true": True, "false": False, "1": True, "0": False}


@dataclass
class Dataset:
    assets: pd.DataFrame
    scans: pd.DataFrame
    observations: pd.DataFrame


def day_number(iso: str) -> int:
    return date.fromisoformat(iso).toordinal()


def iso_date(day: int | float) -> str:
    return date.fromordinal(int(day)).isoformat()


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    return df


def load_dataset(data_dir: str | Path) -> Dataset:
    """Read assets, scans and observations from a directory written by `scangap generate`."""
    data_dir = Path(data_dir)
    assets = _read(data_dir / "assets.csv", ["asset_id", "business_unit", "scan_cadence"])
    scans = _read(data_dir / "scans.csv", ["scan_id", "asset_id", "scan_date", "auth_ok"])
    obs = _read(data_dir / "observations.csv", ["scan_id", "vuln_id", "package", "severity"])
    auth = scans["auth_ok"].str.lower().map(_BOOL)
    if auth.isna().any():
        raise ValueError("scans.csv: auth_ok must be true or false")
    scans = scans.assign(
        auth_ok=auth.astype(bool),
        day=[day_number(s) for s in scans["scan_date"]],
    )
    return Dataset(assets=assets, scans=scans, observations=obs)


def load_truth(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
