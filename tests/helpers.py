from __future__ import annotations

import re
from datetime import date, timedelta

import pandas as pd

from scangap.dataio import Dataset

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean(text: str) -> str:
    """Strip ANSI codes and collapse whitespace so assertions survive any terminal."""
    return re.sub(r"\s+", " ", ANSI.sub("", text)).strip()


def make_dataset(rows: list[tuple[int, bool, bool]], asset_id: str = "A1") -> Dataset:
    """One asset, one finding. Each row is (day, authenticated, present)."""
    base = date(2026, 1, 1)
    scans, obs = [], []
    for i, (day, auth, present) in enumerate(rows):
        scan_id = f"S{i + 1}"
        iso = (base + timedelta(days=day)).isoformat()
        scans.append(
            {
                "scan_id": scan_id,
                "asset_id": asset_id,
                "scan_date": iso,
                "auth_ok": auth,
                "day": (base + timedelta(days=day)).toordinal(),
            }
        )
        if present:
            obs.append({"scan_id": scan_id, "vuln_id": "V1", "package": "pkg", "severity": "high"})
    assets = pd.DataFrame([{"asset_id": asset_id, "business_unit": "u1", "scan_cadence": "weekly"}])
    return Dataset(assets, pd.DataFrame(scans), pd.DataFrame(obs))
