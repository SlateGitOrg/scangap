import json
from datetime import date

import pandas as pd
import pytest

from scangap.constants import BUSINESS_UNITS
from scangap.generator import GenConfig, generate


def test_same_seed_writes_identical_files(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate(GenConfig(seed=3, n_assets=40)).write(a)
    generate(GenConfig(seed=3, n_assets=40)).write(b)
    for name in ("assets.csv", "scans.csv", "observations.csv", "truth.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_different_seed_changes_the_data():
    a = generate(GenConfig(seed=1, n_assets=40))
    b = generate(GenConfig(seed=2, n_assets=40))
    assert not a.observations.equals(b.observations)


def test_fleet_shape(dataset, truth):
    assets = dataset.assets
    assert len(assets) == 400
    assert assets["business_unit"].value_counts().to_dict() == {
        "retail-banking": 120,
        "payments-core": 80,
        "lending": 80,
        "corporate-it": 80,
        "treasury": 40,
    }
    assert set(assets["business_unit"]) == set(BUSINESS_UNITS)
    assert (assets["scan_cadence"] == "daily").sum() == 80
    assert truth["window"] == {"start": "2026-05-03", "end": "2026-10-31", "days": 182}


def test_scan_calendar(dataset):
    scans = dataset.scans
    assert date.fromordinal(int(scans["day"].max())) <= date(2026, 10, 31)
    assert date.fromordinal(int(scans["day"].min())) >= date(2026, 5, 3)
    cadence = dataset.assets.set_index("asset_id")["scan_cadence"]
    weekly = scans[scans["asset_id"].map(cadence) == "weekly"]
    # Weekly assets scan on one weekday each.
    weekdays = weekly.groupby("asset_id")["day"].agg(lambda s: s.mod(7).nunique())
    assert (weekdays == 1).all()
    daily = scans[scans["asset_id"].map(cadence) == "daily"]
    assert len(daily) == 80 * 182
    assert daily["day"].nunique() == 182


def test_injected_scan_failures(dataset, truth):
    scans = dataset.scans
    ev = truth["events"]
    weekly_ids = set(dataset.assets.loc[dataset.assets["scan_cadence"] == "weekly", "asset_id"])
    scheduled = len(scans[scans["asset_id"].isin(weekly_ids)]) + ev["missing_weekly_scans"]
    assert ev["missing_weekly_scans"] / scheduled == pytest.approx(0.03, abs=0.01)
    assert (~scans["auth_ok"]).mean() == pytest.approx(0.05, abs=0.01)
    assert ev["auth_failed_scans"] == int((~scans["auth_ok"]).sum())


def test_credential_failure_is_four_consecutive_weekly_scans(dataset, truth):
    cred = truth["events"]["credential_failure"]
    assert len(cred["failed_scan_dates"]) == 4
    rows = dataset.scans[dataset.scans["asset_id"] == cred["asset_id"]].sort_values("day")
    failed = rows[rows["scan_date"].isin(cred["failed_scan_dates"])]
    assert not failed["auth_ok"].any()
    assert failed["day"].diff().dropna().eq(7).all()
    assert dataset.assets.set_index("asset_id").loc[cred["asset_id"], "scan_cadence"] == "weekly"


def test_first_scan_of_every_asset_is_authenticated(dataset):
    first = dataset.scans.sort_values(["asset_id", "day"]).groupby("asset_id").head(1)
    assert first["auth_ok"].all()


def test_observations_only_come_from_authenticated_scans(dataset):
    joined = dataset.observations.merge(dataset.scans[["scan_id", "auth_ok"]], on="scan_id")
    assert len(joined) == len(dataset.observations)
    assert joined["auth_ok"].all()


def test_truth_scale(truth):
    s = truth["summary"]
    assert 5500 <= s["episodes"] <= 6600
    assert 250 <= s["excluded_prevalent"] <= 360
    assert 0.12 <= s["right_censored"] / s["episodes"] <= 0.20
    assert s["voided_closures"] == 40
    assert len(truth["events"]["regressions"]) == 40


def test_regressions_return_seven_to_twenty_eight_days_after_the_true_fix(truth):
    for r in truth["events"]["regressions"]:
        assert 7.0 <= r["gap_days"] <= 28.0
        assert r["returned_date"] > r["closure_date"]


def test_truth_lists_every_episode_including_open_ones(truth):
    episodes = truth["episodes"]
    open_ones = [e for e in episodes if not e["closed"] and not e["prevalent"]]
    assert len(open_ones) == truth["summary"]["right_censored"]
    assert all(e["true_fix_days"] > 0 for e in open_ones)
    assert any(e["true_fix_date"] > truth["window"]["end"] for e in open_ones)


def test_true_cdf_matches_the_laws(truth):
    crit = truth["true_cdf"]["critical"]
    assert crit["cdf"][12] == pytest.approx(0.5, abs=0.01)
    assert crit["f_at_sla"] == pytest.approx(0.604, abs=0.005)
    med = truth["true_cdf"]["medium"]
    assert med["cdf"][60] == pytest.approx(0.5, abs=0.01)
    assert med["sla_days"] == 90
    assert 70 < med["rmst180"] < 80


def test_slow_unit_has_slower_high_fixes(truth):
    high = [e for e in truth["episodes"] if e["severity"] == "high" and not e["prevalent"]]
    df = pd.DataFrame(high)
    med = df.groupby(df["business_unit"] == "payments-core")["true_fix_days"].median()
    assert med[True] > 1.6 * med[False]


def test_truth_file_is_valid_json_and_data_is_small(fleet_dir):
    json.loads((fleet_dir / "truth.json").read_text())
    total = sum(p.stat().st_size for p in fleet_dir.iterdir())
    assert total < 8_000_000
