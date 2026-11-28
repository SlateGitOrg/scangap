"""Recovery tests: what the estimator reports must agree with the generator's truth."""

from datetime import date

import numpy as np
import pytest

from scangap.compare import compare_groups
from scangap.constants import SEVERITIES, SLA_DAYS
from scangap.episodes import build_episodes
from scangap.sla import summarize


def _by_severity(df, column="severity"):
    return {s: int((df[column] == s).sum()) for s in SEVERITIES}


@pytest.fixture(scope="module")
def merged(episode_set, dataset):
    return episode_set.episodes.merge(dataset.assets[["asset_id", "business_unit"]], on="asset_id")


@pytest.fixture(scope="module")
def rows(merged):
    return {r["group"]: r for r in summarize(merged)}


def test_episode_counts_match_truth(episode_set, truth):
    est = episode_set.estimation
    s = truth["summary"]
    assert len(est) == s["episodes"]
    assert _by_severity(est) == s["episodes_by_severity"]


def test_right_censored_and_prevalent_counts_match_truth(episode_set, truth):
    s = truth["summary"]
    est = episode_set.estimation
    assert int((~est["closed"]).sum()) == s["right_censored"]
    assert _by_severity(est[~est["closed"]]) == s["right_censored_by_severity"]
    prevalent = episode_set.episodes[episode_set.episodes["prevalent"]]
    assert len(prevalent) == s["excluded_prevalent"]
    assert _by_severity(prevalent) == s["excluded_prevalent_by_severity"]


def test_voided_closures_are_the_forty_regressions(episode_set, truth):
    assert len(episode_set.voided) == 40 == truth["summary"]["voided_closures"]
    found = set(
        zip(
            episode_set.voided["asset_id"],
            episode_set.voided["vuln_id"],
            episode_set.voided["package"],
            episode_set.voided["closure_date"],
            episode_set.voided["returned_date"],
            strict=True,
        )
    )
    expected = {
        (r["asset_id"], r["vuln_id"], r["package"], r["closure_date"], r["returned_date"])
        for r in truth["events"]["regressions"]
    }
    assert found == expected


def test_deferred_closures_match_truth(episode_set, truth):
    found = set(
        zip(
            episode_set.deferred["asset_id"],
            episode_set.deferred["vuln_id"],
            episode_set.deferred["package"],
            episode_set.deferred["closure_date"],
            strict=True,
        )
    )
    expected = {
        (d["asset_id"], d["vuln_id"], d["package"], d["closure_date"])
        for d in truth["events"]["deferred_closures"]
    }
    assert found == expected
    assert len(episode_set.deferred) == truth["summary"]["deferred_closures"]


def test_every_interval_equals_the_truth_interval(episode_set, truth):
    key = ["asset_id", "vuln_id", "package"]
    built = episode_set.episodes.set_index(key)
    assert built.index.is_unique
    for rec in truth["episodes"]:
        row = built.loc[(rec["asset_id"], rec["vuln_id"], rec["package"])]
        assert row["L"] == rec["L"]
        assert row["first_detected"] == rec["first_detected"]
        if rec["closed"]:
            assert row["R"] == rec["R"] and row["closure_date"] == rec["closure_date"]
        else:
            assert row["R"] == np.inf and not row["closed"]
        # The interval really brackets the true fix time.
        assert rec["L"] < rec["true_fix_days"] <= (rec["R"] if rec["closed"] else np.inf)


def test_true_sla_compliance_sits_inside_the_turnbull_bounds(rows, truth):
    for sev in SEVERITIES:
        c = rows[sev]["sla_compliance"]
        f = truth["true_cdf"][sev]["f_at_sla"]
        assert c["turnbull_low"] - 0.04 <= f <= c["turnbull_high"] + 0.04, sev


def test_true_rmst180_sits_inside_the_rmst_bounds_widened_by_three_days(rows, truth):
    for sev in SEVERITIES:
        t = rows[sev]["time_to_remediate"]
        true = truth["true_cdf"][sev]["rmst180"]
        assert t["rmst_optimistic"] - 3 <= true <= t["rmst_conservative"] + 3, sev
        assert t["rmst_optimistic"] <= t["rmst_conservative"]


def test_turnbull_fits_converged(rows):
    assert all(r["turnbull"]["converged"] for r in rows.values())


def test_naive_mean_overstates_critical_by_scan_lag(rows, truth):
    naive = rows["critical"]["time_to_remediate"]["naive_mean"]
    assert naive - truth["true_cdf"]["critical"]["rmst180"] > 2.0


def test_naive_mean_understates_medium_by_dropping_open_findings(rows, truth):
    naive = rows["medium"]["time_to_remediate"]["naive_mean"]
    assert truth["true_cdf"]["medium"]["rmst180"] - naive > 10.0


def test_naive_compliance_overstates_medium(rows, truth):
    naive = rows["medium"]["sla_compliance"]["naive"]
    assert naive - truth["true_cdf"]["medium"]["f_at_sla"] > 0.10


def test_compare_flags_only_payments_core_with_a_positive_difference(compare_result):
    flagged = [g for g in compare_result["groups"] if g["flagged"]]
    assert [g["group"] for g in flagged] == ["payments-core"]
    assert flagged[0]["difference"] > 10
    assert flagged[0]["ci_low"] > 0
    assert compare_result["k"] == 5
    assert compare_result["level"] == pytest.approx(0.99)
    others = [g for g in compare_result["groups"] if not g["flagged"]]
    assert all(g["reference_excludes"] == ["payments-core"] for g in others)


def test_compare_without_stepdown_lets_the_slow_unit_mask_the_others(dataset, episode_set):
    res = compare_groups(
        episode_set.episodes,
        dataset.assets,
        by="business_unit",
        severity="high",
        boot=200,
        seed=5,
        stepdown=False,
    )
    flagged = {g["group"]: g["difference"] for g in res["groups"] if g["flagged"]}
    assert len(res["groups"]) == 5 and len(flagged) == 5
    assert flagged["payments-core"] > 0
    assert sum(d < 0 for name, d in flagged.items() if name != "payments-core") == 4


def test_compare_same_seed_same_output_and_other_seed_differs(dataset, episode_set):
    def run(seed):
        return compare_groups(
            episode_set.episodes,
            dataset.assets,
            by="business_unit",
            severity="high",
            boot=20,
            seed=seed,
        )

    assert run(5) == run(5)
    assert run(5) != run(6)


def test_compare_validates_its_inputs(dataset, episode_set):
    with pytest.raises(ValueError, match="cannot compare"):
        compare_groups(episode_set.episodes, dataset.assets, by="nope", severity="high", boot=2)
    one_unit = dataset.assets.assign(business_unit="x")
    with pytest.raises(ValueError, match="not enough"):
        compare_groups(episode_set.episodes, one_unit, by="business_unit", severity="high", boot=2)


def test_credential_outage_records_no_closure_and_defers_to_the_next_good_scan(
    dataset, episode_set, truth
):
    cred = truth["events"]["credential_failure"]
    asset = cred["asset_id"]
    failed = [date.fromisoformat(d) for d in cred["failed_scan_dates"]]
    first, last = failed[0], failed[-1]
    ep = episode_set.episodes[episode_set.episodes["asset_id"] == asset]
    closed = ep[ep["closed"]]
    during = [d for d in closed["closure_date"] if first <= date.fromisoformat(d) <= last]
    assert during == []

    scans = dataset.scans[(dataset.scans["asset_id"] == asset) & dataset.scans["auth_ok"]]
    after = min(d for d in scans["scan_date"] if date.fromisoformat(d) > last)
    built = ep.set_index(["vuln_id", "package"])
    hit = 0
    for rec in truth["episodes"]:
        if rec["asset_id"] != asset:
            continue
        fix = date.fromisoformat(rec["first_detected"]).toordinal() + rec["true_fix_days"]
        if first.toordinal() <= fix <= last.toordinal():
            hit += 1
            row = built.loc[(rec["vuln_id"], rec["package"])]
            assert row["closure_date"] == after
    assert hit >= 1


def test_credential_outage_shows_up_as_a_coverage_gap(dataset, episode_set, truth):
    from scangap.audit import audit

    res = audit(dataset, episode_set)
    gaps = {g["asset_id"]: g["days"] for g in res["coverage_gaps"]}
    assert gaps[truth["events"]["credential_failure"]["asset_id"]] >= 35


def test_reopen_days_zero_splits_each_regression_into_two_episodes(dataset, truth):
    es = build_episodes(dataset, 0)
    assert len(es.voided) == 0
    assert len(es.estimation) == truth["summary"]["episodes_if_reopen_0"]
    assert (
        len(es.estimation) - 40 == truth["summary"]["episodes"]
        and _by_severity(es.estimation) == truth["summary"]["episodes_if_reopen_0_by_severity"]
    )
    ep = es.episodes
    repeated = ep[ep.duplicated(["asset_id", "vuln_id", "package"], keep=False)]
    assert len(repeated) == 80


def test_sla_summary_counts_add_up(rows, truth):
    for sev, row in rows.items():
        assert row["episodes"] == row["closed"] + row["right_censored"]
        assert row["sla_days"] == SLA_DAYS[sev]
        assert row["excluded_prevalent"] == truth["summary"]["excluded_prevalent_by_severity"][sev]


def test_summarize_by_business_unit_needs_a_severity(merged):
    with pytest.raises(ValueError):
        summarize(merged, by="business_unit")
    units = summarize(merged, by="business_unit", severity="high")
    assert [u["group"] for u in units] == sorted(u["group"] for u in units)
    assert sum(u["episodes"] for u in units) == int(
        ((merged["severity"] == "high") & ~merged["prevalent"]).sum()
    )


def test_payments_core_high_compliance_is_lower(merged):
    units = {u["group"]: u for u in summarize(merged, by="business_unit", severity="high")}
    slow = units["payments-core"]["sla_compliance"]["turnbull_low"]
    others = [u["sla_compliance"]["turnbull_low"] for n, u in units.items() if n != "payments-core"]
    assert slow + 0.10 < min(others)
