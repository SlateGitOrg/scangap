import json

import pytest
from typer.testing import CliRunner

from helpers import clean
from scangap.cli import app

runner = CliRunner()


def run(*args):
    result = runner.invoke(app, [str(a) for a in args])
    return result.exit_code, clean(result.output)


@pytest.fixture(scope="module")
def small_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("small")
    code, text = run("generate", "--seed", 4, "--out", out, "--assets", 60)
    assert code == 0
    assert "wrote" in text and "60 assets" in text
    return out


def test_generate_writes_the_four_files(small_dir):
    names = sorted(p.name for p in small_dir.iterdir())
    assert names == ["assets.csv", "observations.csv", "scans.csv", "truth.json"]


def test_episodes_markdown_and_csv(small_dir, tmp_path):
    out = tmp_path / "episodes.csv"
    code, text = run("episodes", "--data", small_dir, "--out", out)
    assert code == 0
    assert "Reopen window: 90 days" in text
    assert "| severity | episodes | closed | open |" in text
    header = out.read_text().splitlines()[0]
    assert header.startswith("asset_id,vuln_id,package,severity,first_detected")


def test_episodes_json_counts_match_truth(small_dir):
    code, text = run("episodes", "--data", small_dir, "--format", "json")
    assert code == 0
    got = {r["severity"]: r["episodes"] for r in json.loads(text)["by_severity"]}
    truth = json.loads((small_dir / "truth.json").read_text())
    assert got == truth["summary"]["episodes_by_severity"]


def test_sla_markdown_with_truth_column(fleet_dir):
    code, text = run("sla", "--data", fleet_dir, "--truth", fleet_dir / "truth.json")
    assert code == 0
    assert "### SLA compliance" in text and "Turnbull bounds" in text
    assert "| truth |" in text and "truth RMST180" in text
    for sev in ("critical", "high", "medium"):
        assert f"| {sev} |" in text


def test_sla_json_has_bounds_and_no_nan(fleet_dir):
    code, text = run("sla", "--data", fleet_dir, "--format", "json")
    assert code == 0
    rows = json.loads(text)["rows"]
    assert [r["group"] for r in rows] == ["critical", "high", "medium"]
    for r in rows:
        c = r["sla_compliance"]
        assert c["turnbull_low"] <= c["turnbull_high"]


def test_sla_by_business_unit_requires_severity(fleet_dir):
    code, text = run("sla", "--data", fleet_dir, "--by", "business_unit")
    assert code != 0 and "needs --severity" in text
    code, text = run("sla", "--data", fleet_dir, "--by", "business_unit", "--severity", "high")
    assert code == 0 and "payments-core" in text


def test_sla_rejects_bad_options(fleet_dir):
    assert run("sla", "--data", fleet_dir, "--by", "color")[0] != 0
    assert run("sla", "--data", fleet_dir, "--format", "xml")[0] != 0
    assert run("sla", "--data", fleet_dir, "--severity", "low")[0] != 0


def test_missing_data_directory_is_a_clean_error(tmp_path):
    code, text = run("sla", "--data", tmp_path / "nope")
    assert code != 0 and "missing" in text


def test_audit_markdown_lists_the_forty_regressions(fleet_dir):
    code, text = run("audit", "--data", fleet_dir, "--limit", 3)
    assert code == 0
    assert "Voided closures: findings back within 90 days (40)" in text
    assert "... 37 more" in text
    assert "Assets with more than 21 days between authenticated scans" in text


def test_audit_json_is_complete(fleet_dir):
    code, text = run("audit", "--data", fleet_dir, "--format", "json")
    assert code == 0
    res = json.loads(text)
    assert res["counts"]["voided_closures"] == len(res["voided_closures"]) == 40
    assert res["counts"]["deferred_closures"] == len(res["deferred_closures"])


def test_audit_gap_threshold_is_an_option(fleet_dir):
    code, text = run("audit", "--data", fleet_dir, "--gap-days", 34, "--format", "json")
    assert code == 0
    assert json.loads(text)["counts"]["coverage_gaps"] == 1


def test_compare_markdown_and_json_agree(small_dir):
    code, md = run("compare", "--data", small_dir, "--boot", 10, "--severity", "medium")
    assert code == 0 and "Bonferroni over k=5 groups" in md
    code, js = run(
        "compare", "--data", small_dir, "--boot", 10, "--severity", "medium", "--format", "json"
    )
    res = json.loads(js)
    assert res["metric"] == "rmst90" and res["boot"] == 10 and res["seed"] == 5
    assert {g["group"] for g in res["groups"]} <= {
        "payments-core",
        "retail-banking",
        "lending",
        "treasury",
        "corporate-it",
    }


def test_compare_same_seed_gives_identical_cli_output(small_dir):
    args = ("compare", "--data", small_dir, "--boot", 8, "--seed", 9, "--format", "json")
    assert run(*args) == run(*args)


def test_compare_rejects_bad_metric(small_dir):
    assert run("compare", "--data", small_dir, "--metric", "mean")[0] != 0
    assert run("compare", "--data", small_dir, "--severity", "low")[0] != 0


def test_help_lists_the_five_commands():
    code, text = run("--help")
    assert code == 0
    for name in ("generate", "episodes", "sla", "compare", "audit"):
        assert name in text


def test_sla_cadence_filter_widens_the_bounds_for_weekly_only_scans(fleet_dir):
    truth = json.loads((fleet_dir / "truth.json").read_text())
    code, all_js = run("sla", "--data", fleet_dir, "--format", "json")
    code, weekly_js = run("sla", "--data", fleet_dir, "--cadence", "weekly", "--format", "json")
    assert code == 0
    full = {r["group"]: r for r in json.loads(all_js)["rows"]}
    weekly = {r["group"]: r for r in json.loads(weekly_js)["rows"]}
    c = weekly["critical"]["sla_compliance"]
    f = truth["true_cdf"]["critical"]["f_at_sla"]
    assert c["turnbull_high"] - c["turnbull_low"] > 0.10
    assert c["turnbull_low"] - 0.04 <= f <= c["turnbull_high"] + 0.04
    assert weekly["critical"]["episodes"] < full["critical"]["episodes"]
    assert run("sla", "--data", fleet_dir, "--cadence", "hourly")[0] != 0


def test_markdown_warns_when_the_em_did_not_converge():
    from scangap import report

    row = {
        "group": "high",
        "sla_days": 30,
        "episodes": 5,
        "right_censored": 0,
        "excluded_prevalent": 0,
        "sla_compliance": {
            "turnbull_low": 0.5,
            "turnbull_high": 0.5,
            "naive": 0.5,
            "midpoint": 0.5,
        },
        "median_days": {"low": 56.0, "high": None},
        "time_to_remediate": {
            "tau": 180,
            "rmst_optimistic": 1.0,
            "rmst_conservative": 2.0,
            "naive_mean": 1.0,
            "midpoint_mean": 1.0,
        },
        "turnbull": {"iterations": 20000, "converged": False},
    }
    out = report.sla_markdown([row], "severity")
    assert "56.0 - open-ended" in out
    assert "n/a" not in out.split("median bounds")[1].split("\n")[2]
    assert "without converging for high" in clean(out)
    row["turnbull"]["converged"] = True
    assert "Warning" not in report.sla_markdown([row], "severity")


def test_compare_counts_bootstrap_fits_that_hit_the_iteration_cap(small_dir, monkeypatch):
    from scangap import compare as cmp

    monkeypatch.setattr(cmp, "BOOT_MAX_ITER", 1)
    res = json.loads(
        runner.invoke(
            app,
            ["compare", "--data", str(small_dir), "--boot", "3", "--format", "json"],
        ).output
    )
    assert res["non_converged_fits"] > 0
    out = runner.invoke(app, ["compare", "--data", str(small_dir), "--boot", "3"]).output
    assert "hit the iteration cap" in clean(out)
    assert "midpoint of the Turnbull RMST bounds" in clean(out)
