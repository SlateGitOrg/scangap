"""Markdown and JSON rendering of the command results."""

from __future__ import annotations

import json
import math

from .constants import RMST_TAU


def to_json(obj: object) -> str:
    def clean(x):
        if isinstance(x, float) and not math.isfinite(x):
            return None
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return x

    return json.dumps(clean(obj), indent=2) + "\n"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _pct(x: float | None) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{100 * x:.1f}%"


def _days(x: float | None) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{x:.1f}"


def _median(lo: float | None, hi: float | None) -> str:
    """Median bounds; a missing upper bound means the median lies beyond the last fix."""
    if lo is not None and hi is None:
        return f"{_days(lo)} - open-ended"
    return _range(lo, hi, _days)


def _range(lo: float | None, hi: float | None, fmt) -> str:
    if lo is not None and hi is not None and fmt(lo) == fmt(hi):
        return fmt(lo)
    return f"{fmt(lo)} - {fmt(hi)}"


def sla_markdown(rows: list[dict], by: str, truth: dict | None = None) -> str:
    """Two tables: SLA compliance, then time to remediate."""
    truth_cdf = (truth or {}).get("true_cdf", {}) if by == "severity" else {}
    has_truth = bool(truth_cdf)
    tau = rows[0]["time_to_remediate"]["tau"] if rows else RMST_TAU
    head1 = [by, "SLA days", "episodes", "open", "prevalent excluded", "naive", "midpoint"]
    head1 += ["Turnbull bounds"] + (["truth"] if has_truth else [])
    body1 = []
    for r in rows:
        c = r["sla_compliance"]
        line = [
            str(r["group"]),
            str(r["sla_days"]),
            str(r["episodes"]),
            str(r["right_censored"]),
            str(r["excluded_prevalent"]),
            _pct(c["naive"]),
            _pct(c["midpoint"]),
            _range(c["turnbull_low"], c["turnbull_high"], _pct),
        ]
        if has_truth:
            line.append(_pct(truth_cdf[r["group"]]["f_at_sla"]))
        body1.append(line)
    head2 = [by, "naive mean", "midpoint mean", "median bounds", f"RMST{tau} bounds"]
    head2 += ["truth RMST180"] if has_truth and tau == RMST_TAU else []
    body2 = []
    for r in rows:
        t, m = r["time_to_remediate"], r["median_days"]
        line = [
            str(r["group"]),
            _days(t["naive_mean"]),
            _days(t["midpoint_mean"]),
            _median(m["low"], m["high"]),
            _range(t["rmst_optimistic"], t["rmst_conservative"], _days),
        ]
        if has_truth and tau == RMST_TAU:
            line.append(_days(truth_cdf[r["group"]]["rmst180"]))
        body2.append(line)
    stuck = [str(r["group"]) for r in rows if not r["turnbull"]["converged"]]
    warning = (
        [
            f"Warning: the Turnbull EM hit its iteration cap without converging for "
            f"{', '.join(stuck)}; treat those bounds as approximate.",
            "",
        ]
        if stuck
        else []
    )
    return "\n".join(
        [
            "### SLA compliance (share of findings fixed within the SLA)",
            "",
            _table(head1, body1),
            "",
            "### Time to remediate (days since first detection)",
            "",
            _table(head2, body2),
            "",
            *warning,
        ]
    )


def compare_markdown(res: dict) -> str:
    head = [res["by"], "assets", "episodes", res["metric"].upper(), "rest", "difference"]
    head += [f"{100 * res['level']:.2f}% interval", "flag"]
    body = []
    for g in res["groups"]:
        ref = g["reference_excludes"]
        body.append(
            [
                g["group"],
                str(g["assets"]),
                str(g["episodes"]),
                _days(g["estimate"]),
                _days(g["rest"]) + (f" (w/o {', '.join(ref)})" if ref else ""),
                f"{g['difference']:+.1f}",
                f"[{g['ci_low']:+.1f}, {g['ci_high']:+.1f}]",
                "FLAG" if g["flagged"] else "",
            ]
        )
    note = (
        f"{res['severity']} severity, {res['boot']} asset-cluster bootstrap replicates "
        f"(seed {res['seed']}), Bonferroni over k={res['k']} groups."
    )
    if any(g["reference_excludes"] for g in res["groups"]):
        note += (
            " Step-down: units after the first round are compared with a reference that omits "
            "the flagged unit(s) and keep the per-test level; that round is not alpha-corrected "
            "for the sequence, so the family-wise guarantee does not hold."
        )
    if res.get("non_converged_fits"):
        note += (
            f" Warning: {res['non_converged_fits']} bootstrap EM fit(s) hit the iteration cap "
            "without converging."
        )
    note += " RMST values are the midpoint of the Turnbull RMST bounds."
    if res["skipped"]:
        note += f" Skipped (too few episodes): {', '.join(res['skipped'])}."
    return "\n".join([_table(head, body), "", note, ""])


def _section(title: str, headers: list[str], rows: list[list[str]], total: int, limit: int) -> str:
    out = [f"### {title} ({total})", ""]
    if not rows:
        return "\n".join(out + ["none", ""])
    out.append(_table(headers, rows[:limit]))
    if total > limit:
        out.append("")
        out.append(f"... {total - limit} more")
    out.append("")
    return "\n".join(out)


def audit_markdown(res: dict, limit: int = 10) -> str:
    c = res["counts"]
    voided = [
        [
            r["asset_id"],
            r["vuln_id"],
            r["package"],
            r["last_present"],
            r["closure_date"],
            r["returned_date"],
            str(r["days_to_return"]),
        ]
        for r in res["voided_closures"]
    ]
    deferred = [
        [
            r["asset_id"],
            r["vuln_id"],
            r["package"],
            r["last_present"],
            r["closure_date"],
            r["unauthenticated_scan_dates"].replace(";", ", "),
            "voided" if r["voided"] else "kept",
        ]
        for r in res["deferred_closures"]
    ]
    gaps = [
        [r["asset_id"], r["from_date"], r["to_date"], str(r["days"])] for r in res["coverage_gaps"]
    ]
    parts = [
        _section(
            f"Voided closures: findings back within {res['reopen_days']} days",
            ["asset", "vuln", "package", "last present", "closed", "present again", "days"],
            voided,
            c["voided_closures"],
            limit,
        ),
        _section(
            "Deferred closures: an unauthenticated scan sat between last present and first absent",
            [
                "asset",
                "vuln",
                "package",
                "last present",
                "closed",
                "unauthenticated scans",
                "closure",
            ],
            deferred,
            c["deferred_closures"],
            limit,
        ),
        _section(
            f"Assets with more than {res['gap_days']} days between authenticated scans",
            ["asset", "from", "to", "days"],
            gaps,
            c["coverage_gaps"],
            limit,
        ),
    ]
    return "\n".join(parts)


def episodes_markdown(summary: list[dict], reopen_days: int) -> str:
    head = ["severity", "episodes", "closed", "open", "prevalent excluded", "voided closures"]
    body = [
        [
            r["severity"],
            str(r["episodes"]),
            str(r["closed"]),
            str(r["open"]),
            str(r["prevalent_excluded"]),
            str(r["voided_closures"]),
        ]
        for r in summary
    ]
    return "\n".join([f"Reopen window: {reopen_days} days", "", _table(head, body), ""])
