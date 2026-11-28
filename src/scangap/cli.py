"""Command line interface: generate, episodes, sla, compare, audit."""

from pathlib import Path
from typing import Annotated

import typer

from . import report
from .audit import audit as run_audit
from .compare import compare_groups
from .constants import DEFAULT_GAP_DAYS, DEFAULT_REOPEN_DAYS, SEVERITIES
from .dataio import Dataset, load_dataset, load_truth
from .episodes import EpisodeSet, build_episodes
from .generator import GenConfig, generate
from .sla import summarize

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
    help="Time-to-remediate from periodic scans with interval-censored fix dates.",
)

DataOpt = Annotated[Path, typer.Option("--data", "-d", help="Directory with the scan CSVs.")]
ReopenOpt = Annotated[
    int,
    typer.Option(
        "--reopen-days", min=0, help="A finding back within this many days of its closure voids it."
    ),
]
FormatOpt = Annotated[str, typer.Option("--format", help="md or json.")]


def _check_format(fmt: str) -> str:
    if fmt not in ("md", "json"):
        raise typer.BadParameter("format must be md or json", param_hint="--format")
    return fmt


def _load(data: Path, reopen_days: int) -> tuple[Dataset, EpisodeSet]:
    try:
        ds = load_dataset(data)
        return ds, build_episodes(ds, reopen_days)
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--data") from exc


def _with_units(es: EpisodeSet, ds: Dataset):
    cols = ["asset_id", "business_unit", "scan_cadence"]
    return es.episodes.merge(ds.assets[cols], on="asset_id", how="left")


@app.command("generate")
def generate_cmd(
    seed: Annotated[int, typer.Option(help="Random seed.")] = 11,
    out: Annotated[Path, typer.Option(help="Output directory.")] = Path("data"),
    assets: Annotated[int, typer.Option(min=20, help="Number of assets.")] = 400,
) -> None:
    """Write assets.csv, scans.csv, observations.csv and truth.json."""
    data = generate(GenConfig(seed=seed, n_assets=assets))
    data.write(out)
    s = data.truth["summary"]
    typer.echo(
        f"wrote {out}: {len(data.assets)} assets, {len(data.scans)} scans, "
        f"{len(data.observations)} observations, {s['episodes']} episodes "
        f"({s['right_censored']} open), {s['excluded_prevalent']} already present at the first "
        f"scan, {s['voided_closures']} regressions"
    )


@app.command("episodes")
def episodes_cmd(
    data: DataOpt = Path("data"),
    reopen_days: ReopenOpt = DEFAULT_REOPEN_DAYS,
    out: Annotated[Path | None, typer.Option(help="Write every episode to this CSV.")] = None,
    fmt: Annotated[str, typer.Option("--format", help="md or json.")] = "md",
) -> None:
    """Build episodes and print their counts."""
    _check_format(fmt)
    _, es = _load(data, reopen_days)
    ep = es.episodes
    summary = []
    for sev in SEVERITIES:
        grp = ep[ep["severity"] == sev]
        est = grp[~grp["prevalent"]]
        summary.append(
            {
                "severity": sev,
                "episodes": int(len(est)),
                "closed": int(est["closed"].sum()),
                "open": int((~est["closed"]).sum()),
                "prevalent_excluded": int(grp["prevalent"].sum()),
                "voided_closures": int((es.voided["severity"] == sev).sum()),
            }
        )
    if out is not None:
        ep.to_csv(out, index=False, lineterminator="\n")
    if fmt == "json":
        typer.echo(report.to_json({"reopen_days": reopen_days, "by_severity": summary}), nl=False)
    else:
        typer.echo(report.episodes_markdown(summary, reopen_days), nl=False)


@app.command("sla")
def sla_cmd(
    data: DataOpt = Path("data"),
    by: Annotated[str, typer.Option(help="severity or business_unit.")] = "severity",
    severity: Annotated[str | None, typer.Option(help="Restrict to one severity.")] = None,
    cadence: Annotated[
        str | None, typer.Option(help="Only assets scanned daily or weekly.")
    ] = None,
    reopen_days: ReopenOpt = DEFAULT_REOPEN_DAYS,
    truth: Annotated[Path | None, typer.Option(help="truth.json, adds a truth column.")] = None,
    fmt: FormatOpt = "md",
) -> None:
    """SLA compliance bounds and time to remediate per group."""
    _check_format(fmt)
    if by not in ("severity", "business_unit"):
        raise typer.BadParameter("by must be severity or business_unit", param_hint="--by")
    if by == "business_unit" and severity is None:
        raise typer.BadParameter("--by business_unit needs --severity", param_hint="--severity")
    if severity is not None and severity not in SEVERITIES:
        raise typer.BadParameter(f"severity must be one of {SEVERITIES}", param_hint="--severity")
    if cadence not in (None, "daily", "weekly"):
        raise typer.BadParameter("cadence must be daily or weekly", param_hint="--cadence")
    ds, es = _load(data, reopen_days)
    frame = _with_units(es, ds)
    if cadence is not None:
        frame = frame[frame["scan_cadence"] == cadence]
    rows = summarize(frame, by=by, severity=severity)
    if fmt == "json":
        typer.echo(report.to_json({"by": by, "reopen_days": reopen_days, "rows": rows}), nl=False)
    else:
        loaded = load_truth(truth) if truth is not None else None
        typer.echo(report.sla_markdown(rows, by, loaded), nl=False)


@app.command("compare")
def compare_cmd(
    data: DataOpt = Path("data"),
    by: Annotated[
        str, typer.Option(help="Asset column to compare: business_unit or scan_cadence.")
    ] = "business_unit",
    severity: Annotated[str, typer.Option(help="Severity to compare.")] = "high",
    metric: Annotated[str, typer.Option(help="rmst<days>, for example rmst90.")] = "rmst90",
    boot: Annotated[int, typer.Option(min=1, help="Bootstrap replicates.")] = 200,
    seed: Annotated[int, typer.Option(help="Bootstrap seed.")] = 5,
    reopen_days: ReopenOpt = DEFAULT_REOPEN_DAYS,
    stepdown: Annotated[
        bool,
        typer.Option(
            "--stepdown/--no-stepdown",
            help="Drop flagged groups from the reference (later rounds not alpha-corrected).",
        ),
    ] = True,
    fmt: FormatOpt = "md",
) -> None:
    """Each group's RMST difference from the rest, by asset-cluster bootstrap.

    RMST here is the midpoint of the Turnbull RMST bounds; `sla` reports the bounds.
    """
    _check_format(fmt)
    if severity not in SEVERITIES:
        raise typer.BadParameter(f"severity must be one of {SEVERITIES}", param_hint="--severity")
    if not metric.startswith("rmst") or not metric[4:].isdigit() or int(metric[4:]) < 1:
        raise typer.BadParameter("metric must look like rmst90", param_hint="--metric")
    ds, es = _load(data, reopen_days)
    try:
        res = compare_groups(
            es.episodes,
            ds.assets,
            by=by,
            severity=severity,
            tau=int(metric[4:]),
            boot=boot,
            seed=seed,
            stepdown=stepdown,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(report.to_json(res) if fmt == "json" else report.compare_markdown(res), nl=False)


@app.command("audit")
def audit_cmd(
    data: DataOpt = Path("data"),
    reopen_days: ReopenOpt = DEFAULT_REOPEN_DAYS,
    gap_days: Annotated[
        int, typer.Option(min=1, help="Longest tolerated gap between scans.")
    ] = DEFAULT_GAP_DAYS,
    limit: Annotated[int, typer.Option(min=1, help="Rows per section in Markdown.")] = 10,
    fmt: FormatOpt = "md",
) -> None:
    """Voided closures, deferred closures and assets with long scan gaps."""
    _check_format(fmt)
    ds, es = _load(data, reopen_days)
    res = run_audit(ds, es, gap_days)
    typer.echo(
        report.to_json(res) if fmt == "json" else report.audit_markdown(res, limit), nl=False
    )


if __name__ == "__main__":
    app()
