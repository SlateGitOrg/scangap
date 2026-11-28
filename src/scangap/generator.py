"""Seeded generator of a bank's weekly-scan fleet, with the truth the analysis must recover.

True fix times are drawn from known per-severity laws and observed through scan cadence, missed
scans, failed authentication and rollbacks. The truth file keeps every episode's true fix time,
including those never observed because the finding was still open at the end of the window.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import laws
from .constants import BUSINESS_UNITS, RMST_TAU, SEVERITIES, SLA_DAYS, UNIT_SHARES

PACKAGES = (
    "openssl", "glibc", "curl", "zlib", "libxml2", "sqlite", "nginx", "apache-httpd", "openssh",
    "bash", "sudo", "polkit", "systemd", "kernel", "log4j-core", "jackson-databind", "spring-web",
    "tomcat", "postgresql", "mysql-server", "redis", "python3", "nodejs", "openjdk", "git",
    "libpng", "libtiff", "expat", "krb5", "samba", "bind9", "dnsmasq", "vim", "perl", "ruby",
    "php", "grub2", "libssh", "ghostscript", "busybox",
)  # fmt: skip

SEVERITY_SHARES = {"critical": 0.25, "high": 0.40, "medium": 0.35}
CATALOG_SIZE = 300
MAX_FINDINGS_PER_ASSET = 120


@dataclass(frozen=True)
class GenConfig:
    seed: int = 11
    n_assets: int = 400
    weeks: int = 26
    end: date = date(2026, 10, 31)
    daily_share: float = 0.20
    missing_rate: float = 0.03
    auth_fail_rate: float = 0.05
    cred_fail_scans: int = 4
    cred_fail_first: int = 9
    n_regressions: int = 40
    mean_new_findings: float = 15.0
    mean_prevalent: float = 0.75
    arrival_skew: float = 1.9  # arrival density decays over the window

    @property
    def n_days(self) -> int:
        return self.weeks * 7

    @property
    def start(self) -> date:
        return self.end - timedelta(days=self.n_days - 1)


@dataclass
class GeneratedData:
    assets: pd.DataFrame
    scans: pd.DataFrame
    observations: pd.DataFrame
    truth: dict

    def write(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.assets.to_csv(out_dir / "assets.csv", index=False, lineterminator="\n")
        scans = self.scans.copy()
        scans["auth_ok"] = scans["auth_ok"].map({True: "true", False: "false"})
        scans.to_csv(out_dir / "scans.csv", index=False, lineterminator="\n")
        self.observations.to_csv(out_dir / "observations.csv", index=False, lineterminator="\n")
        with open(out_dir / "truth.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump(self.truth, fh, indent=1)
            fh.write("\n")


@dataclass
class _Asset:
    asset_id: str
    unit: str
    cadence: str
    weekday: int
    days: np.ndarray | None = None
    auth: np.ndarray | None = None
    scan_ids: np.ndarray | None = None
    failed_days: list[int] | None = None

    @property
    def auth_days(self) -> np.ndarray:
        return self.days[self.auth]

    @property
    def auth_ids(self) -> np.ndarray:
        return self.scan_ids[self.auth]


@dataclass
class _Episode:
    asset: _Asset
    vuln_id: str
    package: str
    severity: str
    prevalent: bool
    d0: int
    true_days: float
    first_fix: float | None = None
    gap: float | None = None

    @property
    def fix(self) -> float:
        return self.d0 + self.true_days


def _largest_remainder(total: int, shares: dict[str, float]) -> dict[str, int]:
    raw = {k: total * v for k, v in shares.items()}
    counts = {k: int(v) for k, v in raw.items()}
    order = sorted(raw, key=lambda k: (-(raw[k] - counts[k]), k))
    for k in order[: total - sum(counts.values())]:
        counts[k] += 1
    return counts


def _make_assets(cfg: GenConfig, rng: np.random.Generator) -> list[_Asset]:
    counts = _largest_remainder(cfg.n_assets, UNIT_SHARES)
    units = [u for u in BUSINESS_UNITS for _ in range(counts[u])]
    units = [units[i] for i in rng.permutation(len(units))]
    daily = set(rng.permutation(cfg.n_assets)[: round(cfg.daily_share * cfg.n_assets)].tolist())
    weekdays = rng.integers(0, 7, cfg.n_assets)
    return [
        _Asset(
            asset_id=f"A{i + 1:04d}",
            unit=units[i],
            cadence="daily" if i in daily else "weekly",
            weekday=int(weekdays[i]),
        )
        for i in range(cfg.n_assets)
    ]


def _make_scans(assets: list[_Asset], cfg: GenConfig, rng: np.random.Generator):
    """Assign scan days and authentication to every asset; returns (cred asset, missing count)."""
    weekly = [a for a in assets if a.cadence == "weekly"]
    cred = weekly[int(rng.integers(0, len(weekly)))]
    missing = 0
    for a in assets:
        weekly_asset = a.cadence == "weekly"
        days = np.arange(a.weekday if weekly_asset else 0, cfg.n_days, 7 if weekly_asset else 1)
        keep = (
            rng.random(len(days)) >= cfg.missing_rate if weekly_asset else np.ones(len(days), bool)
        )
        auth = rng.random(len(days)) >= cfg.auth_fail_rate
        keep[0] = True
        auth[0] = True
        if a is cred:
            span = slice(cfg.cred_fail_first, cfg.cred_fail_first + cfg.cred_fail_scans)
            keep[span] = True
            auth[span] = False
            a.failed_days = days[span].tolist()
        missing += int(np.sum(~keep))
        a.days, a.auth = days[keep], auth[keep]
    next_id = 1
    for a in assets:
        a.scan_ids = np.array([f"S{next_id + j:06d}" for j in range(len(a.days))])
        next_id += len(a.days)
    return cred, missing


def _make_catalog(rng: np.random.Generator) -> list[tuple[str, str, str]]:
    counts = _largest_remainder(CATALOG_SIZE, SEVERITY_SHARES)
    sevs = [s for s in SEVERITIES for _ in range(counts[s])]
    sevs = [sevs[i] for i in rng.permutation(len(sevs))]
    pkgs = rng.integers(0, len(PACKAGES), CATALOG_SIZE)
    return [(f"SYN-2026-{i + 1:04d}", PACKAGES[pkgs[i]], sevs[i]) for i in range(CATALOG_SIZE)]


def _draw_episodes(assets, cred, catalog, cfg, rng) -> list[_Episode]:
    episodes: list[_Episode] = []
    for a in assets:
        n_prev = int(rng.poisson(cfg.mean_prevalent))
        boost = 2.0 if a is cred else 1.0
        n_new = int(rng.poisson(cfg.mean_new_findings * boost * rng.gamma(4.0, 0.25)))
        total = min(n_prev + n_new, MAX_FINDINGS_PER_ASSET, len(catalog))
        picks = rng.choice(len(catalog), size=total, replace=False)
        first_day = int(a.days[0])
        span = cfg.n_days - 1 - first_day
        remaining = rng.beta(cfg.arrival_skew, 1.0, size=total) * span
        intros = np.maximum(first_day + 1, np.ceil(cfg.n_days - 1 - remaining).astype(int))
        auth_days = a.auth_days
        for i, c in enumerate(picks):
            vuln_id, package, severity = catalog[int(c)]
            prevalent = i < n_prev
            if prevalent:
                d0 = first_day
            else:
                j = int(np.searchsorted(auth_days, intros[i], side="left"))
                if j >= len(auth_days):
                    continue  # never detected inside the window
                d0 = int(auth_days[j])
            true_days = laws.sample(severity, laws.time_factor(severity, a.unit), rng)
            episodes.append(_Episode(a, vuln_id, package, severity, prevalent, d0, true_days))
    return episodes


def _present_mask(ep: _Episode, days: np.ndarray) -> np.ndarray:
    mask = (days >= ep.d0) & (days < ep.fix)
    if ep.first_fix is not None:
        mask &= ~((days >= ep.first_fix) & (days < ep.first_fix + ep.gap))
    return mask


def _regression_observable(ep: _Episode, first_fix: float, gap: float) -> bool:
    """True if scans see the closure at first_fix and the return before the final fix."""
    ad = ep.asset.auth_days
    j = int(np.searchsorted(ad, first_fix, side="left"))
    if j >= len(ad) or ad[j] >= first_fix + gap:
        return False  # no authenticated scan inside the gap
    k = int(np.searchsorted(ad, first_fix + gap, side="left"))
    return k < len(ad) and ad[k] < ep.fix


def _inject_regressions(episodes, cred, cfg, rng) -> int:
    candidates = [i for i, e in enumerate(episodes) if not e.prevalent and e.asset is not cred]
    rng.shuffle(candidates)
    done = 0
    for i in candidates:
        if done == cfg.n_regressions:
            break
        ep = episodes[i]
        gap = float(rng.uniform(7.0, 28.0))
        back = float(rng.uniform(2.0, 14.0))
        first_fix = ep.fix - gap - back
        if first_fix <= ep.d0 + 1.0 or not _regression_observable(ep, first_fix, gap):
            continue
        ep.first_fix, ep.gap = first_fix, gap
        done += 1
    if done < cfg.n_regressions:
        raise RuntimeError("could not place the requested number of regressions")
    return done


def _closure(days_all, auth_all, ad, last_present: int, after: float):
    """First authenticated day >= after, and the unauthenticated scan days before it."""
    j = int(np.searchsorted(ad, after, side="left"))
    if j >= len(ad):
        return None, []
    absent = int(ad[j])
    unauth = days_all[(days_all > last_present) & (days_all < absent) & ~auth_all]
    return absent, unauth.tolist()


def _iso(cfg: GenConfig, day: int | float) -> str:
    return (cfg.start + timedelta(days=int(np.floor(day)))).isoformat()


def _observe(episodes, cfg):
    """Build observation rows and the truth record of every episode and regression."""
    obs_scan, obs_vuln, obs_pkg, obs_sev = [], [], [], []
    records, regressions, deferred = [], [], []
    for ep in episodes:
        a = ep.asset
        ad, aid = a.auth_days, a.auth_ids
        mask = _present_mask(ep, ad)
        present = ad[mask]
        n = int(mask.sum())
        obs_scan.append(aid[mask])
        obs_vuln.extend([ep.vuln_id] * n)
        obs_pkg.extend([ep.package] * n)
        obs_sev.extend([ep.severity] * n)
        last = int(present.max())
        absent, unauth = _closure(a.days, a.auth, ad, last, ep.fix)
        if unauth:
            deferred.append(
                {
                    "asset_id": a.asset_id,
                    "vuln_id": ep.vuln_id,
                    "package": ep.package,
                    "closure_date": _iso(cfg, absent),
                }
            )
        regression = None
        if ep.first_fix is not None:
            before = present[present < ep.first_fix]
            gone, gone_unauth = _closure(a.days, a.auth, ad, int(before.max()), ep.first_fix)
            back = int(ad[np.searchsorted(ad, ep.first_fix + ep.gap, side="left")])
            regression = {
                "asset_id": a.asset_id,
                "vuln_id": ep.vuln_id,
                "package": ep.package,
                "closure_date": _iso(cfg, gone),
                "returned_date": _iso(cfg, back),
                "gap_days": round(ep.gap, 6),
            }
            regressions.append(regression)
            if gone_unauth:
                deferred.append(
                    {
                        "asset_id": a.asset_id,
                        "vuln_id": ep.vuln_id,
                        "package": ep.package,
                        "closure_date": _iso(cfg, gone),
                    }
                )
        records.append(
            {
                "asset_id": a.asset_id,
                "vuln_id": ep.vuln_id,
                "package": ep.package,
                "severity": ep.severity,
                "business_unit": a.unit,
                "first_detected": _iso(cfg, ep.d0),
                "prevalent": ep.prevalent,
                "true_fix_days": round(ep.true_days, 6),
                "true_fix_date": _iso(cfg, ep.fix),
                "regression": regression is not None,
                "L": last - ep.d0,
                "R": None if absent is None else absent - ep.d0,
                "closed": absent is not None,
                "closure_date": None if absent is None else _iso(cfg, absent),
            }
        )
    observations = pd.DataFrame(
        {
            "scan_id": np.concatenate(obs_scan),
            "vuln_id": obs_vuln,
            "package": obs_pkg,
            "severity": obs_sev,
        }
    )
    return observations, records, regressions, deferred


def _true_cdfs(records: list[dict]) -> dict:
    grid = np.arange(0, RMST_TAU + 1, dtype=float)
    fine = np.linspace(0.0, RMST_TAU, RMST_TAU * 20 + 1)
    out = {}
    for sev in SEVERITIES:
        rows = [r for r in records if r["severity"] == sev and not r["prevalent"]]
        shares = {u: sum(r["business_unit"] == u for r in rows) / len(rows) for u in BUSINESS_UNITS}
        mix = lambda t, s=sev, sh=shares: sum(  # noqa: E731
            w * laws.cdf(s, laws.time_factor(s, u), t) for u, w in sh.items()
        )
        sla = SLA_DAYS[sev]
        out[sev] = {
            "sla_days": sla,
            "unit_shares": {u: round(w, 6) for u, w in shares.items()},
            "f_at_sla": float(mix(np.array([float(sla)]))[0]),
            "rmst180": laws.rmst(mix(fine), fine),
            "grid_days": grid.astype(int).tolist(),
            "cdf": [round(float(v), 8) for v in mix(grid)],
        }
    return out


def generate(config: GenConfig | None = None) -> GeneratedData:
    cfg = config or GenConfig()
    rng = np.random.default_rng(cfg.seed)
    assets = _make_assets(cfg, rng)
    cred, missing = _make_scans(assets, cfg, rng)
    catalog = _make_catalog(rng)
    episodes = _draw_episodes(assets, cred, catalog, cfg, rng)
    _inject_regressions(episodes, cred, cfg, rng)
    observations, records, regressions, deferred = _observe(episodes, cfg)

    asset_rows = [
        {"asset_id": a.asset_id, "business_unit": a.unit, "scan_cadence": a.cadence} for a in assets
    ]
    scan_rows = [
        {
            "scan_id": sid,
            "asset_id": a.asset_id,
            "scan_date": _iso(cfg, d),
            "auth_ok": bool(ok),
        }
        for a in assets
        for sid, d, ok in zip(a.scan_ids, a.days, a.auth, strict=True)
    ]
    scans = pd.DataFrame(scan_rows)
    observations = observations.sort_values(["scan_id", "vuln_id", "package"], kind="stable")
    observations = observations.reset_index(drop=True)

    est = [r for r in records if not r["prevalent"]]
    by_sev = lambda rows, key: {  # noqa: E731
        s: sum(1 for r in rows if r["severity"] == s and key(r)) for s in SEVERITIES
    }
    summary = {
        "episodes": len(est),
        "episodes_by_severity": by_sev(est, lambda r: True),
        "right_censored": sum(not r["closed"] for r in est),
        "right_censored_by_severity": by_sev(est, lambda r: not r["closed"]),
        "excluded_prevalent": len(records) - len(est),
        "excluded_prevalent_by_severity": by_sev(
            [r for r in records if r["prevalent"]], lambda r: True
        ),
        "voided_closures": len(regressions),
        "deferred_closures": len(deferred),
        "episodes_if_reopen_0": len(est) + len(regressions),
        "episodes_if_reopen_0_by_severity": {
            s: by_sev(est, lambda r: True)[s]
            + sum(1 for r in est if r["severity"] == s and r["regression"])
            for s in SEVERITIES
        },
    }
    truth = {
        "seed": cfg.seed,
        "window": {
            "start": cfg.start.isoformat(),
            "end": cfg.end.isoformat(),
            "days": cfg.n_days,
        },
        "laws": {
            "critical": "Weibull(shape 1.3, median 12 d)",
            "high": "Weibull(shape 1.1, median 28 d); payments-core scaled by 2.0",
            "medium": "lognormal(median 60 d, sigma 0.8)",
        },
        "summary": summary,
        "events": {
            "missing_weekly_scans": missing,
            "auth_failed_scans": int((~scans["auth_ok"]).sum()),
            "credential_failure": {
                "asset_id": cred.asset_id,
                "failed_scan_dates": [_iso(cfg, d) for d in cred.failed_days],
            },
            "regressions": regressions,
            "deferred_closures": deferred,
        },
        "true_cdf": _true_cdfs(records),
        "episodes": records,
    }
    return GeneratedData(pd.DataFrame(asset_rows), scans, observations, truth)
