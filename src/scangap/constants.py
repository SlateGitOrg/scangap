"""Policy and generator constants shared by the package."""

from __future__ import annotations

SEVERITIES: tuple[str, ...] = ("critical", "high", "medium")

# Remediation SLA in days since first detection.
SLA_DAYS: dict[str, int] = {"critical": 15, "high": 30, "medium": 90}

# Horizon of the restricted mean time to remediate reported by `sla`.
RMST_TAU = 180

# A finding present again within this many days of its closure voids the closure.
DEFAULT_REOPEN_DAYS = 90

# Assets whose authenticated scans are further apart than this are listed by `audit`.
DEFAULT_GAP_DAYS = 21

BUSINESS_UNITS: tuple[str, ...] = (
    "payments-core",
    "retail-banking",
    "lending",
    "treasury",
    "corporate-it",
)

# Share of the fleet per business unit.
UNIT_SHARES: dict[str, float] = {
    "payments-core": 0.20,
    "retail-banking": 0.30,
    "lending": 0.20,
    "treasury": 0.10,
    "corporate-it": 0.20,
}

SLOW_UNIT = "payments-core"
SLOW_SEVERITY = "high"
SLOW_FACTOR = 2.0

# True time-to-fix laws, measured from first detection.
LAWS: dict[str, dict[str, float | str]] = {
    "critical": {"family": "weibull", "shape": 1.3, "median": 12.0},
    "high": {"family": "weibull", "shape": 1.1, "median": 28.0},
    "medium": {"family": "lognormal", "median": 60.0, "sigma": 0.8},
}
