import pandas as pd
import pytest

from helpers import make_dataset
from scangap.episodes import build_episodes

# Weekly scans on days 0..35: present, present, unauthenticated, absent, present, absent.
SPEC_ROWS = [
    (0, True, True),
    (7, True, True),
    (14, False, False),
    (21, True, False),
    (28, True, True),
    (35, True, False),
]


def test_spec_fixture_gives_one_episode_one_void_one_deferral():
    es = build_episodes(make_dataset(SPEC_ROWS), 90)
    assert len(es.episodes) == 1
    ep = es.episodes.iloc[0]
    assert (ep["L"], ep["R"]) == (28.0, 35.0)
    assert bool(ep["closed"]) and ep["regressions"] == 1
    assert len(es.voided) == 1
    assert es.voided.iloc[0]["days_to_return"] == 7
    assert len(es.deferred) == 1
    assert es.deferred.iloc[0]["unauthenticated_scans"] == 1


def test_reopen_zero_splits_the_regression_into_two_episodes():
    es = build_episodes(make_dataset(SPEC_ROWS), 0)
    assert len(es.episodes) == 2
    first, second = es.episodes.sort_values("first_detected").to_dict("records")
    assert (first["L"], first["R"]) == (7.0, 21.0)
    assert (second["L"], second["R"]) == (0.0, 7.0)
    assert second["first_detected"] == "2026-01-29"
    assert es.voided.empty


def test_return_after_the_reopen_window_starts_a_new_episode():
    rows = [
        (0, True, True),
        (7, True, False),
        (14, True, False),
        (100, True, True),
        (107, True, False),
    ]
    es = build_episodes(make_dataset(rows), 90)
    assert len(es.episodes) == 2
    assert es.voided.empty
    assert es.episodes["R"].tolist() == [7.0, 7.0]


def test_return_exactly_on_the_boundary_voids():
    rows = [(0, True, True), (7, True, False), (97, True, True), (104, True, False)]
    assert len(build_episodes(make_dataset(rows), 90).voided) == 1
    assert len(build_episodes(make_dataset(rows), 89).voided) == 0


def test_open_finding_is_right_censored_at_the_last_present_scan():
    rows = [(0, True, True), (7, True, True), (14, True, True)]
    ep = build_episodes(make_dataset(rows), 90).episodes.iloc[0]
    assert ep["L"] == 14.0 and ep["R"] == float("inf") and not ep["closed"]


def test_unauthenticated_tail_does_not_close_the_episode():
    rows = [(0, True, True), (7, True, True), (14, False, False), (21, False, False)]
    ep = build_episodes(make_dataset(rows), 90).episodes.iloc[0]
    assert not ep["closed"] and ep["L"] == 7.0


def test_closure_waits_for_first_authenticated_absence():
    rows = [(0, True, True), (7, False, False), (14, False, False), (21, True, False)]
    es = build_episodes(make_dataset(rows), 90)
    ep = es.episodes.iloc[0]
    assert (ep["L"], ep["R"]) == (0.0, 21.0)
    d = es.deferred.iloc[0]
    assert d["unauthenticated_scans"] == 2 and not d["voided"]


def test_finding_in_first_scan_is_prevalent_and_excluded_from_estimation():
    rows = [(0, True, True), (7, True, False)]
    es = build_episodes(make_dataset(rows), 90)
    assert bool(es.episodes.iloc[0]["prevalent"])
    assert es.estimation.empty


def test_finding_first_seen_by_the_first_authenticated_scan_is_prevalent():
    # The asset's first scan failed authentication, so the finding first reported at day 7 may be
    # old: it is prevalent, not a new incident.
    rows = [(0, False, False), (7, True, True), (14, True, False)]
    es = build_episodes(make_dataset(rows), 90)
    assert bool(es.episodes.iloc[0]["prevalent"])
    assert es.estimation.empty


def test_finding_appearing_after_the_first_authenticated_scan_is_not_prevalent():
    rows = [(0, False, False), (7, True, False), (14, True, True), (21, True, False)]
    es = build_episodes(make_dataset(rows), 90)
    assert not bool(es.episodes.iloc[0]["prevalent"])


def test_chain_of_regressions_continues_one_episode():
    rows = [
        (0, True, True),
        (7, True, True),
        (14, True, False),
        (21, True, True),
        (28, True, False),
        (35, True, True),
        (42, True, False),
    ]
    es = build_episodes(make_dataset(rows), 90)
    assert len(es.episodes) == 1
    assert es.episodes.iloc[0]["regressions"] == 2
    assert (es.episodes.iloc[0]["L"], es.episodes.iloc[0]["R"]) == (35.0, 42.0)
    assert len(es.voided) == 2


def test_missing_scan_rows_are_unknown_not_absent():
    # Day 14 has no scan row at all: the gap is simply wider.
    rows = [(0, True, True), (7, True, True), (21, True, False)]
    ep = build_episodes(make_dataset(rows), 90).episodes.iloc[0]
    assert (ep["L"], ep["R"]) == (7.0, 21.0)


def test_observation_from_unauthenticated_scan_is_rejected():
    ds = make_dataset([(0, True, True), (7, False, True)])
    with pytest.raises(ValueError, match="unauthenticated"):
        build_episodes(ds, 90)


def test_unknown_scan_id_and_negative_window_are_rejected():
    ds = make_dataset([(0, True, True)])
    ds.observations = pd.concat(
        [
            ds.observations,
            pd.DataFrame([{"scan_id": "S9", "vuln_id": "V2", "package": "p", "severity": "high"}]),
        ]
    )
    with pytest.raises(ValueError, match="not in scans"):
        build_episodes(ds, 90)
    with pytest.raises(ValueError):
        build_episodes(make_dataset([(0, True, True)]), -1)
