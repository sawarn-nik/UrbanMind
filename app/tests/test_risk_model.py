"""Unit tests for routing/risk_model.py  (run from app/:  python -m pytest tests -q)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from routing.risk_model import (
    RiskParams, posterior, report_lr, travel_time_distribution,
    evaluate_routes, best_route_index, explain_choice, time_prior,
    weather_lr, road_posteriors,
)

P = RiskParams()


def ev(sev="high", k=0.9, road="Strand Road", typ="road_closure", ts=None, src="tomtom"):
    return {"severity": sev, "confidence": k, "road_name": road,
            "event_type": typ, "fetched_ts": ts, "source": src}


def test_report_lr_never_below_one():
    for sev in ("low", "medium", "high"):
        for k in (0.0, 0.05, 0.5, 1.0):
            assert report_lr(sev, k, P) >= 1.0


def test_zero_confidence_report_leaves_prior_unchanged():
    assert posterior(0.1, [ev(k=0.0)], P.with_(w_hgnn=0)) == pytest.approx(0.1)


def test_posterior_monotone_in_severity_and_confidence():
    p = P.with_(w_hgnn=0)
    lo, med, hi = (posterior(0.1, [ev(sev=s)], p) for s in ("low", "medium", "high"))
    assert 0.1 < lo < med < hi < 1
    assert posterior(0.1, [ev(k=0.3)], p) < posterior(0.1, [ev(k=0.9)], p)


def test_duplicate_reports_same_cluster_not_double_counted():
    p = P.with_(w_hgnn=0)
    one = posterior(0.1, [ev(ts=0)], p)
    dup = posterior(0.1, [ev(ts=0), ev(ts=600, src="rss")], p)  # same incident
    assert dup == pytest.approx(one)


def test_independent_incidents_accumulate():
    p = P.with_(w_hgnn=0)
    one = posterior(0.1, [ev(typ="road_closure")], p)
    two = posterior(0.1, [ev(typ="road_closure"), ev(typ="waterlogging")], p)
    assert two > one


def test_exact_vs_monte_carlo_cvar_agree():
    times = {f"r{i}": 5.0 + i for i in range(10)}
    probs = {f"r{i}": 0.05 * (i + 1) for i in range(10)}
    exact = travel_time_distribution(times, probs, P)
    mc = travel_time_distribution(times, probs, P.with_(exact_max_roads=0, mc_samples=60000))
    assert exact.exact and not mc.exact
    assert mc.mean == pytest.approx(exact.mean)          # mean is analytic in both
    assert mc.cvar == pytest.approx(exact.cvar, rel=0.03)
    assert exact.base <= exact.mean <= exact.p95 <= exact.cvar + 1e-9


def test_no_risk_means_deterministic_time():
    d = travel_time_distribution({"a": 10.0, "": 2.0}, {}, P)
    assert d.mean == d.p95 == d.cvar == 12.0


def test_unnamed_edges_carry_prior_but_match_no_report():
    routes = [{"road_times": {"": 10.0}}]
    res = evaluate_routes(routes, [ev(road="")], hour=18, params=P.with_(w_hgnn=0))[0]
    assert res["posteriors"][""] == pytest.approx(time_prior(18, P))
    assert res["dist"].mean > 10.0


def test_risk_averse_switches_to_safer_route():
    # Route A: 20 min on Strand Road (closure reported). Route B: 24 min clear.
    routes = [{"road_times": {"Strand Road": 20.0}}, {"road_times": {"Bypass": 24.0}}]
    events = [ev(sev="high", k=0.95, road="Strand Road")]
    # hour=3 → prior 0.01, so the clear road is nearly certain
    clear = evaluate_routes(routes, [], hour=3, params=P)
    assert best_route_index(clear) == 0
    neutral = evaluate_routes(routes, events, hour=3, params=P.with_(objective="mean"))
    assert best_route_index(neutral) == 0      # E[T] still favours the shorter road
    averse = evaluate_routes(routes, events, hour=3, params=P.with_(objective="cvar"))
    assert best_route_index(averse) == 1       # CVaR avoids the tail risk


def test_explanation_is_faithful_counterfactual():
    routes = [{"road_times": {"Strand Road": 20.0}}, {"road_times": {"Bypass": 24.0}}]
    events = [ev(sev="high", k=0.95, road="Strand Road"),
              ev(sev="low", k=0.4, road="Unrelated Lane", typ="congestion")]
    exp = explain_choice(routes, events, hour=3, params=P)
    assert exp["best_route"] == 1
    top = exp["evidence"][0]
    assert top["road"] == "strand road" and top["decisive"] and top["best_without"] == 0
    # event on a road no candidate uses must not appear
    assert all(e["road"] != "unrelated lane" for e in exp["evidence"])


def test_prior_scale_bounds():
    assert 0 < time_prior(3, P.with_(prior_scale=0.01)) < time_prior(3, P)
    assert time_prior(18, P.with_(prior_scale=100)) <= 0.95


def test_weather_raises_all_roads_and_is_neutral_at_zero():
    p = P.with_(w_hgnn=0)
    assert weather_lr(0, p) == 1.0 and weather_lr(None, p) == 1.0
    assert weather_lr(10, p) == pytest.approx(p.weather_lr_max)
    dry = road_posteriors(["A", "B"], [], 12, p, wsi=0)
    wet = road_posteriors(["A", "B"], [], 12, p, wsi=8)
    assert all(wet[r] > dry[r] for r in ("A", "B"))
