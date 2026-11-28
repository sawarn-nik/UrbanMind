"""
risk_model.py — Probabilistic route risk model (journal revision)
=================================================================

Replaces the heuristic additive route score with an explicit probabilistic
pipeline that the paper can describe exactly:

  1. Per-road posterior disruption probability (reliability-weighted Bayes)

        odds_post(r) = odds_prior(t) × Π_c LR_c

     where the product runs over *evidence clusters* c on road r (reports of
     the same incident — same event type on the same road within a time
     window — are collapsed to one cluster so they are not double-counted),
     and each report i contributes a reliability-weighted likelihood ratio

        LR_i = κ_i · LR(σ_i) + (1 − κ_i) · 1

     i.e. with probability κ_i the report is genuine and carries the
     severity-dependent likelihood ratio LR(σ); otherwise it is noise and
     carries no information (LR = 1).  Within a cluster the most informative
     report is used.  A low-confidence report can therefore never *lower* the
     probability below the prior (a flaw of the earlier κ·LR formulation).

     Optionally the posterior is blended with the HGNN road probability:
        π_final = (1 − w_hgnn) · π_post + w_hgnn · π_hgnn

  2. Route travel-time distribution

        T(P) = Σ_r t_r · (1 + δ · Z_r),   Z_r ~ Bernoulli(π_final(r))

     with t_r the free-flow time of the route's portion on road r and δ the
     relative delay of a disrupted road.  We report E[T], P95(T) and
     CVaR_α(T) (mean of the worst (1−α) tail), computed exactly when the
     route has few uncertain roads and by Monte Carlo otherwise.

  3. Route choice: argmin E[T] (risk-neutral) or argmin CVaR_α(T)
     (risk-averse), selected with RiskParams.objective.

Everything here is pure (no I/O, no globals), so it is used both by the live
API (SCORING_MODE=bayesian) and by the offline experiments (sensitivity
analysis, ablations) in app/experiments/.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field, asdict, replace
from typing import Iterable, Optional


# ── Parameters ───────────────────────────────────────────────────────────────

# Time-of-day prior P(Z_r = 1) — hand-specified Kolkata estimates carried over
# from fusion/bayesian_fusion.py.  These are *assumptions*; the sensitivity
# analysis scales them by RiskParams.prior_scale.
TIME_OF_DAY_PRIOR: dict[int, float] = {
    0: 0.02,  1: 0.02,  2: 0.01,  3: 0.01,
    4: 0.02,  5: 0.03,  6: 0.06,  7: 0.12,
    8: 0.18,  9: 0.20,  10: 0.15, 11: 0.12,
    12: 0.12, 13: 0.13, 14: 0.12, 15: 0.13,
    16: 0.15, 17: 0.20, 18: 0.22, 19: 0.18,
    20: 0.14, 21: 0.10, 22: 0.06, 23: 0.03,
}

# Free-flow urban speeds (km/h) by OSM highway class — assumptions for Kolkata,
# to be calibrated against TomTom Flow free-flow speeds (experiments/flow_*).
FREE_FLOW_KPH: dict[str, float] = {
    "motorway": 50, "motorway_link": 40, "trunk": 35, "trunk_link": 30,
    "primary": 28, "primary_link": 25, "secondary": 24, "secondary_link": 22,
    "tertiary": 20, "tertiary_link": 18, "unclassified": 16,
    "residential": 15, "living_street": 10, "service": 12,
}
DEFAULT_KPH = 18.0


@dataclass(frozen=True)
class RiskParams:
    """All tunable constants of the risk model in one place (for sensitivity)."""
    lr_high:     float = 8.0     # LR(σ = high)
    lr_medium:   float = 4.0     # LR(σ = medium)
    lr_low:      float = 2.0     # LR(σ = low)
    prior_scale: float = 1.0     # multiplies the time-of-day prior
    w_hgnn:      float = 0.30    # blend weight of HGNN road probability
    delta:       float = 0.60    # relative delay of a disrupted road
    alpha:       float = 0.90    # CVaR level
    objective:   str   = "cvar"  # "mean" | "cvar"
    weather_lr_max: float = 2.0  # LR of city-wide weather evidence at WSI = 10
    cluster_window_h: float = 6.0   # reports of same type+road within window → one cluster
    mc_samples:  int   = 4000
    exact_max_roads: int = 14    # exact enumeration up to 2^14 states
    seed:        int   = 7

    def lr(self, severity: str) -> float:
        return {"high": self.lr_high, "medium": self.lr_medium}.get(
            (severity or "low").lower(), self.lr_low)

    def as_dict(self) -> dict:
        return asdict(self)

    def with_(self, **kw) -> "RiskParams":
        return replace(self, **kw)


DEFAULT_PARAMS = RiskParams()


# ── 1. Posterior disruption probability ──────────────────────────────────────

def time_prior(hour: Optional[int], params: RiskParams = DEFAULT_PARAMS) -> float:
    h = 12 if hour is None else int(hour) % 24
    return min(0.95, max(1e-4, TIME_OF_DAY_PRIOR[h] * params.prior_scale))


def report_lr(severity: str, kappa: float, params: RiskParams = DEFAULT_PARAMS) -> float:
    """Reliability-weighted likelihood ratio of one report (always ≥ 1)."""
    k = min(1.0, max(0.0, float(kappa if kappa is not None else 0.5)))
    return k * params.lr(severity) + (1.0 - k)


def _cluster_key(ev: dict, params: RiskParams) -> tuple:
    """Reports of the same event type on the same road in the same time bucket."""
    t = ev.get("fetched_ts")  # epoch seconds, optional
    bucket = int(t // (params.cluster_window_h * 3600)) if t is not None else 0
    road = (ev.get("road_name") or ev.get("location") or "").lower().strip()
    return (ev.get("event_type") or "unknown", road, bucket)


def weather_lr(wsi: Optional[float], params: RiskParams = DEFAULT_PARAMS) -> float:
    """City-wide weather evidence: LR rises linearly from 1 (WSI=0) to weather_lr_max (WSI=10)."""
    if wsi is None:
        return 1.0
    w = min(10.0, max(0.0, float(wsi))) / 10.0
    return 1.0 + (params.weather_lr_max - 1.0) * w


def posterior(prior: float, reports: Iterable[dict],
              params: RiskParams = DEFAULT_PARAMS,
              hgnn_prob: Optional[float] = None,
              extra_lr: float = 1.0) -> float:
    """
    Posterior P(Z_r = 1 | reports) for one road.

    reports: dicts with keys severity, confidence (κ), event_type, road_name,
             optional fetched_ts.  Duplicate reports of one incident are
             collapsed by cluster (max LR within cluster).
    """
    prior = min(0.999, max(1e-4, prior))
    best: dict[tuple, float] = {}
    for ev in reports:
        key = _cluster_key(ev, params)
        lr = report_lr(ev.get("severity", "low"), ev.get("confidence", 0.5), params)
        best[key] = max(best.get(key, 1.0), lr)
    log_odds = (math.log(prior / (1 - prior)) + math.log(max(extra_lr, 1e-9))
                + sum(math.log(v) for v in best.values()))
    p = 1.0 / (1.0 + math.exp(-log_odds))
    if hgnn_prob is not None and params.w_hgnn > 0:
        p = (1 - params.w_hgnn) * p + params.w_hgnn * min(1.0, max(0.0, float(hgnn_prob)))
    return p


def match_reports_to_roads(road_names: list[str], events: list[dict]) -> dict[str, list[dict]]:
    """Road-name containment match (same rule as the original fusion module)."""
    out: dict[str, list[dict]] = {r: [] for r in road_names}
    for ev in events:
        ev_road = (ev.get("road_name") or ev.get("location") or "").lower()
        if not ev_road:
            continue
        for r in road_names:
            rl = r.lower()
            if len(rl) >= 4 and (rl in ev_road or ev_road in rl):
                out[r].append(ev)
    return out


def road_posteriors(road_names: list[str], events: list[dict], hour: Optional[int],
                    params: RiskParams = DEFAULT_PARAMS,
                    hgnn_probs: Optional[dict[str, float]] = None,
                    wsi: Optional[float] = None) -> dict[str, float]:
    matched = match_reports_to_roads(road_names, events)
    pr = time_prior(hour, params)
    wlr = weather_lr(wsi, params)
    hg = {k.lower(): v for k, v in (hgnn_probs or {}).items()}
    return {r: posterior(pr, matched[r], params, hg.get(r.lower()), wlr) for r in road_names}


# ── 2. Route travel-time distribution ────────────────────────────────────────

def road_times_from_graph(graph, nodes: list) -> dict[str, float]:
    """
    Free-flow minutes per named road along a node path (unnamed edges are
    accumulated under the key "": they carry the prior but match no report).
    """
    times: dict[str, float] = {}
    for u, v in zip(nodes[:-1], nodes[1:]):
        data = graph.get_edge_data(u, v)
        if not data:
            continue
        e = min(data.values(), key=lambda d: d.get("length", 1e9))
        hw = e.get("highway")
        hw = hw[0] if isinstance(hw, list) else hw
        kph = FREE_FLOW_KPH.get(hw or "", DEFAULT_KPH)
        minutes = (float(e.get("length", 0.0)) / 1000.0) / kph * 60.0
        name = e.get("name") or ""
        name = name[0] if isinstance(name, list) else name
        times[name] = times.get(name, 0.0) + minutes
    return times


@dataclass
class TravelTimeDist:
    mean: float
    p95: float
    cvar: float
    base: float
    alpha: float
    exact: bool
    contributions: dict = field(default_factory=dict)  # road → expected delay (min)


def _tail_stats(values: list[float], weights: list[float], alpha: float) -> tuple[float, float]:
    """P95 and CVaR_α of a discrete distribution."""
    pairs = sorted(zip(values, weights))
    # P95
    acc, p95 = 0.0, pairs[-1][0]
    for v, w in pairs:
        acc += w
        if acc >= 0.95:
            p95 = v
            break
    # CVaR_α: expectation of the worst (1 − α) probability mass
    tail_mass, tail_sum, need = 0.0, 0.0, 1.0 - alpha
    for v, w in reversed(pairs):
        take = min(w, need - tail_mass)
        if take <= 0:
            break
        tail_sum += take * v
        tail_mass += take
    cvar = tail_sum / tail_mass if tail_mass > 0 else pairs[-1][0]
    return p95, cvar


def travel_time_distribution(road_times: dict[str, float], probs: dict[str, float],
                             params: RiskParams = DEFAULT_PARAMS) -> TravelTimeDist:
    base = sum(road_times.values())
    uncertain = [(r, t, probs.get(r, 0.0)) for r, t in road_times.items()
                 if t > 0 and probs.get(r, 0.0) > 1e-6]
    contributions = {r: t * params.delta * p for r, t, p in uncertain}
    mean = base + sum(contributions.values())

    if not uncertain:
        return TravelTimeDist(mean, base, base, base, params.alpha, True, {})

    if len(uncertain) <= params.exact_max_roads:
        vals, wts = [], []
        for states in itertools.product((0, 1), repeat=len(uncertain)):
            w, extra = 1.0, 0.0
            for z, (_, t, p) in zip(states, uncertain):
                w *= p if z else (1 - p)
                extra += t * params.delta * z
            vals.append(base + extra)
            wts.append(w)
        p95, cvar = _tail_stats(vals, wts, params.alpha)
        return TravelTimeDist(mean, p95, cvar, base, params.alpha, True, contributions)

    rng = random.Random(params.seed)
    n = params.mc_samples
    vals = [base + sum(t * params.delta for _, t, p in uncertain if rng.random() < p)
            for _ in range(n)]
    p95, cvar = _tail_stats(vals, [1.0 / n] * n, params.alpha)
    return TravelTimeDist(mean, p95, cvar, base, params.alpha, False, contributions)


# ── 3. Route choice + faithful explanation ───────────────────────────────────

def route_objective(dist: TravelTimeDist, params: RiskParams = DEFAULT_PARAMS) -> float:
    return dist.cvar if params.objective == "cvar" else dist.mean


def evaluate_routes(routes: list[dict], events: list[dict], hour: Optional[int],
                    params: RiskParams = DEFAULT_PARAMS,
                    hgnn_probs_per_route: Optional[list[dict]] = None,
                    wsi: Optional[float] = None) -> list[dict]:
    """
    routes: dicts with "road_times" (road → free-flow minutes) and optional
            "extra_min" (e.g. metro wait).
    Returns one result dict per route (same order) with posteriors, the
    travel-time distribution and the objective value.
    """
    out = []
    for i, r in enumerate(routes):
        rt = r["road_times"]
        hg = hgnn_probs_per_route[i] if hgnn_probs_per_route else None
        # unnamed edges ("") get the prior (and weather) but can match no report
        probs = road_posteriors(list(rt.keys()), events, hour, params, hg, wsi)
        dist = travel_time_distribution(rt, probs, params)
        extra = float(r.get("extra_min", 0.0))
        out.append({
            "posteriors": probs,
            "dist": dist,
            "objective": route_objective(dist, params) + extra,
        })
    return out


def best_route_index(results: list[dict]) -> int:
    return min(range(len(results)), key=lambda i: results[i]["objective"]) if results else 0


def explain_choice(routes: list[dict], events: list[dict], hour: Optional[int],
                   params: RiskParams = DEFAULT_PARAMS, top_k: int = 3,
                   wsi: Optional[float] = None) -> dict:
    """
    Faithful-by-construction explanation of the route choice.

    * Attribution: expected delay of each road (t_r · δ · π_r) and, per event
      cluster, the drop in the chosen objective when that cluster is removed
      (leave-one-out).  These are computed from the same model that made the
      decision, so they cannot disagree with it.
    * Counterfactual: for each top event, whether removing it changes the
      recommended route ("decisive" evidence).
    """
    base = evaluate_routes(routes, events, hour, params, wsi=wsi)
    best = best_route_index(base)

    clusters: dict[tuple, list[int]] = {}
    for idx, ev in enumerate(events):
        clusters.setdefault(_cluster_key(ev, params), []).append(idx)

    items = []
    for key, idxs in clusters.items():
        drop = set(idxs)
        reduced = [e for j, e in enumerate(events) if j not in drop]
        res = evaluate_routes(routes, reduced, hour, params, wsi=wsi)
        new_best = best_route_index(res)
        delta_obj = [base[i]["objective"] - res[i]["objective"] for i in range(len(routes))]
        if max(abs(d) for d in delta_obj) < 1e-9:
            continue  # event touches no candidate route
        rep = events[idxs[0]]
        items.append({
            "event_type": key[0], "road": key[1],
            "severity": rep.get("severity"), "source": rep.get("source"),
            "reports": len(idxs),
            "objective_change_by_route": [round(d, 3) for d in delta_obj],
            "decisive": new_best != best,
            "best_without": new_best,
        })
    items.sort(key=lambda x: (not x["decisive"],
                              -max(abs(v) for v in x["objective_change_by_route"])))
    weather_decisive = None
    if wsi:
        res = evaluate_routes(routes, events, hour, params, wsi=None)
        weather_decisive = best_route_index(res) != best
    return {"best_route": best, "evidence": items[:top_k],
            "weather_decisive": weather_decisive,
            "road_expected_delay": base[best]["dist"].contributions}
