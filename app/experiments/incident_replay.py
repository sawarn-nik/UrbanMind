"""
incident_replay.py — retrospective end-to-end evaluation of route decisions on
the collected study data (RQ3, replay variant).

Why a replay
------------
The prospective flow study (flow_groundtruth.py) needs weeks of TomTom Flow
sampling.  This script instead replays the hourly collector runs that already
happened, using only what the collector stored:

  * collector_runs        — the decision times (one per hourly run);
  * seen_items            — for every TomTom incident, first_seen / last_seen /
                            n_seen, i.e. in which runs it was being reported;
  * traffic_events        — the stored event (severity, κ, road, coordinates,
                            TomTom-reported delay in raw_text);
  * weather_observations  — city WSI per run.

Protocol (per run r_i and OD pair)
----------------------------------
1. Information set at r_i: TomTom incidents reported in run r_i, plus
   non-TomTom events whose fetched_at ≤ r_i < fetched_at + impact duration.
   Nothing observed after r_i is used.
2. Each method picks one of the k candidate routes:
     Shortest            argmin free-flow time
     UrbanMind-H         deployed heuristic (api._score_route + _pick_best_route
                         composite, SCORING_MODE=heuristic)
     UrbanMind-P (mean)  routing.risk_model, objective E[T]
     UrbanMind-P (CVaR)  routing.risk_model, objective CVaR_0.9[T]
3. Realised time of every candidate route = free-flow time + Σ TomTom-reported
   delay of the incidents reported in run r_{i+lag} whose position lies within
   --buffer-m of the route; a reported road closure on the route adds
   --closure-min.  Matching is geometric (independent of the road-name matching
   the methods use) and the delay is TomTom's own estimate, not the methods'
   severity-based priors; but incidents that persist from r_i to r_{i+lag} are
   seen by both sides (state this as a limitation).

Sightings between first_seen and last_seen are inferred: an incident is taken
as reported in every run of [first_seen, last_seen] if n_seen equals the number
of runs in that interval, otherwise only in its first and last run.

Run from app/:
  python -m experiments.incident_replay --db "$DATABASE_URL" --out experiments/out/replay
Outputs: replay_eval.json, replay_instances.csv, table_replay.tex, fig_replay.png
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import re
import time
from datetime import timedelta

import numpy as np
import pandas as pd

from experiments.common import (bootstrap_ci, candidate_routes_cached, ensure_out, event_dict,
                                latex_table, load_graph, od_list, write_json, write_text)

METHODS = ["Shortest (free-flow)", "UrbanMind-H (heuristic)", "UrbanMind-P (mean)",
           "UrbanMind-P (CVaR)"]
_DELAY_RE = re.compile(r"Delay:\s*~?\s*(\d+)\s*minute", re.I)
_LL_RE = re.compile(r"query=(-?\d+\.\d+),(-?\d+\.\d+)")


# ── data ─────────────────────────────────────────────────────────────────────

def load_study(db_url: str) -> dict:
    from sqlalchemy import create_engine
    eng = create_engine(db_url)
    runs = pd.read_sql("SELECT id, started_at, finished_at FROM collector_runs ORDER BY started_at", eng)
    seen = pd.read_sql("SELECT key, title, url, first_seen, last_seen, n_seen FROM seen_items "
                       "WHERE source = 'tomtom_traffic' AND outcome = 'event'", eng)
    ev = pd.read_sql("SELECT * FROM traffic_events", eng)
    try:
        wx = pd.read_sql("SELECT observed_at, wsi FROM weather_observations ORDER BY observed_at", eng)
    except Exception:
        wx = pd.DataFrame(columns=["observed_at", "wsi"])
    for df, cols in ((runs, ["started_at", "finished_at"]), (seen, ["first_seen", "last_seen"]),
                     (wx, ["observed_at"])):
        for c in cols:
            df[c] = pd.to_datetime(df[c], utc=True, errors="coerce").dt.tz_localize(None)
    ev["fetched_at"] = pd.to_datetime(ev["fetched_at"], errors="coerce")
    return {"runs": runs, "seen": seen, "events": ev, "wx": wx}


def run_index(times: pd.Series, run_starts: np.ndarray, tol_min: float = 40.0) -> np.ndarray:
    """Index of the run each timestamp belongs to (last start ≤ t within tol), else -1."""
    t = times.to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(run_starts, t, side="right") - 1
    ok = (idx >= 0)
    gap = np.full(len(t), np.inf)
    gap[ok] = (t[ok] - run_starts[idx[ok]]) / np.timedelta64(1, "m")
    idx[~ok | (gap > tol_min)] = -1
    return idx


def build_incidents(st: dict) -> tuple[pd.DataFrame, dict[int, list[int]]]:
    """TomTom incidents with coordinates, delay, event row, and the runs they were reported in."""
    runs, seen, ev = st["runs"], st["seen"].copy(), st["events"]
    starts = runs["started_at"].to_numpy(dtype="datetime64[ns]")
    ll = seen["url"].fillna("").str.extract(_LL_RE).astype(float)
    seen["lat"], seen["lon"] = ll[0], ll[1]
    seen = seen.dropna(subset=["lat", "lon"])
    seen["r_first"] = run_index(seen["first_seen"], starts)
    seen["r_last"] = run_index(seen["last_seen"], starts)
    seen = seen[(seen["r_first"] >= 0) & (seen["r_last"] >= 0)]

    tt = ev[ev["source"] == "tomtom_traffic"].copy()
    tt["k"] = list(zip(tt["lat"].round(4), tt["lon"].round(4)))
    seen["k"] = list(zip(seen["lat"].round(4), seen["lon"].round(4)))
    # one stored event per incident: same position, raw_text starts with the title,
    # fetched_at closest to first_seen
    by_k = {k: g for k, g in tt.groupby("k")}
    rows = []
    for s in seen.itertuples():
        g = by_k.get(s.k)
        if g is None:
            continue
        g2 = g[g["raw_text"].str.startswith(s.title or "\x00")]
        g2 = g2 if len(g2) else g
        j = (g2["fetched_at"] - s.first_seen).abs().idxmin()
        e = g2.loc[j]
        m = _DELAY_RE.search(e["raw_text"] or "")
        rows.append({"key": s.key, "event_id": int(e["id"]), "lat": s.lat, "lon": s.lon,
                     "r_first": int(s.r_first), "r_last": int(s.r_last), "n_seen": int(s.n_seen),
                     "delay_min": float(m.group(1)) if m else 0.0,
                     "closure": e["event_type"] == "road_closure"})
    inc = pd.DataFrame(rows)
    reported: dict[int, list[int]] = {}
    for r in inc.itertuples():
        span = r.r_last - r.r_first + 1
        rr = range(r.r_first, r.r_last + 1) if r.n_seen >= span else {r.r_first, r.r_last}
        for k in rr:
            reported.setdefault(k, []).append(r.Index)
    return inc, reported


# ── geometry ─────────────────────────────────────────────────────────────────

def dist_to_polyline_m(lat: np.ndarray, lon: np.ndarray, coords: list) -> np.ndarray:
    """Min distance (m) of each point to the polyline (equirectangular, fine at city scale)."""
    c = np.asarray(coords, dtype=float)
    lat0 = math.radians(float(c[:, 0].mean()))
    kx, ky = 111320.0 * math.cos(lat0), 110540.0
    ax, ay = c[:-1, 1] * kx, c[:-1, 0] * ky
    bx, by = c[1:, 1] * kx, c[1:, 0] * ky
    px, py = (np.asarray(lon) * kx)[:, None], (np.asarray(lat) * ky)[:, None]
    dx, dy = bx - ax, by - ay
    l2 = np.where(dx * dx + dy * dy > 0, dx * dx + dy * dy, 1.0)
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / l2, 0.0, 1.0)
    qx, qy = ax + t * dx, ay + t * dy
    return np.sqrt((px - qx) ** 2 + (py - qy) ** 2).min(axis=1)


# ── methods ──────────────────────────────────────────────────────────────────

def heuristic_pick(routes: list[dict], events: list[dict]) -> int:
    """Deployed heuristic: api._score_route, then api._pick_best_route composite."""
    import api
    cascade: dict = {}
    scored = []
    for r in routes:
        rd = {"road_names": r["road_names"], "coords": r["coords"], "node_ids": r["nodes"],
              "travel_time_min": r["api_time_min"]}
        scored.append(api._score_route(rd, copy.deepcopy(events), None, cascade))
    return api._pick_best_route(scored)


def replay(st: dict, out: str, k: int, lag: int, buffer_m: float, closure_min: float,
           hours: tuple[int, int], max_ticks: int | None, od_csv: str | None) -> pd.DataFrame:
    from routing.risk_model import DEFAULT_PARAMS, best_route_index, evaluate_routes
    from scoring.congestion_score import compute_weighted_score

    runs, ev, wx = st["runs"], st["events"], st["wx"]
    inc, reported = build_incidents(st)
    print(f"[replay] {len(runs)} runs, {len(inc)} TomTom incidents linked to events")
    ev_by_id = ev.set_index("id")
    news = ev[ev["source"] != "tomtom_traffic"].copy()
    news["end"] = news["fetched_at"] + pd.to_timedelta(news["impact_duration_mins"].fillna(60), unit="m")

    graph = load_graph()
    cand = candidate_routes_cached(out, od_list(od_csv), k=k)
    for c in cand:
        for r in c["routes"]:
            r["road_names"] = [n for n in r["road_times"] if n]
            length_m = sum(graph.get_edge_data(u, v, 0).get("length", 0.0)
                           for u, v in zip(r["nodes"][:-1], r["nodes"][1:]))
            r["api_time_min"] = round((length_m / 1000 / 30) * 60)       # as in route_engine
            r["ff_min"] = float(sum(r["road_times"].values()))
    print(f"[replay] {len(cand)} OD pairs, {sum(len(c['routes']) for c in cand)} candidate routes")

    starts = runs["started_at"].reset_index(drop=True)
    wx_t = wx["observed_at"].to_numpy(dtype="datetime64[ns]")
    rows, t0 = [], time.time()
    ticks = list(range(len(starts) - lag))
    ist_hour = lambda ts: (ts + timedelta(hours=5, minutes=30)).hour
    ticks = [i for i in ticks if hours[0] <= ist_hour(starts[i]) < hours[1]
             and (starts[i + lag] - starts[i]) <= timedelta(minutes=90 * lag)]
    if max_ticks:
        ticks = ticks[:max_ticks]
    print(f"[replay] {len(ticks)} decision times ({hours[0]}–{hours[1]} h IST, lag {lag})")

    for n, i in enumerate(ticks, 1):
        r_t = starts[i]
        # information set at r_i
        ids = [int(inc.at[j, "event_id"]) for j in reported.get(i, [])]
        nw = news[(news["fetched_at"] <= r_t) & (news["end"] > r_t)]
        info = [event_dict(ev_by_id.loc[e].to_dict() | {"id": e}) for e in ids]
        info += [event_dict(row) for _, row in nw.iterrows()]
        for e in info:
            e["weighted_score"] = compute_weighted_score(e["severity"], e["confidence"])
        wsi = None
        if len(wx_t):
            j = int(np.argmin(np.abs(wx_t - np.datetime64(r_t))))
            if abs((wx_t[j] - np.datetime64(r_t)) / np.timedelta64(1, "m")) <= 90:
                wsi = float(wx["wsi"].iloc[j]) if pd.notna(wx["wsi"].iloc[j]) else None
        hour = ist_hour(r_t)
        # ground truth at r_{i+lag}
        later = inc.loc[reported.get(i + lag, [])]
        for c in cand:
            routes = c["routes"]
            rr = [{"road_times": r["road_times"]} for r in routes]
            rc = evaluate_routes(rr, info, hour, DEFAULT_PARAMS.with_(objective="cvar"), wsi=wsi)
            rm = evaluate_routes(rr, info, hour, DEFAULT_PARAMS.with_(objective="mean"), wsi=wsi)
            picks = {
                METHODS[0]: int(np.argmin([r["ff_min"] for r in routes])),
                METHODS[1]: heuristic_pick(routes, info),
                METHODS[2]: best_route_index(rm),
                METHODS[3]: best_route_index(rc),
            }
            realised, n_hit = [], []
            for r in routes:
                if len(later):
                    d = dist_to_polyline_m(later["lat"].to_numpy(), later["lon"].to_numpy(), r["coords"])
                    hit = later[d <= buffer_m]
                else:
                    hit = later
                extra = hit["delay_min"].sum() + closure_min * hit["closure"].sum()
                realised.append(r["ff_min"] + float(extra))
                n_hit.append(len(hit))
            best = min(realised)
            row = {"tick": i, "ts": r_t, "od": c["od"]["name"], "n_info": len(info), "wsi": wsi,
                   "best_hindsight_min": best, "any_incident": int(max(n_hit) > 0),
                   "routes_differ": int(max(realised) - best > 1e-9)}
            for m, p in picks.items():
                row[f"{m}|route"] = p
                row[f"{m}|realised_min"] = realised[p]
            rows.append(row)
        if n % 10 == 0:
            print(f"   … {n}/{len(ticks)} ticks ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows)


# ── evaluation ───────────────────────────────────────────────────────────────

def _cvar90(x):
    k = max(1, int(math.ceil(0.1 * len(x))))
    return float(np.sort(x)[-k:].mean())


def summarise(inst: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(inst)
    best = inst["best_hindsight_min"].to_numpy()
    base = inst[f"{METHODS[0]}|realised_min"].to_numpy()
    res = {"n_instances": n, "n_ticks": int(inst["tick"].nunique()),
           "n_od": int(inst["od"].nunique()), "methods": {}}
    for m in METHODS:
        x = inst[f"{m}|realised_min"].to_numpy()
        regret = x - best
        boot = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            boot[b] = (x[idx] - base[idx]).mean()
        res["methods"][m] = {
            "mean_min": float(x.mean()), "p95_min": float(np.percentile(x, 95)),
            "cvar90_min": _cvar90(x), "mean_regret_min": float(regret.mean()),
            "on_time_rate": float((x <= 1.10 * best).mean()),
            "pick_best_rate": float((regret <= 1e-9).mean()),
            "diff_vs_shortest_min": float((x - base).mean()),
            "diff_vs_shortest_ci95": list(bootstrap_ci(boot)),
            "decision_differs_from_shortest": float(
                (inst[f"{m}|route"] != inst[f"{METHODS[0]}|route"]).mean()),
        }
    return res


def table(res: dict, caption: str, label: str, note: str) -> str:
    rows = []
    for m, r in res["methods"].items():
        ci = r["diff_vs_shortest_ci95"]
        rows.append([m, f"{r['mean_min']:.1f}", f"{r['p95_min']:.1f}", f"{r['cvar90_min']:.1f}",
                     f"{r['mean_regret_min']:.2f}", f"{100 * r['on_time_rate']:.1f}",
                     "--" if m == METHODS[0] else
                     f"{r['diff_vs_shortest_min']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"])
    return latex_table(pd.DataFrame(rows, columns=[
        "Method", "Mean (min)", "P95 (min)", r"CVaR$_{0.9}$ (min)", "Regret (min)",
        r"On-time (\%)", r"$\Delta$ vs Shortest [95\% CI]"]),
        caption, label, note=note, col_align="lcccccc", escape=False)


def _figure(inst: pd.DataFrame, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    for m in METHODS:
        r = np.sort(inst[f"{m}|realised_min"].to_numpy() - inst["best_hindsight_min"].to_numpy())
        ax.plot(r, np.arange(1, len(r) + 1) / len(r), label=m)
    ax.set_xlabel("Regret (min)")
    ax.set_ylabel("Cumulative share of decisions")
    ax.set_xlim(left=0)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default=os.path.join("experiments", "out", "replay"))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--lag", type=int, default=1, help="runs between decision and ground truth")
    ap.add_argument("--buffer-m", type=float, default=60.0)
    ap.add_argument("--closure-min", type=float, default=10.0)
    ap.add_argument("--hours", default="6-23", help="IST hours of day to replay, e.g. 6-23")
    ap.add_argument("--max-ticks", type=int, default=None)
    ap.add_argument("--od", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    os.environ.setdefault("SCORING_MODE", "heuristic")
    out = ensure_out(a.out)
    h0, h1 = (int(x) for x in a.hours.split("-"))
    st = load_study(a.db)
    inst = replay(st, out, a.k, a.lag, a.buffer_m, a.closure_min, (h0, h1), a.max_ticks, a.od)
    inst.to_csv(os.path.join(out, "replay_instances.csv"), index=False)
    res = {"settings": {"k": a.k, "lag": a.lag, "buffer_m": a.buffer_m,
                        "closure_min": a.closure_min, "hours_ist": a.hours},
           "period": [str(inst["ts"].min()), str(inst["ts"].max())],
           "all": summarise(inst, a.n_boot)}
    dis = inst[inst["any_incident"] == 1]
    if len(dis) >= 10:
        res["disrupted"] = summarise(dis, a.n_boot)
    write_json(os.path.join(out, "replay_eval.json"), res)
    note = (f"{res['all']['n_instances']} decisions ({res['all']['n_ticks']} hourly runs "
            f"$\\times$ {res['all']['n_od']} OD pairs), {res['period'][0][:10]} to "
            f"{res['period'][1][:10]}. Realised time: free-flow time plus TomTom-reported "
            f"delays of incidents within {a.buffer_m:.0f}~m of the route in the next run "
            f"({a.lag}~h later); closures add {a.closure_min:.0f}~min.")
    tex = table(res["all"], "Realised travel time of the chosen routes, replayed on the study "
                "data (all decisions).", "tab:e2e", note)
    if "disrupted" in res:
        tex += "\n" + table(res["disrupted"], "As Table~\\ref{tab:e2e}, decisions with at least "
                            "one reported incident on a candidate route.", "tab:e2e-disrupted",
                            f"{res['disrupted']['n_instances']} decisions.")
    write_text(os.path.join(out, "table_replay.tex"), tex)
    _figure(inst, os.path.join(out, "fig_replay.png"))
    for part in ("all", "disrupted"):
        if part in res:
            print(f"\n[{part}] n={res[part]['n_instances']}")
            for m, r in res[part]["methods"].items():
                print(f"  {m:26} mean {r['mean_min']:6.2f}  p95 {r['p95_min']:6.2f}  "
                      f"regret {r['mean_regret_min']:5.2f}  on-time {100 * r['on_time_rate']:5.1f}%  "
                      f"Δ {r['diff_vs_shortest_min']:+.2f}  differs {100 * r['decision_differs_from_shortest']:.0f}%")


if __name__ == "__main__":
    main()
