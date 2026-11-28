"""
flow_groundtruth.py — prospective end-to-end validation of route decisions
(Reviewer 1: "stronger quantitative validation of the full routing system").

Protocol
--------
Every --interval minutes, for every OD pair:
  1. take the k candidate routes (edge-penalty method, cached);
  2. score them with routing/risk_model using the DB events of the last
     --event-window-h hours, and record which route each method picks:
        UrbanMind-CVaR   argmin CVaR_α(T)
        UrbanMind-mean   argmin E[T]
        Shortest free-flow (context-free baseline)
  3. sample TomTom Flow Segment Data (currentSpeed, freeFlowSpeed, confidence,
     roadClosure) at points every ~--spacing-m metres along every candidate.
Realised travel time of a route at a tick = Σ segment length / speed measured
--lag-ticks ticks after the decision (default 1, i.e. while the trip would be
under way; falls back to the same tick).  Each decision is then compared with
the best route in hindsight.

Subcommands (run from app/):
  # unattended, resumable (state lives in --results); stop/restart any time
  nohup python -m experiments.flow_groundtruth collect --db sqlite:///traffic_events.db \\
        --results experiments/out/flow.db --interval 20 --duration 336 --max-calls 50000 &
  python -m experiments.flow_groundtruth evaluate --results experiments/out/flow.db --out experiments/out

TOMTOM_API_KEY must be set in the environment (or .env) for `collect`.
Outputs of `evaluate`: flow_eval.json, flow_eval_instances.csv, table_flow.tex, fig_flow.png
"""

from __future__ import annotations

import argparse
import math
import os
import sqlite3
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from experiments.common import (DEFAULT_DB, DEFAULT_OUT, bootstrap_ci, candidate_routes_cached,
                                ensure_out, event_dict, haversine_m, latex_table, load_events,
                                od_list, write_json, write_text)

FLOW_URL = ("https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
            "?point={lat},{lon}&unit=KMPH&key={key}")
METHODS = ["UrbanMind-CVaR", "UrbanMind-mean", "Shortest free-flow"]
CLOSED_KPH = 3.0     # speed assumed on a segment TomTom reports as closed

SCHEMA = """
CREATE TABLE IF NOT EXISTS ticks (tick INTEGER PRIMARY KEY, ts TEXT, n_events INTEGER);
CREATE TABLE IF NOT EXISTS decisions (
    tick INTEGER, od TEXT, route INTEGER, free_flow_min REAL, expected_min REAL, cvar_min REAL,
    pick_cvar INTEGER, pick_mean INTEGER, pick_freeflow INTEGER,
    PRIMARY KEY (tick, od, route));
CREATE TABLE IF NOT EXISTS flow (
    tick INTEGER, od TEXT, route INTEGER, point INTEGER, seg_len_m REAL,
    current_kph REAL, free_flow_kph REAL, confidence REAL, road_closure INTEGER, ts TEXT,
    PRIMARY KEY (tick, od, route, point));
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT);
"""


def open_results(path: str) -> sqlite3.Connection:
    ensure_out(os.path.dirname(os.path.abspath(path)))
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def _state(con, key, default=None):
    r = con.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
    return r[0] if r else default


def _set_state(con, key, value):
    con.execute("INSERT OR REPLACE INTO state VALUES (?, ?)", (key, str(value)))
    con.commit()


# ── Route sampling points ────────────────────────────────────────────────────

def sample_points(coords: list, spacing_m: float) -> list[tuple[float, float, float]]:
    """
    Points (lat, lon, seg_len_m) every ~spacing_m along the polyline; seg_len_m
    is the length of route represented by the point (sums to route length).
    """
    pts, acc, total = [], 0.0, 0.0
    last = coords[0]
    pts.append([last[0], last[1], 0.0])
    for c in coords[1:]:
        d = haversine_m(last[0], last[1], c[0], c[1])
        acc += d
        total += d
        if acc >= spacing_m:
            pts.append([c[0], c[1], 0.0])
            acc = 0.0
        last = c
    if acc > 0:                       # make sure the destination is sampled
        pts.append([last[0], last[1], 0.0])
    if len(pts) == 1:
        return [(pts[0][0], pts[0][1], total)]
    # each point represents half the distance to its neighbours
    cum = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + haversine_m(a[0], a[1], b[0], b[1]))
    scale = total / cum[-1] if cum[-1] > 0 else 1.0
    for i in range(len(pts)):
        left = (cum[i] - cum[i - 1]) / 2 if i > 0 else 0.0
        right = (cum[i + 1] - cum[i]) / 2 if i < len(pts) - 1 else 0.0
        pts[i][2] = (left + right) * scale
    return [tuple(p) for p in pts]


# ── Collection ───────────────────────────────────────────────────────────────

class Budget(Exception):
    pass


def fetch_flow(lat, lon, key, con, max_calls, session, cache):
    k = (round(lat, 4), round(lon, 4))
    if k in cache:
        return cache[k]
    used = int(_state(con, "calls", 0))
    if used >= max_calls:
        raise Budget()
    backoff = 2.0
    for _ in range(6):
        r = session.get(FLOW_URL.format(lat=lat, lon=lon, key=key), timeout=15)
        _set_state(con, "calls", used := used + 1)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(backoff)
            backoff *= 2
            continue
        if r.status_code != 200:
            cache[k] = None
            return None
        d = r.json().get("flowSegmentData", {})
        cache[k] = (d.get("currentSpeed"), d.get("freeFlowSpeed"), d.get("confidence"),
                    int(bool(d.get("roadClosure"))))
        return cache[k]
    cache[k] = None
    return None


def decide(routes: list[dict], events: list[dict], hour: int):
    from routing.risk_model import DEFAULT_PARAMS, evaluate_routes, best_route_index
    rr = [{"road_times": r["road_times"]} for r in routes]
    rc = evaluate_routes(rr, events, hour, DEFAULT_PARAMS.with_(objective="cvar"))
    rm = evaluate_routes(rr, events, hour, DEFAULT_PARAMS.with_(objective="mean"))
    ff = [sum(r["road_times"].values()) for r in routes]
    return rc, best_route_index(rc), best_route_index(rm), int(np.argmin(ff)), ff


def collect(a) -> None:
    import requests
    from dotenv import load_dotenv
    load_dotenv()
    key = os.getenv("TOMTOM_API_KEY", "")
    if not key:
        raise SystemExit("TOMTOM_API_KEY is not set")
    con = open_results(a.results)
    out = ensure_out(os.path.dirname(os.path.abspath(a.results)))
    cand = candidate_routes_cached(out, od_list(a.od), k=a.k)
    pts = {(c["od"]["name"], i): sample_points(r["coords"], a.spacing_m)
           for c in cand for i, r in enumerate(c["routes"])}
    started = _state(con, "started")
    if not started:
        started = datetime.now().isoformat()
        _set_state(con, "started", started)
    end = datetime.fromisoformat(started) + timedelta(hours=a.duration)
    session = requests.Session()
    print(f"[flow] {len(cand)} OD pairs, {sum(len(v) for v in pts.values())} points/tick, "
          f"until {end:%Y-%m-%d %H:%M}, calls used so far {_state(con, 'calls', 0)}")
    while datetime.now() < end:
        t0 = time.time()
        tick = int(_state(con, "next_tick", 0))
        now = datetime.now()
        df = load_events(a.db)
        recent = df[df["fetched_at"] >= pd.Timestamp(now - timedelta(hours=a.event_window_h))]
        events = [event_dict(r) for _, r in recent.iterrows()]
        con.execute("INSERT OR REPLACE INTO ticks VALUES (?, ?, ?)", (tick, now.isoformat(), len(events)))
        cache = {}
        try:
            for c in cand:
                od, routes = c["od"]["name"], c["routes"]
                rc, bc, bm, bf, ff = decide(routes, events, now.hour)
                for i in range(len(routes)):
                    d = rc[i]["dist"]
                    con.execute("INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?,?,?,?,?)",
                                (tick, od, i, ff[i], d.mean, d.cvar, int(i == bc), int(i == bm), int(i == bf)))
                for i in range(len(routes)):
                    for j, (lat, lon, seg) in enumerate(pts[(od, i)]):
                        f = fetch_flow(lat, lon, key, con, a.max_calls, session, cache)
                        if f is None:
                            continue
                        con.execute("INSERT OR REPLACE INTO flow VALUES (?,?,?,?,?,?,?,?,?,?)",
                                    (tick, od, i, j, seg, f[0], f[1], f[2], f[3], datetime.now().isoformat()))
                con.commit()
        except Budget:
            con.commit()
            print(f"[flow] call budget {a.max_calls} reached — stopping.")
            break
        _set_state(con, "next_tick", tick + 1)
        print(f"[flow] tick {tick} done ({len(events)} events, calls={_state(con, 'calls')}, "
              f"{time.time() - t0:.0f}s)")
        time.sleep(max(0.0, a.interval * 60 - (time.time() - t0)))


# ── Evaluation ───────────────────────────────────────────────────────────────

def realised_times(con, lag: int) -> pd.DataFrame:
    flow = pd.read_sql("SELECT * FROM flow", con)
    if flow.empty:
        return pd.DataFrame()
    spd = np.where(flow["road_closure"] == 1, CLOSED_KPH,
                   flow["current_kph"].where(flow["current_kph"] > 0, flow["free_flow_kph"]))
    flow["minutes"] = flow["seg_len_m"] / 1000.0 / np.clip(spd, 1.0, None) * 60.0
    rt = flow.groupby(["tick", "od", "route"])["minutes"].sum().rename("realised_min").reset_index()
    dec = pd.read_sql("SELECT * FROM decisions", con)
    # realised time of the decision taken at tick t = flow at tick t+lag (fallback t)
    rows = []
    rt_idx = rt.set_index(["tick", "od", "route"])["realised_min"]
    for (tick, od), g in dec.groupby(["tick", "od"]):
        times = {}
        for r in g["route"]:
            for t in (tick + lag, tick):
                if (t, od, r) in rt_idx.index:
                    times[r] = rt_idx[(t, od, r)]
                    break
        if len(times) < len(g):
            continue
        best = min(times.values())
        rec = {"tick": tick, "od": od, "best_hindsight_min": best}
        for m, col in zip(METHODS, ("pick_cvar", "pick_mean", "pick_freeflow")):
            r = int(g.loc[g[col] == 1, "route"].iloc[0])
            rec[f"{m}|route"] = r
            rec[f"{m}|realised_min"] = times[r]
        rows.append(rec)
    return pd.DataFrame(rows)


def evaluate(results: str, out: str, lag: int = 1, n_boot: int = 2000, seed: int = 0) -> dict:
    out = ensure_out(out)
    con = sqlite3.connect(results)
    inst = realised_times(con, lag)
    if inst.empty:
        raise SystemExit("No complete (tick, OD) instances with flow data yet.")
    inst.to_csv(os.path.join(out, "flow_eval_instances.csv"), index=False)
    rng = np.random.default_rng(seed)
    n = len(inst)
    best = inst["best_hindsight_min"].to_numpy()
    base = inst["Shortest free-flow|realised_min"].to_numpy()

    def cvar90(x):
        k = max(1, int(math.ceil(0.1 * len(x))))
        return float(np.sort(x)[-k:].mean())

    res = {"n_instances": n, "n_ticks": int(inst["tick"].nunique()), "n_od": int(inst["od"].nunique()),
           "lag_ticks": lag, "methods": {}}
    for m in METHODS:
        x = inst[f"{m}|realised_min"].to_numpy()
        regret = x - best
        boot = np.empty(n_boot)
        for i in range(n_boot):
            idx = rng.integers(0, n, n)
            boot[i] = (x[idx] - base[idx]).mean()
        res["methods"][m] = {
            "mean_min": float(x.mean()), "p95_min": float(np.percentile(x, 95)), "cvar90_min": cvar90(x),
            "mean_regret_min": float(regret.mean()),
            "on_time_rate": float((x <= 1.10 * best).mean()),
            "pick_best_rate": float((regret <= 1e-9).mean()),
            "diff_vs_freeflow_min": float((x - base).mean()),
            "diff_vs_freeflow_ci95": list(bootstrap_ci(boot)),
            "decision_differs_from_freeflow": float(
                (inst[f"{m}|route"] != inst["Shortest free-flow|route"]).mean()),
        }
    write_json(os.path.join(out, "flow_eval.json"), res)
    rows = []
    for m, r in res["methods"].items():
        ci = r["diff_vs_freeflow_ci95"]
        rows.append([m, f"{r['mean_min']:.1f}", f"{r['p95_min']:.1f}", f"{r['cvar90_min']:.1f}",
                     f"{r['mean_regret_min']:.2f}", f"{100 * r['on_time_rate']:.1f}",
                     "--" if m == "Shortest free-flow" else
                     f"{r['diff_vs_freeflow_min']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"])
    tex = latex_table(pd.DataFrame(rows, columns=[
        "Method", "Mean (min)", "P95 (min)", r"CVaR$_{0.9}$ (min)", "Regret (min)",
        r"Within 10\% of best (\%)", r"$\Delta$ vs free-flow [95\% CI]"]),
        "Realised travel times of recommended routes (TomTom flow ground truth).",
        "tab:flow", note=(f"{n} decisions ({res['n_ticks']} time steps $\\times$ {res['n_od']} OD pairs); "
                          f"realised time measured {lag} time step(s) after the decision. "
                          "Regret: realised time minus the best candidate in hindsight."),
        col_align="lcccccc", escape=False)
    write_text(os.path.join(out, "table_flow.tex"), tex)
    _figure(inst, os.path.join(out, "fig_flow.png"))
    return res


def _figure(inst: pd.DataFrame, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    for m, c in zip(METHODS, ("#E45756", "#4C78A8", "#9D9D9D")):
        reg = np.sort(inst[f"{m}|realised_min"] - inst["best_hindsight_min"])
        ax.plot(reg, np.linspace(0, 1, len(reg)), label=m, color=c, lw=1.8)
    ax.set_xlabel("Regret vs. best route in hindsight (min)")
    ax.set_ylabel("Cumulative share of decisions")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def make_synthetic_results(path: str, n_ticks: int = 30, n_od: int = 5, n_routes: int = 4,
                           seed: int = 0) -> str:
    """SYNTHETIC results DB for testing `evaluate` without network access."""
    rng = np.random.default_rng(seed)
    if os.path.exists(path):
        os.remove(path)
    con = open_results(path)
    for t in range(n_ticks):
        con.execute("INSERT INTO ticks VALUES (?,?,?)", (t, f"2026-07-01T{t % 24:02d}:00", 5))
        for o in range(n_od):
            od = f"od{o}"
            ff = rng.uniform(20, 40, n_routes)
            risk = rng.uniform(0, 0.5, n_routes)
            exp, cv = ff * (1 + 0.6 * risk), ff * (1 + 0.6 * np.minimum(1, risk * 2))
            for r in range(n_routes):
                con.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?)",
                            (t, od, r, ff[r], exp[r], cv[r], int(r == cv.argmin()),
                             int(r == exp.argmin()), int(r == ff.argmin())))
                disrupted = rng.random() < risk[r]
                for j in range(10):
                    fk = 30.0
                    ck = fk * (0.35 if disrupted else rng.uniform(0.7, 1.0))
                    con.execute("INSERT INTO flow VALUES (?,?,?,?,?,?,?,?,?,?)",
                                (t, od, r, j, ff[r] / 60 * fk * 1000 / 10, ck, fk, 0.9, 0, ""))
    con.commit()
    con.close()
    return path


def main():
    ap = argparse.ArgumentParser(description="Prospective TomTom-flow validation of route decisions")
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("collect")
    c.add_argument("--db", default=DEFAULT_DB)
    c.add_argument("--results", default=os.path.join(DEFAULT_OUT, "flow.db"))
    c.add_argument("--od", default=None)
    c.add_argument("--k", type=int, default=4)
    c.add_argument("--interval", type=float, default=20.0, help="minutes between ticks")
    c.add_argument("--duration", type=float, default=336.0, help="hours (336 = 2 weeks)")
    c.add_argument("--spacing-m", type=float, default=400.0)
    c.add_argument("--event-window-h", type=float, default=2.0)
    c.add_argument("--max-calls", type=int, default=50000)
    e = sp.add_parser("evaluate")
    e.add_argument("--results", default=os.path.join(DEFAULT_OUT, "flow.db"))
    e.add_argument("--lag-ticks", type=int, default=1)
    e.add_argument("--n-boot", type=int, default=2000)
    e.add_argument("--out", default=DEFAULT_OUT)
    y = sp.add_parser("synthetic", help="write a SYNTHETIC results DB (testing only)")
    y.add_argument("--results", default=os.path.join(DEFAULT_OUT, "flow_synthetic.db"))
    a = ap.parse_args()
    if a.cmd == "synthetic":
        print(f"[SYNTHETIC] {make_synthetic_results(a.results)}")
        return
    if a.cmd == "collect":
        collect(a)
    else:
        r = evaluate(a.results, a.out, a.lag_ticks, a.n_boot)
        print(f"{r['n_instances']} decisions ({r['n_ticks']} ticks × {r['n_od']} OD)")
        for m, v in r["methods"].items():
            print(f"  {m:20s} mean={v['mean_min']:.1f}  p95={v['p95_min']:.1f}  cvar90={v['cvar90_min']:.1f}  "
                  f"regret={v['mean_regret_min']:.2f}  on-time={100 * v['on_time_rate']:.1f}%  "
                  f"Δ vs ff={v['diff_vs_freeflow_min']:+.2f} {v['diff_vs_freeflow_ci95']}")


if __name__ == "__main__":
    main()
