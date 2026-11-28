"""
sensitivity.py — Reviewer 1: "how sensitive the final routing results are to
these parameter choices".

Measures how the *route decisions* of the probabilistic risk model
(routing/risk_model.py) change when its hand-set parameters are perturbed.

Scenarios = OD pairs (12 Kolkata landmark pairs by default, or --od CSV)
            × event snapshots from the DB (events grouped into --window-h
              buckets with ≥ --min-events events; hour = bucket midpoint).
Candidates = k routes per OD by the edge-penalty method of route_engine
             (penalty ×5 on used edges, weight=length), cached on disk.

Analyses
  (i)   one-at-a-time (OAT): each parameter × {0.5, 0.75, 1.25, 1.5}
        (alpha over {0.80, 0.85, 0.95}); metrics vs. the default parameters:
        decision-change rate, mean |ΔE[T]| of the chosen route (evaluated with
        the default model), mean Kendall τ of the route ranking.
  (ii)  global: Latin hypercube (N=--lhs) over ±50 % of every parameter;
        decision-change rate per sample, Spearman ρ and standardised
        regression coefficients (SRC) of each parameter.
  (iii) objectives: risk-averse (CVaR_α) vs risk-neutral (E[T]) vs the
        context-free baseline (shortest free-flow time).

Notes
  * w_hgnn is inert offline (no HGNN road probabilities are replayed) — it is
    reported for completeness and should show 0 change.
  * weather_lr_max only acts when a WSI is supplied (--wsi); the DB has no
    weather history, so by default it is inert too.
  * Posteriors and E[T] are computed exactly as in risk_model; CVaR uses
    Monte Carlo with common random numbers (same uniforms for every
    parameter setting), which removes sampling noise from the comparisons.
    --check verifies agreement with risk_model.evaluate_routes.

Usage (from app/):
  python -m experiments.sensitivity --db sqlite:///traffic_events.db --out experiments/out
Outputs: sensitivity_oat.csv, sensitivity_lhs.csv, sensitivity_lhs_indices.csv,
         sensitivity_objectives.csv, sensitivity.json, fig_tornado.png,
         table_sensitivity.tex
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from experiments.common import (DEFAULT_DB, DEFAULT_OUT, candidate_routes_cached, ensure_out,
                                event_dict, latex_table, load_events, od_list, write_json,
                                write_text)
from routing.risk_model import (DEFAULT_PARAMS, RiskParams, TIME_OF_DAY_PRIOR,
                                match_reports_to_roads)

PARAMS_OAT = ["lr_high", "lr_medium", "lr_low", "prior_scale", "w_hgnn", "delta",
              "weather_lr_max", "cluster_window_h", "alpha"]
SCALES = [0.5, 0.75, 1.25, 1.5]
ALPHAS = [0.80, 0.85, 0.95]
SEV = {"low": 0, "medium": 1, "high": 2}


# ── Scenario construction ────────────────────────────────────────────────────

def event_windows(df: pd.DataFrame, window_h: float, min_events: int, max_scen: int) -> list[dict]:
    d = df[df["fetched_at"].notna()].copy()
    secs = (d["fetched_at"] - pd.Timestamp("1970-01-01")).dt.total_seconds()  # unit-independent
    d["bucket"] = (secs // (window_h * 3600)).astype(int)
    out = []
    for b, g in d.groupby("bucket"):
        if len(g) < min_events:
            continue
        mid = pd.Timestamp((b + 0.5) * window_h * 3600, unit="s")
        out.append({"bucket": int(b), "hour": int(mid.hour), "start": str(mid),
                    "events": [event_dict(r) for _, r in g.iterrows()]})
    out.sort(key=lambda s: -len(s["events"]))
    return out[:max_scen]


@dataclass
class Scenario:
    """One (event window, OD) pair, pre-processed for vectorised evaluation."""
    name: str
    hour: int
    n_routes: int
    slot_route: np.ndarray     # (S,) route index of each road slot
    slot_time: np.ndarray      # (S,) free-flow minutes
    base: np.ndarray           # (R,) free-flow time per route
    rep_sev: np.ndarray        # (N,) severity idx of each report
    rep_kappa: np.ndarray      # (N,)
    rep_type: np.ndarray       # (N,) event-type id
    rep_road: np.ndarray       # (N,) report-road id (cluster key part)
    rep_ts: np.ndarray         # (N,) timestamp (nan → bucket 0)
    pair_slot: np.ndarray      # (M,) slot of each (slot, report) match
    pair_rep: np.ndarray       # (M,) report of each match
    U: np.ndarray              # (n_samples, S) common random numbers (float16)
    routes: list               # original route dicts (for --check)
    events: list


def build_scenarios(windows, cand, n_samples: int, seed: int = 0) -> list[Scenario]:
    rng = np.random.default_rng(seed)
    out = []
    for w in windows:
        evs = w["events"]
        types = {t: i for i, t in enumerate(sorted({e["event_type"] for e in evs}))}
        roads = {}
        rep_road = []
        for e in evs:
            k = (e.get("road_name") or e.get("location") or "").lower().strip()
            rep_road.append(roads.setdefault(k, len(roads)))
        rep_sev = np.array([SEV.get((e["severity"] or "low").lower(), 0) for e in evs])
        rep_kappa = np.array([min(1, max(0, e["confidence"] if e["confidence"] is not None else .5))
                              for e in evs], dtype=float)
        rep_type = np.array([types[e["event_type"]] for e in evs])
        rep_ts = np.array([e["fetched_ts"] if e["fetched_ts"] is not None else np.nan for e in evs])
        for c in cand:
            routes = c["routes"]
            if len(routes) < 2:
                continue
            slot_route, slot_time, pair_slot, pair_rep = [], [], [], []
            ev_index = {id(e): i for i, e in enumerate(evs)}
            for ri, r in enumerate(routes):
                names = list(r["road_times"].keys())
                matched = match_reports_to_roads(names, evs)
                for nm in names:
                    s = len(slot_route)
                    slot_route.append(ri)
                    slot_time.append(r["road_times"][nm])
                    for e in matched.get(nm, []):
                        pair_slot.append(s)
                        pair_rep.append(ev_index[id(e)])
            S = len(slot_route)
            sr = np.array(slot_route)
            st = np.array(slot_time, dtype=float)
            out.append(Scenario(
                name=f"{c['od']['name']} @ {w['start']}", hour=w["hour"], n_routes=len(routes),
                slot_route=sr, slot_time=st,
                base=np.bincount(sr, weights=st, minlength=len(routes)),
                rep_sev=rep_sev, rep_kappa=rep_kappa, rep_type=rep_type,
                rep_road=np.array(rep_road), rep_ts=rep_ts,
                pair_slot=np.array(pair_slot, dtype=int), pair_rep=np.array(pair_rep, dtype=int),
                U=rng.random((n_samples, S)).astype(np.float16),
                routes=routes, events=evs))
    return out


# ── Vectorised model (mirrors routing/risk_model.py) ─────────────────────────

def _prior(hour: int, p: RiskParams) -> float:
    pr = min(0.95, max(1e-4, TIME_OF_DAY_PRIOR[int(hour) % 24] * p.prior_scale))
    return min(0.999, max(1e-4, pr))


def _wlr(wsi, p: RiskParams) -> float:
    if wsi is None:
        return 1.0
    return 1.0 + (p.weather_lr_max - 1.0) * min(10.0, max(0.0, float(wsi))) / 10.0


def slot_probs(sc: Scenario, p: RiskParams, wsi=None) -> np.ndarray:
    S = len(sc.slot_time)
    logit = math.log(_prior(sc.hour, p) / (1 - _prior(sc.hour, p))) + math.log(_wlr(wsi, p))
    ls = np.full(S, logit)
    if len(sc.pair_slot):
        lr_tab = np.array([p.lr_low, p.lr_medium, p.lr_high])
        lr = sc.rep_kappa * lr_tab[sc.rep_sev] + (1 - sc.rep_kappa)
        bucket = np.where(np.isnan(sc.rep_ts), 0,
                          np.floor(np.nan_to_num(sc.rep_ts) / (p.cluster_window_h * 3600))).astype(np.int64)
        key = np.stack([sc.rep_type, sc.rep_road, bucket], axis=1)
        _, cl = np.unique(key, axis=0, return_inverse=True)
        cl = cl.ravel()
        # max LR per (slot, cluster) then sum of logs per slot
        pc = np.stack([sc.pair_slot, cl[sc.pair_rep]], axis=1)
        upc, inv = np.unique(pc, axis=0, return_inverse=True)
        mx = np.ones(len(upc))
        np.maximum.at(mx, inv.ravel(), lr[sc.pair_rep])
        np.add.at(ls, upc[:, 0], np.log(mx))
    prob = 1 / (1 + np.exp(-ls))
    # w_hgnn: no HGNN probabilities offline → no blend (inert)
    return prob


def evaluate(sc: Scenario, p: RiskParams, wsi=None) -> dict:
    prob = slot_probs(sc, p, wsi)
    R = sc.n_routes
    d = sc.slot_time * p.delta
    mean = sc.base + np.bincount(sc.slot_route, weights=d * prob, minlength=R)
    Z = (sc.U < prob.astype(np.float16)).astype(np.float32)          # (n, S)
    D = np.zeros((len(d), R), dtype=np.float32)
    D[np.arange(len(d)), sc.slot_route] = d
    T = sc.base[None, :] + Z @ D                                       # (n, R)
    n = T.shape[0]
    k = max(1, int(round((1 - p.alpha) * n)))
    cvar = np.sort(T, axis=0)[-k:].mean(axis=0)
    obj = cvar if p.objective == "cvar" else mean
    return {"mean": mean, "cvar": cvar, "objective": obj, "choice": int(np.argmin(obj))}


def kendall(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    c = dsc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
            if s > 0 or (a[i] == a[j] and b[i] == b[j]):
                c += 1
            elif s < 0:
                dsc += 1
    tot = n * (n - 1) / 2
    return (c - dsc) / tot if tot else 1.0


def compare(scen, base_res, p: RiskParams, wsi) -> dict:
    ch, det, tau = [], [], []
    for sc, b in zip(scen, base_res):
        r = evaluate(sc, p, wsi)
        ch.append(r["choice"] != b["choice"])
        det.append(abs(b["mean"][r["choice"]] - b["mean"][b["choice"]]))
        tau.append(kendall(r["objective"], b["objective"]))
    return {"decision_change_rate": float(np.mean(ch)), "mean_abs_dET_min": float(np.mean(det)),
            "mean_kendall_tau": float(np.mean(tau)), "_changed": np.array(ch)}


# ── Analyses ─────────────────────────────────────────────────────────────────

def oat(scen, base_res, p0: RiskParams, wsi) -> pd.DataFrame:
    rows = []
    for name in PARAMS_OAT:
        vals = ALPHAS if name == "alpha" else [getattr(p0, name) * s for s in SCALES]
        for v in vals:
            p = p0.with_(**{name: v})
            m = compare(scen, base_res, p, wsi)
            rows.append({"parameter": name, "default": getattr(p0, name), "value": v,
                         "scale": (v / getattr(p0, name)) if name != "alpha" else np.nan,
                         **{k: m[k] for k in m if not k.startswith("_")}})
    return pd.DataFrame(rows)


def lhs(scen, base_res, p0: RiskParams, wsi, n: int, seed: int):
    from scipy.stats import qmc, spearmanr
    names = [x for x in PARAMS_OAT if x != "alpha"] + ["alpha"]
    lo = np.array([getattr(p0, x) * 0.5 for x in names[:-1]] + [0.80])
    hi = np.array([getattr(p0, x) * 1.5 for x in names[:-1]] + [0.95])
    X = qmc.scale(qmc.LatinHypercube(d=len(names), seed=seed).random(n), lo, hi)
    rows = []
    for i in range(n):
        p = p0.with_(**{k: float(v) for k, v in zip(names, X[i])})
        m = compare(scen, base_res, p, wsi)
        # chosen-route E[T] under the default model
        et = np.mean([b["mean"][evaluate(sc, p, wsi)["choice"]] for sc, b in zip(scen, base_res)])
        rows.append({**dict(zip(names, X[i])), "decision_change_rate": m["decision_change_rate"],
                     "mean_kendall_tau": m["mean_kendall_tau"], "chosen_ET_default_model": et})
    df = pd.DataFrame(rows)
    idx = []
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    for target in ("decision_change_rate", "chosen_ET_default_model"):
        y = df[target].to_numpy()
        ys = (y - y.mean()) / (y.std() if y.std() > 0 else 1)
        src, *_ = np.linalg.lstsq(np.c_[np.ones(n), Z], ys, rcond=None)
        for j, nm in enumerate(names):
            rho = spearmanr(X[:, j], y).statistic if np.std(y) > 0 else np.nan
            idx.append({"target": target, "parameter": nm, "spearman_rho": float(rho),
                        "src": float(src[j + 1])})
    return df, pd.DataFrame(idx)


def objectives(scen, p0: RiskParams, wsi) -> pd.DataFrame:
    rows = []
    for sc in scen:
        rc = evaluate(sc, p0.with_(objective="cvar"), wsi)
        rm = evaluate(sc, p0.with_(objective="mean"), wsi)
        ff = int(np.argmin(sc.base))
        for meth, ch in (("UrbanMind-CVaR", rc["choice"]), ("UrbanMind-mean", rm["choice"]),
                         ("Shortest free-flow", ff)):
            rows.append({"scenario": sc.name, "method": meth, "choice": ch,
                         "free_flow_min": sc.base[ch], "expected_min": rc["mean"][ch],
                         "cvar_min": rc["cvar"][ch]})
    return pd.DataFrame(rows)


def check_against_reference(scen, p0: RiskParams, wsi, n_check: int = 5) -> float:
    """Max abs difference of E[T] between this vectorised model and risk_model."""
    from routing.risk_model import evaluate_routes
    worst = 0.0
    for sc in scen[:n_check]:
        ref = evaluate_routes([{"road_times": r["road_times"]} for r in sc.routes], sc.events,
                              sc.hour, p0.with_(w_hgnn=0.0), wsi=wsi)
        mine = evaluate(sc, p0, wsi)
        worst = max(worst, float(np.max(np.abs(np.array([x["dist"].mean for x in ref]) - mine["mean"]))))
    return worst


def tornado(oat_df: pd.DataFrame, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for name, g in oat_df.groupby("parameter"):
        if name == "alpha":
            lo = g[g.value == min(ALPHAS)].decision_change_rate.iloc[0]
            hi = g[g.value == max(ALPHAS)].decision_change_rate.iloc[0]
            lab = r"$\alpha$ (0.80 / 0.95)"
        else:
            lo = g[np.isclose(g.scale, 0.5)].decision_change_rate.iloc[0]
            hi = g[np.isclose(g.scale, 1.5)].decision_change_rate.iloc[0]
            lab = f"{name} (×0.5 / ×1.5)"
        rows.append((lab, lo, hi))
    rows.sort(key=lambda r: max(r[1], r[2]))
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(rows) + 1.0))
    y = np.arange(len(rows))
    ax.barh(y - 0.18, [100 * r[1] for r in rows], height=0.36, color="#4C78A8", label="low setting")
    ax.barh(y + 0.18, [100 * r[2] for r in rows], height=0.36, color="#F58518", label="high setting")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.set_xlabel("Route decisions changed vs. default parameters (%)")
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def to_latex(oat_df: pd.DataFrame, idx: pd.DataFrame, meta: dict) -> str:
    rows = []
    for name in PARAMS_OAT:
        g = oat_df[oat_df.parameter == name]
        if name == "alpha":
            lo, hi = g[g.value == min(ALPHAS)].iloc[0], g[g.value == max(ALPHAS)].iloc[0]
        else:
            lo, hi = g[np.isclose(g.scale, 0.5)].iloc[0], g[np.isclose(g.scale, 1.5)].iloc[0]
        s = idx[(idx.target == "decision_change_rate") & (idx.parameter == name)]
        rows.append([name.replace("_", r"\_"), f"{lo['default']:g}",
                     f"{100 * lo.decision_change_rate:.1f} / {100 * hi.decision_change_rate:.1f}",
                     f"{lo.mean_abs_dET_min:.2f} / {hi.mean_abs_dET_min:.2f}",
                     f"{lo.mean_kendall_tau:.2f} / {hi.mean_kendall_tau:.2f}",
                     f"{s.src.iloc[0]:+.2f}" if len(s) and not math.isnan(s.src.iloc[0]) else "--"])
    df = pd.DataFrame(rows, columns=["Parameter", "Default", r"Decisions changed (\%)",
                                     r"$|\Delta E[T]|$ (min)", r"Kendall $\tau$", "SRC"])
    note = (f"{meta['n_scenarios']} scenarios ({meta['n_windows']} event windows $\\times$ OD pairs). "
            r"Low / high setting: $\times 0.5$ / $\times 1.5$ ($\alpha$: 0.80 / 0.95). "
            f"SRC: standardised regression coefficient on the decision-change rate in a "
            f"{meta['n_lhs']}-sample Latin hypercube over $\\pm$50\\%. "
            r"$w_{\mathrm{hgnn}}$ is inert offline" +
            ("; weather\\_lr\\_max is inert without WSI." if meta["wsi"] is None else "."))
    return latex_table(df, "Sensitivity of route decisions to the risk-model parameters.",
                       "tab:sensitivity", note=note, col_align="lrcccc", escape=False)


def main():
    ap = argparse.ArgumentParser(description="Sensitivity of routing decisions to parameters")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--od", default=None, help="CSV with name,o_lat,o_lon,d_lat,d_lon")
    ap.add_argument("--n-od", type=int, default=0, help="use only the first N OD pairs (0=all)")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--window-h", type=float, default=3.0)
    ap.add_argument("--min-events", type=int, default=5)
    ap.add_argument("--max-scenarios", type=int, default=40, help="max event windows")
    ap.add_argument("--samples", type=int, default=1000, help="MC samples for CVaR")
    ap.add_argument("--lhs", type=int, default=500)
    ap.add_argument("--wsi", type=float, default=None)
    ap.add_argument("--objective", choices=["cvar", "mean"], default="cvar")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="verify E[T] against risk_model")
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    out = ensure_out(a.out)
    t0 = time.time()

    ods = od_list(a.od)
    if a.n_od:
        ods = ods[:a.n_od]
    cand = candidate_routes_cached(out, ods, k=a.k)
    print(f"[sensitivity] candidate routes ready for {len(cand)} OD pairs ({time.time() - t0:.0f}s)")
    windows = event_windows(load_events(a.db), a.window_h, a.min_events, a.max_scenarios)
    if not windows:
        raise SystemExit("No event windows with enough events; lower --min-events.")
    scen = build_scenarios(windows, cand, a.samples, a.seed)
    p0 = DEFAULT_PARAMS.with_(objective=a.objective)   # w_hgnn kept at default; inert offline
    print(f"[sensitivity] {len(windows)} windows × {len(cand)} OD → {len(scen)} scenarios")
    if a.check:
        err = check_against_reference(scen, p0, a.wsi)
        print(f"[sensitivity] max |E[T] − risk_model| = {err:.2e} min")
        if err > 1e-6:
            raise SystemExit("Vectorised model disagrees with routing/risk_model.py")

    base_res = [evaluate(sc, p0, a.wsi) for sc in scen]
    oat_df = oat(scen, base_res, p0, a.wsi)
    oat_df.to_csv(os.path.join(out, "sensitivity_oat.csv"), index=False)
    lhs_df, idx = lhs(scen, base_res, p0, a.wsi, a.lhs, a.seed)
    lhs_df.to_csv(os.path.join(out, "sensitivity_lhs.csv"), index=False)
    idx.to_csv(os.path.join(out, "sensitivity_lhs_indices.csv"), index=False)
    obj = objectives(scen, p0, a.wsi)
    obj.to_csv(os.path.join(out, "sensitivity_objectives.csv"), index=False)
    tornado(oat_df, os.path.join(out, "fig_tornado.png"))

    agg = obj.groupby("method")[["free_flow_min", "expected_min", "cvar_min"]].mean()
    piv = obj.pivot(index="scenario", columns="method", values="choice")
    meta = {"n_scenarios": len(scen), "n_windows": len(windows), "n_od": len(cand),
            "n_lhs": a.lhs, "wsi": a.wsi, "objective": a.objective, "samples": a.samples,
            "lhs_decision_change_rate": {"mean": float(lhs_df.decision_change_rate.mean()),
                                         "p95": float(lhs_df.decision_change_rate.quantile(.95)),
                                         "max": float(lhs_df.decision_change_rate.max())},
            "objective_agreement": {
                "cvar_vs_mean": float((piv["UrbanMind-CVaR"] == piv["UrbanMind-mean"]).mean()),
                "cvar_vs_freeflow": float((piv["UrbanMind-CVaR"] == piv["Shortest free-flow"]).mean())},
            "objective_means": agg.to_dict(orient="index"),
            "runtime_s": round(time.time() - t0, 1)}
    write_json(os.path.join(out, "sensitivity.json"), meta)
    write_text(os.path.join(out, "table_sensitivity.tex"), to_latex(oat_df, idx, meta))

    print("\nOne-at-a-time (decision-change rate at ×0.5 / ×1.5):")
    for name in PARAMS_OAT:
        g = oat_df[oat_df.parameter == name]
        print(f"  {name:18s} " + "  ".join(f"{v:g}:{100 * r:.1f}%" for v, r in
                                          zip(g.value, g.decision_change_rate)))
    print(f"LHS ±50%: decision-change rate mean {100 * meta['lhs_decision_change_rate']['mean']:.1f}%, "
          f"95th pct {100 * meta['lhs_decision_change_rate']['p95']:.1f}%")
    print(f"Choice agreement CVaR vs mean: {100 * meta['objective_agreement']['cvar_vs_mean']:.1f}%, "
          f"CVaR vs free-flow: {100 * meta['objective_agreement']['cvar_vs_freeflow']:.1f}%")
    print(agg.round(2).to_string())
    print(f"Outputs in {out}  ({meta['runtime_s']}s)")


if __name__ == "__main__":
    main()
