"""
explanation_fidelity.py — RQ4: fidelity of the counterfactual explanations on
the replayed study decisions (same information sets as incident_replay.py).

For every (decision time, OD) with the CVaR objective:
  * explain_choice() lists every evidence cluster touching a candidate route and
    whether removing it changes the recommendation ("decisive");
  * check (a): removing ALL decisive clusters together changes the decision;
  * check (b): removing any single non-decisive cluster leaves it unchanged.
(b) is checked as agreement between explain_choice() and an independent re-computation;
(a) and (b) are expected to hold and are run
as correctness tests of the implementation.

Run from app/:
  python -m experiments.explanation_fidelity --db "$DATABASE_URL" --every 2
"""

from __future__ import annotations

import argparse
import os
from datetime import timedelta

import numpy as np
import pandas as pd

from experiments.common import (candidate_routes_cached, ensure_out, event_dict, od_list,
                                write_json)
from experiments.incident_replay import build_incidents, load_study

_CAND = None


def _init(cand):
    global _CAND
    _CAND = cand


def _one_tick(job):
    from routing.risk_model import (DEFAULT_PARAMS, _cluster_key, best_route_index,
                                    evaluate_routes, explain_choice)
    i, info, hour = job
    p = DEFAULT_PARAMS.with_(objective="cvar")
    rows = []
    for c in _CAND:
        rr = [{"road_times": r["road_times"]} for r in c["routes"]]
        ex = explain_choice(rr, info, hour, p, top_k=10_000)
        best = ex["best_route"]
        # independent re-computation over the full cluster keys (type, road, time bucket)
        clusters = {}
        for e in info:
            clusters.setdefault(_cluster_key(e, p), []).append(e)
        base = evaluate_routes(rr, info, hour, p)
        dec_keys, n_touch = [], 0
        for key in clusters:
            reduced = [x for x in info if _cluster_key(x, p) != key]
            res = evaluate_routes(rr, reduced, hour, p)
            if max(abs(base[j]["objective"] - res[j]["objective"]) for j in range(len(rr))) < 1e-9:
                continue
            n_touch += 1
            if best_route_index(res) != best:
                dec_keys.append(key)
        ok_a = None
        if dec_keys:
            reduced = [x for x in info if _cluster_key(x, p) not in set(dec_keys)]
            ok_a = best_route_index(evaluate_routes(rr, reduced, hour, p)) != best
        # (b) the explanation's decisive flags agree with the re-computation
        ok_b = (sorted((e["event_type"], e["road"]) for e in ex["evidence"] if e["decisive"])
                == sorted(k[:2] for k in dec_keys)) and len(ex["evidence"]) == n_touch
        rows.append({"tick": i, "od": c["od"]["name"], "n_info": len(info),
                     "n_clusters_on_routes": n_touch, "n_decisive": len(dec_keys),
                     "check_a": ok_a, "check_b": ok_b})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default=os.path.join("experiments", "out", "replay"))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--hours", default="6-23")
    ap.add_argument("--every", type=int, default=1, help="use every n-th decision time")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    out = ensure_out(a.out)
    st = load_study(a.db)
    inc, reported = build_incidents(st)
    ev = st["events"]
    ev_by_id = ev.set_index("id")
    news = ev[ev["source"] != "tomtom_traffic"].copy()
    news["end"] = news["fetched_at"] + pd.to_timedelta(news["impact_duration_mins"].fillna(60), unit="m")
    cand = candidate_routes_cached(out, od_list(), k=a.k)
    starts = st["runs"]["started_at"].reset_index(drop=True)
    h0, h1 = (int(x) for x in a.hours.split("-"))
    ist = lambda ts: (ts + timedelta(hours=5, minutes=30)).hour
    ticks = [i for i in range(len(starts)) if h0 <= ist(starts[i]) < h1][::a.every]

    jobs = []
    for i in ticks:
        r_t = starts[i]
        ids = [int(inc.at[j, "event_id"]) for j in reported.get(i, [])]
        nw = news[(news["fetched_at"] <= r_t) & (news["end"] > r_t)]
        info = [event_dict(ev_by_id.loc[e].to_dict() | {"id": e}) for e in ids]
        info += [event_dict(row) for _, row in nw.iterrows()]
        jobs.append((i, info, ist(r_t)))
    from multiprocessing import Pool
    rows = []
    with Pool(a.workers, initializer=_init, initargs=(cand,)) as pool:
        for n, part in enumerate(pool.imap_unordered(_one_tick, jobs), 1):
            rows.extend(part)
            print(f"   … {n}/{len(jobs)}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "fidelity_instances.csv"), index=False)
    has = d[d["n_decisive"] > 0]
    res = {"n_decisions": int(len(d)), "n_ticks": int(d["tick"].nunique()),
           "share_with_evidence_on_routes": float((d["n_clusters_on_routes"] > 0).mean()),
           "share_with_decisive": float((d["n_decisive"] > 0).mean()),
           "mean_clusters_on_routes": float(d["n_clusters_on_routes"].mean()),
           "mean_decisive_given_any": float(has["n_decisive"].mean()) if len(has) else 0.0,
           "check_a_pass": float(has["check_a"].astype(bool).mean()) if len(has) else None,
           "check_b_pass": float(d["check_b"].mean())}
    write_json(os.path.join(out, "fidelity_eval.json"), res)
    print(res)


if __name__ == "__main__":
    main()
