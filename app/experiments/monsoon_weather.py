"""
monsoon_weather.py — effect of weather evidence on route decisions, monsoon
pilot dataset (RQ3, weather analysis).

Hourly rainfall and wind for Kolkata are taken retrospectively from the
Open-Meteo historical weather archive (ERA5-based reanalysis; free, no key),
converted to the WSI of weather/weather_risk.py (×10, paper scale; visibility
is not in the archive and is set to 10 km, so WSI here is rain+wind only).

For every event window of the pilot DB (same windows as sensitivity.py) and
every OD pair, routes are evaluated with routing/risk_model twice — without
weather evidence and with the window's maximum hourly WSI — and we report, for
rainy and dry windows separately: decision-change rate, change in E[T] and in
CVaR_0.9[T] of the chosen route.

Run from app/:
  python -m experiments.monsoon_weather --db "sqlite:////Volumes/.../traffic_events.db" \
         --out experiments/out/monsoon
Outputs: monsoon_eval.json, monsoon_instances.csv, rainfall_hourly.csv, table_monsoon.tex
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request

import numpy as np
import pandas as pd

from experiments.common import (candidate_routes_cached, ensure_out, event_dict, latex_table,
                                load_events, od_list, write_json, write_text)
from experiments.sensitivity import event_windows

ARCHIVE = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
           "&start_date={start}&end_date={end}&hourly=precipitation,wind_speed_10m"
           "&wind_speed_unit=ms&timezone=UTC")
KOLKATA = (22.5726, 88.3639)


def rainfall(start: str, end: str, cache: str) -> pd.DataFrame:
    if not os.path.exists(cache):
        url = ARCHIVE.format(lat=KOLKATA[0], lon=KOLKATA[1], start=start, end=end)
        with urllib.request.urlopen(url, timeout=60) as r:
            h = json.load(r)["hourly"]
        pd.DataFrame({"time": h["time"], "rain_mm": h["precipitation"],
                      "wind_ms": h["wind_speed_10m"]}).to_csv(cache, index=False)
    df = pd.read_csv(cache, parse_dates=["time"])
    from weather.weather_risk import compute_weather_risk
    df["wsi"] = [10.0 * compute_weather_risk({"rain_1h": r or 0.0, "wind_speed": w or 0.0,
                                              "visibility": 10000})["wsi"]
                 for r, w in zip(df["rain_mm"], df["wind_ms"])]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default=os.path.join("experiments", "out", "monsoon"))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--window-h", type=float, default=3.0)
    ap.add_argument("--min-events", type=int, default=5)
    ap.add_argument("--rain-mm", type=float, default=1.0, help="rainy window: max hourly rain ≥ this")
    a = ap.parse_args()
    from routing.risk_model import DEFAULT_PARAMS, best_route_index, evaluate_routes

    out = ensure_out(a.out)
    df = load_events(a.db)
    start, end = df["fetched_at"].min().date(), df["fetched_at"].max().date()
    wx = rainfall(str(start), str(end), os.path.join(out, "rainfall_hourly.csv"))
    windows = event_windows(df, a.window_h, a.min_events, 10_000)
    cand = candidate_routes_cached(ensure_out(os.path.join("experiments", "out")), od_list(), k=a.k)
    print(f"[monsoon] {len(windows)} event windows × {len(cand)} OD pairs; rainfall {start}..{end}")

    rows = []
    for w in windows:
        t0 = pd.Timestamp(w["start"]) - pd.Timedelta(hours=a.window_h / 2)
        t1 = t0 + pd.Timedelta(hours=a.window_h)
        h = wx[(wx["time"] >= t0.floor("h")) & (wx["time"] < t1)]
        if h.empty:
            continue
        rain, wsi = float(h["rain_mm"].max()), float(h["wsi"].max())
        evs = w["events"]
        hour = (pd.Timestamp(w["start"]) + pd.Timedelta(hours=5.5)).hour
        for c in cand:
            rr = [{"road_times": r["road_times"]} for r in c["routes"]]
            for obj in ("cvar", "mean"):
                p = DEFAULT_PARAMS.with_(objective=obj)
                r0 = evaluate_routes(rr, evs, hour, p, wsi=None)
                r1 = evaluate_routes(rr, evs, hour, p, wsi=wsi)
                b0, b1 = best_route_index(r0), best_route_index(r1)
                rows.append({"window": str(w["start"]), "od": c["od"]["name"], "objective": obj,
                             "rain_max_mm": rain, "wsi": wsi, "rainy": int(rain >= a.rain_mm),
                             "n_events": len(evs), "changed": int(b0 != b1),
                             "dE_min": r1[b1]["dist"].mean - r0[b0]["dist"].mean,
                             "dCVaR_min": r1[b1]["dist"].cvar - r0[b0]["dist"].cvar,
                             "E0_min": r0[b0]["dist"].mean, "CVaR0_min": r0[b0]["dist"].cvar})
    inst = pd.DataFrame(rows)
    inst.to_csv(os.path.join(out, "monsoon_instances.csv"), index=False)

    res = {"period": [str(start), str(end)], "rain_threshold_mm": a.rain_mm,
           "rain_total_mm": float(wx["rain_mm"].sum()),
           "rainy_hours": int((wx["rain_mm"] >= a.rain_mm).sum()), "hours": int(len(wx)),
           "n_windows": int(inst["window"].nunique()),
           "n_rainy_windows": int(inst.loc[inst["rainy"] == 1, "window"].nunique()), "groups": {}}
    tab = []
    for obj in ("cvar", "mean"):
        for rainy, name in ((1, "rainy"), (0, "dry")):
            g = inst[(inst["objective"] == obj) & (inst["rainy"] == rainy)]
            if g.empty:
                continue
            r = {"n": int(len(g)), "mean_wsi": float(g["wsi"].mean()),
                 "decision_change_rate": float(g["changed"].mean()),
                 "mean_dE_min": float(g["dE_min"].mean()), "mean_dCVaR_min": float(g["dCVaR_min"].mean()),
                 "mean_rel_dCVaR": float((g["dCVaR_min"] / g["CVaR0_min"]).mean())}
            res["groups"][f"{obj}_{name}"] = r
            tab.append(["CVaR" if obj == "cvar" else "Mean", name, r["n"], f"{r['mean_wsi']:.1f}",
                        f"{100 * r['decision_change_rate']:.1f}", f"{r['mean_dE_min']:+.2f}",
                        f"{r['mean_dCVaR_min']:+.2f}"])
    write_json(os.path.join(out, "monsoon_eval.json"), res)
    write_text(os.path.join(out, "table_monsoon.tex"), latex_table(
        pd.DataFrame(tab, columns=["Objective", "Hours", "Scenarios", "Mean WSI",
                                   r"Decision change (\%)", r"$\Delta E[T]$ (min)",
                                   r"$\Delta$CVaR$_{0.9}$ (min)"]),
        "Effect of weather evidence on route decisions, monsoon pilot dataset.", "tab:monsoon",
        note=(f"{res['n_windows']} event windows ({res['n_rainy_windows']} rainy, max hourly rain "
              f"$\\geq$ {a.rain_mm:g}~mm) $\\times$ {len(cand)} OD pairs; rainfall from the Open-Meteo "
              f"historical archive, {start} to {end}. $\\Delta$: with minus without weather evidence."),
        col_align="llrrrrr", escape=False))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
