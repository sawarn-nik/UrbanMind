"""
dataset_stats.py — descriptive statistics of the event database
(paper: Section "Dataset description", Table "Events per source").

Usage (from app/):
  python -m experiments.dataset_stats --db sqlite:///traffic_events.db --out experiments/out

Outputs (in --out):
  dataset_stats.json              all counts below
  dataset_by_source.csv           events per source (+ category, severity origin, % coords, % future)
  dataset_by_type.csv             events per event_type × source category
  dataset_by_severity.csv         LLM severity / verified severity / verified_by
  table_dataset.tex               LaTeX table for the paper
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

from experiments.common import (DEFAULT_DB, DEFAULT_OUT, ensure_out, latex_table,
                                load_events, write_json, write_text)


def compute(df: pd.DataFrame) -> dict:
    has_coords = df["lat"].notna() & df["lon"].notna()
    fut = df.get("is_future_event", pd.Series(False, index=df.index)).fillna(False).astype(bool)
    period_min, period_max = df["fetched_at"].min(), df["fetched_at"].max()
    days = (period_max - period_min).total_seconds() / 86400 if pd.notna(period_min) else 0.0

    by_src = (df.assign(has_coords=has_coords, future=fut)
                .groupby(["source_category", "source", "severity_origin"])
                .agg(events=("id", "size"), pct_coords=("has_coords", "mean"),
                     pct_future=("future", "mean"))
                .reset_index().sort_values(["source_category", "events"], ascending=[True, False]))
    by_src["pct_of_total"] = by_src["events"] / len(df)

    by_type = (df.groupby(["event_type", "source_category"]).size()
                 .unstack(fill_value=0).reset_index())

    sev = {
        "llm_severity": df["severity"].value_counts().to_dict(),
        "verified_severity": df["verified_severity"].value_counts(dropna=False).to_dict()
                             if "verified_severity" in df else {},
        "verified_by": df["verified_by"].value_counts(dropna=False).to_dict(),
    }
    loc_src = df["location_source"].value_counts(dropna=False).to_dict() \
        if "location_source" in df else {}

    origin = df["severity_origin"].value_counts().to_dict()
    return {
        "n_events": int(len(df)),
        "severity_origin": origin,
        "n_llm_processed": int(origin.get("llm", 0)),
        "period_start": period_min, "period_end": period_max, "period_days": round(days, 1),
        "by_category": df["source_category"].value_counts().to_dict(),
        "pct_with_coords": float(has_coords.mean()),
        "pct_future_events": float(fut.mean()),
        "location_source": loc_src,
        "severity": sev,
        "_by_source": by_src, "_by_type": by_type,
    }


def latex(stats: dict) -> str:
    by_src = stats["_by_source"]
    rows = []
    for cat in ("structured", "unstructured"):
        sub = by_src[by_src["source_category"] == cat]
        for j, (_, r) in enumerate(sub.iterrows()):
            origin = {"llm": "LLM", "tomtom_mapping": "TomTom map.", "here_mapping": "HERE map."}.get(
                r["severity_origin"], r["severity_origin"])
            rows.append([cat.capitalize() if j == 0 else "",
                         r["source"], origin, int(r["events"]), f"{100 * r['pct_of_total']:.1f}",
                         f"{100 * r['pct_coords']:.0f}", f"{100 * r['pct_future']:.0f}"])
        if len(sub):
            rows.append(["", r"\textit{Subtotal}", "", int(sub["events"].sum()),
                         f"{100 * sub['events'].sum() / stats['n_events']:.1f}", "", ""])
    rows.append(["", r"\textbf{Total}", "", stats["n_events"], "100.0",
                 f"{100 * stats['pct_with_coords']:.0f}", f"{100 * stats['pct_future_events']:.0f}"])
    df = pd.DataFrame(rows, columns=["Category", "Source", "Severity origin", "Events", "Share (\\%)",
                                     "With coords (\\%)", "Future (\\%)"])
    # escape underscores in source names only
    df["Source"] = df["Source"].map(lambda s: s if s.startswith("\\") else s.replace("_", r"\_"))
    note = (f"Collection period: {stats['period_start']:%d %b %Y} -- {stats['period_end']:%d %b %Y} "
            f"({stats['period_days']:.0f} days). ") if pd.notna(stats["period_start"]) else ""
    note += (f"Severity origin: TomTom incidents bypass the LLM and take the TomTom "
             f"magnitude-of-delay mapping; only {stats['n_llm_processed']} events "
             f"({100 * stats['n_llm_processed'] / max(stats['n_events'], 1):.1f}\\%) were "
             f"processed by the LLM.")
    return latex_table(df, "Events in the UrbanMind database by source.", "tab:dataset",
                       note=note, col_align="lllrrrr", escape=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    out = ensure_out(a.out)
    df = load_events(a.db)
    stats = compute(df)
    stats["_by_source"].to_csv(os.path.join(out, "dataset_by_source.csv"), index=False)
    stats["_by_type"].to_csv(os.path.join(out, "dataset_by_type.csv"), index=False)
    pd.DataFrame([(k, kk, v) for k, d in stats["severity"].items() for kk, v in d.items()],
                 columns=["field", "value", "count"]).to_csv(
        os.path.join(out, "dataset_by_severity.csv"), index=False)
    write_json(os.path.join(out, "dataset_stats.json"),
               {k: v for k, v in stats.items() if not k.startswith("_")})
    write_text(os.path.join(out, "table_dataset.tex"), latex(stats))

    print(f"Events: {stats['n_events']}  period: {stats['period_start']} → {stats['period_end']} "
          f"({stats['period_days']} days)")
    for cat, n in stats["by_category"].items():
        print(f"  {cat:12s} {n:6d}  ({100 * n / stats['n_events']:.1f}%)")
    print(f"  with coordinates: {100 * stats['pct_with_coords']:.1f}%   "
          f"future events: {100 * stats['pct_future_events']:.1f}%")
    print(f"  severity origin: {stats['severity_origin']}  → LLM-processed events: "
          f"{stats['n_llm_processed']} ({100 * stats['n_llm_processed'] / max(stats['n_events'], 1):.1f}%)")
    print(f"  verified_by: {stats['severity']['verified_by']}")
    print(f"Outputs in {out}")


if __name__ == "__main__":
    main()
