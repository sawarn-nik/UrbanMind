"""
annotation.py — independent manual labelling (Reviewer 1: "a manually labeled
benchmark would make this result more convincing").

Subcommands (run from app/):

  python -m experiments.annotation export --db sqlite:///traffic_events.db --n 400 --out experiments/out/annotation
      → annotator_A.csv, annotator_B.csv (same items, different order, NO model
        or rule labels shown), sample_ids.csv, ANNOTATION_GUIDELINES.md

  (two people fill gold_severity / gold_event_type / location_correct independently)

  python -m experiments.annotation agree --a annotator_A.csv --b annotator_B.csv --out experiments/out/annotation
      → agreement.json, table_agreement.tex, disagreements.csv (add an
        `adjudicated_severity` [and optionally `adjudicated_event_type`] column
        and re-run `agree` with --adjudicated disagreements.csv), gold.csv

gold.csv (id, gold_severity, gold_event_type, location_correct) is the input of
heldout_benchmark.py --gold.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from experiments.common import (DEFAULT_DB, DEFAULT_OUT, SEV_CLASSES, ensure_out,
                                latex_table, load_events, write_json, write_text)

EVENT_TYPES = ["accident", "congestion", "road_closure", "construction", "protest", "weather",
               "waterlogging", "vip_movement", "metro_disruption", "train_delay",
               "transport_strike", "diversion", "unknown"]

GUIDELINES = """# UrbanMind annotation guidelines

Label each row **independently** (do not discuss with the other annotator until
both files are complete). Read only `raw_text` (and road/location as context).
Do not look up the system's labels.

## gold_severity (required): one of `low`, `medium`, `high`
Definitions are identical to the extraction schema (app/llm/schema.py):

* **high** — major accident, full road/bridge closure, large rally/procession,
  severe waterlogging (knee-deep+), metro/train suspension
* **medium** — partial blockage, moderate congestion, minor accident, moderate
  waterlogging, metro delay >20 min, diversion
* **low** — slow traffic, minor delay, advisory only, light waterlogging, brief
  VIP movement

If the text gives a delay, use it: ≥15 min of queuing/stationary traffic is at
least medium. If the text is not about a transport disruption, write `low` and
set gold_event_type = `unknown`.

## gold_event_type (required)
One of: {types}

## location_correct (required): `yes` / `no`
`yes` if the `road_name`/`location` column correctly identifies where the
disruption described in `raw_text` happens (same road or the named landmark),
`no` if it is wrong, too vague ("Kolkata"), or missing although the text names
a place.

## notes (optional)
Anything ambiguous. Ambiguous items are adjudicated after both passes.
"""


def export(db: str, n: int, out: str, seed: int = 13, unstructured_share: float = 0.5) -> pd.DataFrame:
    df = load_events(db)
    df = df[df["raw_text"].notna() & (df["raw_text"].str.len() > 0)]
    rng = np.random.default_rng(seed)
    # stratify: source category × LLM severity; oversample unstructured to `unstructured_share`
    n_un = min(int(round(n * unstructured_share)), int((df["source_category"] == "unstructured").sum()))
    quotas = {"unstructured": n_un, "structured": n - n_un}
    picks = []
    for cat, q in quotas.items():
        sub = df[df["source_category"] == cat]
        if sub.empty or q <= 0:
            continue
        groups = list(sub.groupby("severity"))
        per = max(1, q // len(groups))
        chosen = []
        for _, g in groups:
            k = min(per, len(g))
            chosen.append(g.sample(k, random_state=int(rng.integers(1e9))))
        chosen = pd.concat(chosen)
        if len(chosen) < q:  # top up from the remainder of this category
            rest = sub.drop(chosen.index)
            chosen = pd.concat([chosen, rest.sample(min(q - len(chosen), len(rest)),
                                                    random_state=int(rng.integers(1e9)))])
        picks.append(chosen.head(q))
    sample = pd.concat(picks)
    # The extracted event type and all severities are withheld so the manual
    # labels are independent of the system; road_name/location are shown
    # because annotators must judge whether the extracted location is correct.
    base = sample[["id", "source", "raw_text", "road_name", "location"]].copy()
    # The TomTom fetcher writes its severity mapping into the text ("— HIGH SEVERITY");
    # remove it so annotators never see a system label.
    base["raw_text"] = base["raw_text"].str.replace(
        r"\s*—\s*(?:HIGH|MEDIUM|LOW)\s+SEVERITY", "", regex=True, case=False)
    for c in ("gold_severity", "gold_event_type", "location_correct", "notes"):
        base[c] = ""
    ensure_out(out)
    for name, s in (("A", seed + 1), ("B", seed + 2)):
        base.sample(frac=1.0, random_state=s).to_csv(os.path.join(out, f"annotator_{name}.csv"), index=False)
    sample[["id", "source", "source_category", "severity"]].rename(
        columns={"severity": "llm_severity"}).to_csv(os.path.join(out, "sample_ids.csv"), index=False)
    write_text(os.path.join(out, "ANNOTATION_GUIDELINES.md"),
               GUIDELINES.format(types=", ".join(f"`{t}`" for t in EVENT_TYPES)))
    return sample


def _norm(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip().str.lower()


def agree(a_path: str, b_path: str, out: str, adjudicated: str | None = None) -> dict:
    from sklearn.metrics import cohen_kappa_score, confusion_matrix
    read = lambda p: pd.read_excel(p, sheet_name="label") if p.endswith(".xlsx") else pd.read_csv(p)
    a = read(a_path)
    b = read(b_path)
    m = a.merge(b, on="id", suffixes=("_a", "_b"))
    res = {"n_items": int(len(m))}
    for field in ("gold_severity", "gold_event_type", "location_correct"):
        x, y = _norm(m[f"{field}_a"]), _norm(m[f"{field}_b"])
        ok = (x != "") & (y != "")
        if ok.sum() == 0:
            continue
        labels = sorted(set(x[ok]) | set(y[ok]))
        res[field] = {
            "n_labelled_by_both": int(ok.sum()),
            "percent_agreement": float((x[ok] == y[ok]).mean()),
            "cohen_kappa": float(cohen_kappa_score(x[ok], y[ok])),
            "labels": labels,
            "confusion": confusion_matrix(x[ok], y[ok], labels=labels).tolist(),
        }
    sev_a, sev_b = _norm(m["gold_severity_a"]), _norm(m["gold_severity_b"])
    typ_a, typ_b = _norm(m["gold_event_type_a"]), _norm(m["gold_event_type_b"])
    dis = m[(sev_a != sev_b) | (typ_a != typ_b)].copy()
    ensure_out(out)
    dis_out = dis[["id", "source_a", "raw_text_a", "road_name_a", "location_a",
                   "gold_severity_a", "gold_severity_b", "gold_event_type_a", "gold_event_type_b"]]
    dis_out = dis_out.rename(columns={"source_a": "source", "raw_text_a": "raw_text",
                                      "road_name_a": "road_name", "location_a": "location"})
    dis_out["adjudicated_severity"] = ""
    dis_out["adjudicated_event_type"] = ""
    if not adjudicated:
        dis_out.to_csv(os.path.join(out, "disagreements.csv"), index=False)

    gold = pd.DataFrame({"id": m["id"]})
    gold["gold_severity"] = np.where(sev_a == sev_b, sev_a, "")
    gold["gold_event_type"] = np.where(typ_a == typ_b, typ_a, "")
    loc_a, loc_b = _norm(m["location_correct_a"]), _norm(m["location_correct_b"])
    gold["location_correct"] = np.where(loc_a == loc_b, loc_a, "")
    if adjudicated:
        adj = pd.read_csv(adjudicated)
        adj_sev = dict(zip(adj["id"], _norm(adj.get("adjudicated_severity", pd.Series(dtype=str)))))
        adj_typ = dict(zip(adj["id"], _norm(adj.get("adjudicated_event_type", pd.Series(dtype=str)))))
        gold["gold_severity"] = [g or adj_sev.get(i, "") for i, g in zip(gold["id"], gold["gold_severity"])]
        gold["gold_event_type"] = [g or adj_typ.get(i, "") for i, g in zip(gold["id"], gold["gold_event_type"])]
    gold = gold[gold["gold_severity"].isin(SEV_CLASSES)]
    gold.to_csv(os.path.join(out, "gold.csv"), index=False)
    res["n_gold_severity"] = int(len(gold))
    res["n_disagreements"] = int(len(dis))
    write_json(os.path.join(out, "agreement.json"), res)

    rows = []
    for field, name in (("gold_severity", "Severity (3 classes)"), ("gold_event_type", "Event type"),
                        ("location_correct", "Location correct (yes/no)")):
        if field in res:
            r = res[field]
            rows.append([name, r["n_labelled_by_both"], f"{100 * r['percent_agreement']:.1f}",
                         f"{r['cohen_kappa']:.3f}"])
    tex = latex_table(pd.DataFrame(rows, columns=["Label", "Items", "Agreement (%)", "Cohen's kappa"]),
                      "Inter-annotator agreement on the manually labelled benchmark.",
                      "tab:agreement",
                      note=f"{res['n_disagreements']} disagreements adjudicated; "
                           f"{res['n_gold_severity']} items with a gold severity label.")
    write_text(os.path.join(out, "table_agreement.tex"), tex)
    return res


def main():
    ap = argparse.ArgumentParser(description="Manual annotation export / agreement")
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("export")
    e.add_argument("--db", default=DEFAULT_DB)
    e.add_argument("--n", type=int, default=400)
    e.add_argument("--unstructured-share", type=float, default=0.5,
                   help="target share of unstructured (news/RSS/scraper) items (oversampling)")
    e.add_argument("--seed", type=int, default=13)
    e.add_argument("--out", default=os.path.join(DEFAULT_OUT, "annotation"))
    g = sp.add_parser("agree")
    g.add_argument("--a", required=True)
    g.add_argument("--b", required=True)
    g.add_argument("--adjudicated", default=None)
    g.add_argument("--out", default=os.path.join(DEFAULT_OUT, "annotation"))
    a = ap.parse_args()
    if a.cmd == "export":
        s = export(a.db, a.n, a.out, a.seed, a.unstructured_share)
        print(f"Exported {len(s)} items to {a.out} "
              f"({s['source_category'].value_counts().to_dict()}).")
    else:
        r = agree(a.a, a.b, a.out, a.adjudicated)
        for f in ("gold_severity", "gold_event_type", "location_correct"):
            if f in r:
                print(f"{f:18s} kappa={r[f]['cohen_kappa']:.3f}  agree={100 * r[f]['percent_agreement']:.1f}%  "
                      f"n={r[f]['n_labelled_by_both']}")
        print(f"gold labels: {r['n_gold_severity']}  disagreements: {r['n_disagreements']}  → {a.out}")


if __name__ == "__main__":
    main()
