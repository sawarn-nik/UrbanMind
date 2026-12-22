"""RQ1 add-ons on the held-out test set from heldout_benchmark.py --tag _gold:
  * the "LLM applied to all texts" row (Haiku labels in out/annotation/llm_tomtom_pilot.csv)
  * per-class F1 and macro-F1 for every method
  * binary robustness check: low vs disruptive (medium+high)
  * paired bootstrap of LLM minus each baseline (macro-F1 and binary F1)
Writes out/bench/rq1_extra.json.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
SEV = ["low", "medium", "high"]


def scores(y, p):
    f = f1_score(y, p, labels=SEV, average=None, zero_division=0)
    yb, pb = (y != "low"), (p != "low")
    return {"f1_low": f[0], "f1_medium": f[1], "f1_high": f[2], "accuracy": accuracy_score(y, p),
            "macro_f1": f.mean(), "binary_f1_disruptive": f1_score(yb, pb, zero_division=0),
            "binary_accuracy": accuracy_score(yb, pb)}


def boot(y, a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    d_m, d_b = [], []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        sa, sb = scores(y[s], a[s]), scores(y[s], b[s])
        d_m.append(sa["macro_f1"] - sb["macro_f1"])
        d_b.append(sa["binary_f1_disruptive"] - sb["binary_f1_disruptive"])
    full_a, full_b = scores(y, a), scores(y, b)
    q = lambda d: [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]
    return {"macro_f1_diff": round(full_a["macro_f1"] - full_b["macro_f1"], 3), "macro_f1_ci95": q(d_m),
            "binary_f1_diff": round(full_a["binary_f1_disruptive"] - full_b["binary_f1_disruptive"], 3),
            "binary_f1_ci95": q(d_b)}


def main() -> None:
    P = pd.read_csv(os.path.join(OUT, "bench", "benchmark_gold_predictions.csv")).set_index("id")
    blind = pd.read_csv(os.path.join(OUT, "bench", "benchmark_gold_blind_predictions.csv")).set_index("id")
    llm = pd.read_csv(os.path.join(OUT, "annotation", "llm_tomtom_pilot.csv")).set_index("id")
    P["LLM (all texts)"] = llm["llm_sev"].reindex(P.index).str.lower()
    P["T-HAN (blind)"] = blind["T-HAN"].reindex(P.index) if "T-HAN" in blind else blind.filter(like="T-HAN").iloc[:, 0]
    assert P["LLM (all texts)"].notna().all(), "LLM label missing for a test item"
    y = P["true"].values
    methods = ["Stored severity", "AutoLabelRules", "LLM (all texts)", "TF-IDF+LR", "T-HAN", "T-HAN (blind)"]
    res = {"n_test": len(P), "class_counts": P["true"].value_counts().reindex(SEV).to_dict(),
           "note": "T-HAN columns are the predictions file's single stored run, not the 5-seed mean",
           "methods": {m: {k: round(float(v), 3) for k, v in scores(y, P[m].values).items()} for m in methods},
           "llm_minus": {m: boot(y, P["LLM (all texts)"].values, P[m].values)
                         for m in methods if m != "LLM (all texts)"}}
    with open(os.path.join(OUT, "bench", "rq1_extra.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(pd.DataFrame(res["methods"]).T.to_string())
    print(json.dumps(res["llm_minus"], indent=1))


if __name__ == "__main__":
    main()
