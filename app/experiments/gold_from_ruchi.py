"""Build the RQ1 gold set from annotator Ruchi's blind round-1 labels plus the two
written v2 guideline rules. The author's (Nikhil's) labels are not used, to avoid
author bias; round-2 annotators C/D are not used because they saw an LLM reference.

  R1  TomTom "Road Closure ... Closed"                         -> high
  R2  stated queuing/stationary/slow delay < 15 min (TomTom)  -> low

Writes out/annotation/gold.csv (previous file kept as gold_nikhil_ruchi_adjudicated.csv)
and out/annotation/gold_changes.csv listing every label that differs from the old gold.
"""
from __future__ import annotations

import os
import re
import shutil

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ANN = os.path.join(HERE, "out", "annotation")


def rule(text: str, label):
    if text.startswith("[TomTom] Road Closure") and "Closed" in text:
        return "high", "R1 closure=high"
    m = re.search(r"Delay: ~(\d+) minutes", text)
    if text.startswith("[TomTom]") and m and int(m.group(1)) < 15:
        return "low", "R2 delay<15min=low"
    return label, ""


def main() -> None:
    old = pd.read_csv(os.path.join(ANN, "gold.csv")).set_index("id")
    ru = pd.read_csv(os.path.join(ANN, "iaa", "ruchi_labels.csv")).set_index("id").reindex(old.index)
    norm = lambda s: s.fillna("").astype(str).str.strip().str.lower().replace("", None)
    sev, ev, loc = norm(ru["gold_severity"]), norm(ru["gold_event_type"]), norm(ru["location_correct"])

    rows = []
    for i in old.index:
        s, why = rule(ru.at[i, "raw_text"], sev[i])
        if s is None:
            raise SystemExit(f"item {i}: no Ruchi severity and no rule applies")
        rows.append({"id": i, "gold_severity": s,
                     "gold_event_type": ev[i] if ev[i] else old.at[i, "gold_event_type"],
                     "location_correct": loc[i] if loc[i] else old.at[i, "location_correct"],
                     "ruchi_severity": sev[i], "rule": why})
    new = pd.DataFrame(rows).set_index("id")

    backup = os.path.join(ANN, "gold_nikhil_ruchi_adjudicated.csv")
    if not os.path.exists(backup):
        shutil.copy(os.path.join(ANN, "gold.csv"), backup)
    new[["gold_severity", "gold_event_type", "location_correct"]].to_csv(os.path.join(ANN, "gold.csv"))

    ch = new.join(old.add_prefix("old_"))
    ch = ch[(ch.gold_severity != ch.old_gold_severity) | (ch.gold_event_type != ch.old_gold_event_type)
            | (ch.location_correct != ch.old_location_correct)]
    ch.to_csv(os.path.join(ANN, "gold_changes.csv"))
    print("severity:", new.gold_severity.value_counts().to_dict())
    print("rules applied:", new.rule.value_counts().to_dict())
    print("changed vs old gold: severity", int((ch.gold_severity != ch.old_gold_severity).sum()),
          "| event", int((ch.gold_event_type != ch.old_gold_event_type).sum()),
          "| location", int((ch.location_correct != ch.old_location_correct).sum()))


if __name__ == "__main__":
    main()
