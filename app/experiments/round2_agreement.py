"""Round-2 annotation analysis (Annotators C and D, LLM-assisted).

Nikhil (author) is excluded as a rater to avoid author bias; raters are Ruchi, C, D.

Inputs (all joined on item id, never row order):
  out/annotation/round2/annotator_{C,D}_raw.csv  - Google-Sheet 'Labels' tab exports
  out/annotation/iaa/all_raters.csv              - round-1 raw labels (nikhil, ruchi, opus, ...)
  out/annotation/gold.csv                        - round-1 adjudicated gold (blind benchmark)
  out/annotation/llm_labels.csv                  - LLM reference shown to C and D + master text

Outputs in out/annotation/round2/: agreement.json, labels_long.csv,
disagreements_CD.csv, text_integrity.csv, table_round2.tex
"""
from __future__ import annotations

import json
import os
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ANN = os.path.join(HERE, "out", "annotation")
R2 = os.path.join(ANN, "round2")
SEV = ["low", "medium", "high"]


def _n(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip().str.lower().replace({"": np.nan})


def load_sheet(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, dtype=str)
    d = d.rename(columns={"Item ID": "id", "Text": "text", "Severity": "sev",
                          "Event type": "event", "Location correct?": "loc", "Notes": "notes"})
    d = d[d["id"].notna() & d["id"].str.strip().ne("")]
    d["id"] = d["id"].astype(int)
    for c in ("sev", "event", "loc"):
        d[c] = _n(d[c])
    assert d["id"].is_unique, f"duplicate ids in {path}"
    return d.set_index("id")[["text", "sev", "event", "loc", "notes"]]


def fleiss_kappa(table: np.ndarray) -> float:
    """table: items x categories counts, equal raters per item."""
    n = table.sum(axis=1)[0]
    p_j = table.sum(0) / table.sum()
    P_i = ((table ** 2).sum(1) - n) / (n * (n - 1))
    Pe = (p_j ** 2).sum()
    return float((P_i.mean() - Pe) / (1 - Pe))


def kripp_alpha(data: np.ndarray, metric: str = "nominal") -> float:
    """data: raters x items, float with np.nan for missing. Values are category codes."""
    vals = np.unique(data[~np.isnan(data)])
    idx = {v: i for i, v in enumerate(vals)}
    k = len(vals)
    o = np.zeros((k, k))
    for col in data.T:
        c = col[~np.isnan(col)]
        m = len(c)
        if m < 2:
            continue
        for a, b in combinations(range(m), 2):
            o[idx[c[a]], idx[c[b]]] += 1 / (m - 1)
            o[idx[c[b]], idx[c[a]]] += 1 / (m - 1)
    nc = o.sum(1)
    N = nc.sum()
    if metric == "nominal":
        d2 = 1 - np.eye(k)
    else:  # ordinal (Krippendorff 2011)
        d2 = np.zeros((k, k))
        for g in range(k):
            for h in range(k):
                lo, hi = min(g, h), max(g, h)
                d2[g, h] = (nc[lo:hi + 1].sum() - (nc[g] + nc[h]) / 2) ** 2
    Do = (o * d2).sum() / N
    De = (np.outer(nc, nc) * d2).sum() / (N * (N - 1))
    return float(1 - Do / De)


def pair(a: pd.Series, b: pd.Series, ordinal: bool = False) -> dict:
    m = a.notna() & b.notna()
    a, b = a[m], b[m]
    r = {"n": int(m.sum()), "agree": round(float((a == b).mean()), 4),
         "kappa": round(float(cohen_kappa_score(a, b)), 4)}
    if ordinal:
        r["kappa_linear"] = round(float(cohen_kappa_score(a, b, labels=SEV, weights="linear")), 4)
        r["kappa_quadratic"] = round(float(cohen_kappa_score(a, b, labels=SEV, weights="quadratic")), 4)
    return r


def multi(df: pd.DataFrame, cols: list[str], cats: list[str], ordinal: bool) -> dict:
    sub = df[cols]
    full = sub.dropna()
    table = np.stack([(full == c).sum(axis=1).values for c in cats], 1)
    code = {c: i for i, c in enumerate(cats)}
    data = sub.apply(lambda s: s.map(code)).T.values.astype(float)
    r = {"raters": cols, "n_complete": int(len(full)),
         "fleiss_kappa": round(fleiss_kappa(table), 4),
         "kripp_alpha_nominal": round(kripp_alpha(data, "nominal"), 4)}
    if ordinal:
        r["kripp_alpha_ordinal"] = round(kripp_alpha(data, "ordinal"), 4)
    r["unanimous"] = round(float((full.nunique(axis=1) == 1).mean()), 4)
    return r


def main() -> None:
    C = load_sheet(os.path.join(R2, "annotator_C_raw.csv"))
    D = load_sheet(os.path.join(R2, "annotator_D_raw.csv"))
    gold = pd.read_csv(os.path.join(ANN, "gold.csv")).set_index("id")
    r1 = pd.read_csv(os.path.join(ANN, "iaa", "all_raters.csv")).set_index("id")
    llm = pd.read_csv(os.path.join(ANN, "llm_labels.csv")).set_index("id")
    llm = llm.loc[llm.index.isin(gold.index)]

    ids = gold.index
    report: dict = {"n_gold": len(ids)}
    for name, X in (("C", C), ("D", D)):
        report[f"coverage_{name}"] = {
            "missing_ids": sorted(set(ids) - set(X.index)),
            "extra_ids": sorted(set(X.index) - set(ids)),
            "blank_severity": int(X["sev"].reindex(ids).isna().sum()),
        }

    # text integrity: did an annotator see (or overwrite) the wrong text?
    master = llm["raw_text"].reindex(ids).fillna("").str.strip()
    integ = []
    for name, X in (("C", C), ("D", D)):
        t = X["text"].reindex(ids).fillna("").str.strip()
        bad = t.ne(master)
        for i in ids[bad.values]:
            integ.append({"annotator": name, "id": i, "sheet_text": t[i][:160], "master_text": master[i][:160]})
    integ = pd.DataFrame(integ, columns=["annotator", "id", "sheet_text", "master_text"])
    integ.to_csv(os.path.join(R2, "text_integrity.csv"), index=False)
    report["text_mismatch"] = integ[["annotator", "id"]].to_dict("records")
    excluded = sorted(set(integ["id"]))
    report["excluded_from_stats_ids"] = [int(i) for i in excluded]
    keep = ids.difference(excluded)

    L = pd.DataFrame(index=keep)
    L["source"] = r1["source"].reindex(keep)
    L["ruchi"] = _n(r1["ruchi"].reindex(keep))
    L["C"] = C["sev"].reindex(keep)
    L["D"] = D["sev"].reindex(keep)
    L["gold"] = _n(gold["gold_severity"].reindex(keep))
    L["llm_ref"] = _n(llm["gold_severity"].reindex(keep))
    for k in ("C", "D"):
        X = C if k == "C" else D
        L[f"event_{k}"] = X["event"].reindex(keep)
        L[f"loc_{k}"] = X["loc"].reindex(keep)
    L["event_gold"] = _n(gold["gold_event_type"].reindex(keep))
    L["loc_gold"] = _n(gold["location_correct"].reindex(keep))
    L["event_llm"] = _n(llm["gold_event_type"].reindex(keep))
    L.to_csv(os.path.join(R2, "labels_long.csv"), index_label="id")

    report["n_analysed"] = int(len(keep))
    report["severity_distribution"] = {
        c: L[c].value_counts().reindex(SEV, fill_value=0).astype(int).to_dict()
        for c in ("ruchi", "C", "D", "gold", "llm_ref")}

    report["C_vs_D"] = {"severity": pair(L["C"], L["D"], True),
                        "event_type": pair(L["event_C"], L["event_D"]),
                        "location_correct": pair(L["loc_C"], L["loc_D"])}
    report["three_humans_severity"] = multi(L, ["ruchi", "C", "D"], SEV, True)
    report["round2_pair_severity"] = multi(L, ["C", "D"], SEV, True)

    vs = {}
    for k in ("C", "D"):
        m = L[k].notna()
        vs[k] = {
            "vs_gold_severity": pair(L[k], L["gold"], True)
            | {"macro_f1": round(float(f1_score(L.loc[m, "gold"], L.loc[m, k], labels=SEV, average="macro")), 4)},
            "vs_gold_event": pair(L[f"event_{k}"], L["event_gold"]),
            "vs_gold_location": pair(L[f"loc_{k}"], L["loc_gold"]),
            "vs_llm_ref_severity": pair(L[k], L["llm_ref"], True),
            "vs_llm_ref_event": pair(L[f"event_{k}"], L["event_llm"]),
        }
    report["annotator_vs_reference"] = vs
    report["llm_ref_vs_gold_severity"] = pair(L["llm_ref"], L["gold"], True)
    # anchoring: on items where LLM ref and gold disagree, whom did C/D follow?
    diff = L["llm_ref"].ne(L["gold"])
    report["anchoring_where_llm_ne_gold"] = {
        "n": int(diff.sum()),
        **{k: {"followed_llm": int((L.loc[diff, k] == L.loc[diff, "llm_ref"]).sum()),
               "followed_gold": int((L.loc[diff, k] == L.loc[diff, "gold"]).sum()),
               "other": int(((L.loc[diff, k] != L.loc[diff, "llm_ref"]) &
                             (L.loc[diff, k] != L.loc[diff, "gold"])).sum())}
           for k in ("C", "D")}}

    dis = L[(L["C"] != L["D"]) | (L["event_C"] != L["event_D"]) | (L["loc_C"] != L["loc_D"])].copy()
    dis["text"] = master.reindex(dis.index)
    dis.to_csv(os.path.join(R2, "disagreements_CD.csv"), index_label="id")
    report["n_CD_disagreements_any_field"] = int(len(dis))

    with open(os.path.join(R2, "agreement.json"), "w") as f:
        json.dump(report, f, indent=1, default=int)

    s = report
    tex = rf"""\begin{{table}}[pos=!htbp]
\centering
\caption{{Severity agreement, round 2 (LLM-assisted annotators C, D; $n={s['n_analysed']}$).}}
\label{{tab:agreement_round2}}
\small
\begin{{tabular}}{{lccc}}
\toprule
Comparison & Agreement & $\kappa$ & $\kappa_w$ (linear) \\
\midrule
C vs D & {s['C_vs_D']['severity']['agree']:.2f} & {s['C_vs_D']['severity']['kappa']:.2f} & {s['C_vs_D']['severity']['kappa_linear']:.2f} \\
C vs gold & {vs['C']['vs_gold_severity']['agree']:.2f} & {vs['C']['vs_gold_severity']['kappa']:.2f} & {vs['C']['vs_gold_severity']['kappa_linear']:.2f} \\
D vs gold & {vs['D']['vs_gold_severity']['agree']:.2f} & {vs['D']['vs_gold_severity']['kappa']:.2f} & {vs['D']['vs_gold_severity']['kappa_linear']:.2f} \\
C vs LLM ref. & {vs['C']['vs_llm_ref_severity']['agree']:.2f} & {vs['C']['vs_llm_ref_severity']['kappa']:.2f} & {vs['C']['vs_llm_ref_severity']['kappa_linear']:.2f} \\
D vs LLM ref. & {vs['D']['vs_llm_ref_severity']['agree']:.2f} & {vs['D']['vs_llm_ref_severity']['kappa']:.2f} & {vs['D']['vs_llm_ref_severity']['kappa_linear']:.2f} \\
\midrule
\multicolumn{{4}}{{l}}{{Three raters (Ruchi, C, D): Fleiss $\kappa={s['three_humans_severity']['fleiss_kappa']:.2f}$, Krippendorff $\alpha_{{ord}}={s['three_humans_severity']['kripp_alpha_ordinal']:.2f}$}} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    with open(os.path.join(R2, "table_round2.tex"), "w") as f:
        f.write(tex)
    print(json.dumps(report, indent=1, default=int))


if __name__ == "__main__":
    main()
