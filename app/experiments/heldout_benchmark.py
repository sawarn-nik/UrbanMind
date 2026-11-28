"""
heldout_benchmark.py — corrected severity benchmark (replaces the in-sample
evaluation of evaluate_hgnn.py that produced the TRB Table 6 numbers).

Protocol
--------
* Labelled events = events with `verified_severity` (default) or with a manual
  label in --gold gold.csv (from experiments/annotation.py).
* Chronological split on fetched_at: train = events before the cutoff
  (default: 70th percentile of labelled events' fetched_at, or --cutoff-date),
  test = labelled events at/after the cutoff.  Test events are never seen with
  labels during training or model selection.
* Methods, all evaluated ONLY on the test events:
    Stored severity  the `severity` column. NB: its origin differs by source —
                   TomTom incidents bypass the LLM (llm/extractor.py →
                   _direct_extract_tomtom) and carry the TomTom magnitudeOfDelay
                   mapping; only unstructured sources carry an LLM prediction.
                   Reported as "TomTom magnitude mapping" on structured events
                   and "LLM (schema-constrained)" on unstructured events.
    Stored severity+rules  scoring/severity_rules.correct_severity applied to it
    AutoLabelRules auto_label.auto_label() (the rules that produced the
                   `auto_rule` labels — scores 1.0 by construction against
                   auto labels; reported to expose circularity)
    TF-IDF+LR      event_type + road_name tokens (+ raw_text with --use-text),
                   fit on train labels only, class_weight=balanced
    T-HAN          hgnn.trainer.train() on a temporary copy of the DB that
                   contains ONLY pre-cutoff events; inference with the trained
                   weights loaded explicitly (not the global singleton).
* T-HAN and TF-IDF+LR repeated over --seeds; mean ± sd reported.
* Paired bootstrap (--n-boot resamples of test events): 95% CI of the
  macro-F1 difference T-HAN − baseline (averaged over seeds).
* All metrics are reported for all / structured / unstructured test events.
* Ablations: --blind (no LLM-severity input feature, in training AND
  inference), --no-spatial (road–road edges removed in training AND inference).

Usage (from app/):
  python -m experiments.heldout_benchmark --db sqlite:///traffic_events.db --gold experiments/out/annotation/gold.csv
  python -m experiments.heldout_benchmark --db sqlite:///traffic_events.db            # auto labels (NOT independent)

Outputs (in --out, file names carry --tag):
  benchmark{tag}.json, benchmark{tag}_per_class.csv (with subset column),
  benchmark{tag}_predictions.csv, table_benchmark{tag}.tex (per-class, --table-subset),
  table_benchmark{tag}_subsets.tex (macro-F1 by source category)
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import random
import shutil
import sqlite3
import sys
import tempfile

import numpy as np
import pandas as pd

from experiments.common import (DEFAULT_DB, DEFAULT_OUT, SEV_CLASSES, SEV_IDX, bootstrap_ci,
                                confusion, ensure_out, event_dict, latex_table, load_events,
                                macro_f1, prf_from_cm, sqlite_path, write_json, write_text)

WARN_AUTO = """
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!!  Test labels come from verified_by='auto_rule' (auto_label.py keyword and  !!
!!  road-name rules applied to TomTom text). These results are NOT an        !!
!!  independent validation. Use --gold with manual labels for the paper.     !!
!!  On TomTom events the fetcher writes "HIGH SEVERITY" into the text exactly  !!
!!  when the magnitude mapping says "high", and auto_label keys on that text: !!
!!  the stored severity and the auto label agree on "high" by construction.   !!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
"""


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except ImportError:
        pass


# ── Data ─────────────────────────────────────────────────────────────────────

def prepare(db: str, gold: str | None, cutoff_date: str | None, train_frac: float):
    df = load_events(db).sort_values(["fetched_at", "id"]).reset_index(drop=True)
    df["label"] = df["verified_severity"].where(df["verified_severity"].isin(SEV_CLASSES))
    label_source = "verified_severity"
    gold_ids = set()
    if gold:
        g = pd.read_csv(gold)
        g = g[g["gold_severity"].isin(SEV_CLASSES)]
        gmap = dict(zip(g["id"].astype(int), g["gold_severity"]))
        gold_ids = set(gmap)
        df["gold"] = df["id"].map(gmap)
        label_source = "gold"
    labelled = df[df["gold"].notna()] if gold else df[df["label"].notna()]
    if labelled.empty:
        raise SystemExit("No labelled events found.")
    if cutoff_date:
        cutoff = pd.Timestamp(cutoff_date)
    else:
        cutoff = labelled["fetched_at"].quantile(train_frac, interpolation="nearest")
    test = labelled[labelled["fetched_at"] >= cutoff].copy()
    test["y"] = (test["gold"] if gold else test["label"]).map(SEV_IDX)
    # Train pool: every event before the cutoff (labels: gold > verified > none).
    pre = df[df["fetched_at"] < cutoff].copy()
    if gold:
        pre["train_label"] = pre["gold"].fillna(pre["label"])
    else:
        pre["train_label"] = pre["label"]
    verified_by = test["verified_by"].value_counts(dropna=False).to_dict()
    return df, pre, test, cutoff, label_source, verified_by, gold_ids


# ── Baselines ────────────────────────────────────────────────────────────────

def _s(x):
    """NaN/None → None, otherwise str (pandas gives float NaN for missing text)."""
    return x if isinstance(x, str) else None


def pred_llm(test: pd.DataFrame) -> np.ndarray:
    return test["severity"].map(lambda s: SEV_IDX.get(s, 0)).to_numpy()


def pred_llm_rules(test: pd.DataFrame) -> np.ndarray:
    from scoring.severity_rules import correct_severity
    out = []
    for _, r in test.iterrows():
        ev = {"event_type": _s(r["event_type"]), "severity": _s(r["severity"]),
              "road_name": _s(r["road_name"]), "location": _s(r["location"]),
              "confidence": float(r["confidence"] or 0.5)}
        out.append(SEV_IDX.get(correct_severity(ev)["severity"], 0))
    return np.array(out)


def pred_autolabel(test: pd.DataFrame) -> np.ndarray:
    from auto_label import auto_label
    return np.array([SEV_IDX.get(auto_label(_s(r["raw_text"]) or "", _s(r["event_type"]) or "unknown",
                                            _s(r["road_name"]), _s(r["severity"]) or "low")[0], 0)
                     for _, r in test.iterrows()])


def _lr_text(df: pd.DataFrame, use_text: bool) -> pd.Series:
    t = df["event_type"].fillna("") + " " + df["road_name"].fillna("")
    if use_text:
        t = t + " " + df["raw_text"].fillna("")
    return t


def pred_tfidf_lr(train: pd.DataFrame, test: pd.DataFrame, seed: int, use_text: bool) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    tr = train[train["train_label"].isin(SEV_CLASSES)]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X = vec.fit_transform(_lr_text(tr, use_text))
    y = tr["train_label"].map(SEV_IDX).to_numpy()
    if len(set(y)) < 2:
        return np.full(len(test), y[0] if len(y) else 0)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    clf.fit(X, y)
    return clf.predict(vec.transform(_lr_text(test, use_text)))


# ── T-HAN ────────────────────────────────────────────────────────────────────

def _make_train_db(src_db: str, pre: pd.DataFrame, tmpdir: str, blind: bool) -> str:
    """Copy the DB, keep only pre-cutoff events, write their training labels."""
    dst = os.path.join(tmpdir, "train.db")
    shutil.copyfile(sqlite_path(src_db), dst)
    keep = pre[pre["train_label"].notna()] if blind else pre
    con = sqlite3.connect(dst)
    con.execute("CREATE TEMP TABLE keep_ids(id INTEGER PRIMARY KEY)")
    con.executemany("INSERT INTO keep_ids VALUES (?)", [(int(i),) for i in keep["id"]])
    con.execute("DELETE FROM traffic_events WHERE id NOT IN (SELECT id FROM keep_ids)")
    con.execute("UPDATE traffic_events SET verified_severity = NULL")
    con.executemany("UPDATE traffic_events SET verified_severity=? WHERE id=?",
                    [(lbl, int(i)) for i, lbl in zip(keep["id"], keep["train_label"]) if isinstance(lbl, str)])
    if blind:
        con.execute("UPDATE traffic_events SET severity='low'")   # constant input feature
    con.commit()
    con.close()
    return f"sqlite:///{dst}"


@contextlib.contextmanager
def _no_spatial_patch(active: bool):
    """Drop road–road edges inside graph construction used by the trainer."""
    if not active:
        yield
        return
    import hgnn.graph_builder as gb
    orig = gb.build_graph_from_events

    def patched(*a, **k):
        g, m = orig(*a, **k)
        g["edge_road_near_road"] = np.zeros((2, 0), dtype=np.int64)
        return g, m

    gb.build_graph_from_events = patched
    try:
        yield
    finally:
        gb.build_graph_from_events = orig


def train_than(src_db: str, pre: pd.DataFrame, seed: int, epochs: int, patience: int,
               blind: bool, no_spatial: bool, tmpdir: str, verbose: bool) -> str:
    import hgnn.trainer as trainer
    set_seeds(seed)
    db_url = _make_train_db(src_db, pre, tmpdir, blind)
    weights = os.path.join(tmpdir, f"than_seed{seed}.pt")
    trainer.PATIENCE = patience
    sink = io.StringIO()
    with _no_spatial_patch(no_spatial), (contextlib.nullcontext() if verbose
                                         else contextlib.redirect_stdout(sink)):
        trainer.train(epochs=epochs, db_url=db_url, save_path=weights, verbose=verbose,
                      limit=len(pre) + 10)
    if not os.path.exists(weights):
        raise RuntimeError("T-HAN training produced no weights (no validation improvement?)")
    return weights


def predict_than(weights: str, ctx_events: list[dict], test_pos: list[int],
                 blind: bool, no_spatial: bool) -> np.ndarray:
    import torch
    from hgnn.graph_builder import build_graph_from_events
    from hgnn.model import build_model

    model = build_model()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    evs = [dict(e, severity="low") if blind else dict(e) for e in ctx_events]
    for e in evs:
        e.pop("_target_severity", None)
    roads = sorted({e["road_name"] for e in evs if e.get("road_name")})
    with contextlib.redirect_stdout(io.StringIO()):
        g, _ = build_graph_from_events(evs, roads)
    if no_spatial:
        g["edge_road_near_road"] = np.zeros((2, 0), dtype=np.int64)

    def t(a):
        return torch.from_numpy(a).float()

    def ei(a):
        return torch.zeros((2, 0), dtype=torch.long) if a.shape[1] == 0 else torch.from_numpy(a).long()

    with torch.no_grad():
        _, _, sev_logits = model(
            road_x=t(g["road_x"]), event_x=t(g["event_x"]), source_x=t(g["source_x"]),
            location_x=t(g["location_x"]),
            edge_ev_affects_road=ei(g["edge_ev_affects_road"]),
            edge_ev_reported_by_src=ei(g["edge_ev_reported_by_src"]),
            edge_ev_located_at_loc=ei(g["edge_ev_located_at_loc"]),
            edge_road_near_road=ei(g["edge_road_near_road"]),
        )
    pred = sev_logits.argmax(dim=-1).numpy()
    return pred[test_pos]


# ── Reporting ────────────────────────────────────────────────────────────────

def summarise(y: np.ndarray, preds_by_method: dict[str, list[np.ndarray]]) -> pd.DataFrame:
    rows = []
    for m, plist in preds_by_method.items():
        stats = [prf_from_cm(confusion(y, p)) for p in plist]
        mf = np.array([s["macro_f1"] for s in stats])
        acc = np.array([s["accuracy"] for s in stats])
        for ci, cls in enumerate(SEV_CLASSES):
            rows.append({
                "method": m, "class": cls,
                "precision": np.mean([s["precision"][ci] for s in stats]),
                "recall": np.mean([s["recall"][ci] for s in stats]),
                "f1": np.mean([s["f1"][ci] for s in stats]),
                "support": int(stats[0]["support"][ci]),
                "accuracy_mean": acc.mean(), "accuracy_sd": acc.std(ddof=1) if len(acc) > 1 else 0.0,
                "macro_f1_mean": mf.mean(), "macro_f1_sd": mf.std(ddof=1) if len(mf) > 1 else 0.0,
                "n_runs": len(plist),
            })
    return pd.DataFrame(rows)


def paired_bootstrap(y: np.ndarray, a: list[np.ndarray], b: list[np.ndarray],
                     n_boot: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = (np.mean([macro_f1(y[idx], p[idx]) for p in a])
                    - np.mean([macro_f1(y[idx], p[idx]) for p in b]))
    obs = np.mean([macro_f1(y, p) for p in a]) - np.mean([macro_f1(y, p) for p in b])
    lo, hi = bootstrap_ci(diffs)
    return {"diff": float(obs), "ci95": [lo, hi], "p_le_0": float((diffs <= 0).mean())}


def to_latex(summary: pd.DataFrame, boot: dict, meta: dict) -> str:
    rows = []
    for m in summary["method"].unique():
        sub = summary[summary["method"] == m]
        first = True
        for _, r in sub.iterrows():
            sd = (f" $\\pm$ {r['macro_f1_sd']:.3f}" if r["n_runs"] > 1 else "")
            asd = (f" $\\pm$ {r['accuracy_sd']:.3f}" if r["n_runs"] > 1 else "")
            rows.append([m if first else "", r["class"].capitalize(), f"{r['precision']:.3f}",
                         f"{r['recall']:.3f}", f"{r['f1']:.3f}",
                         (f"{r['accuracy_mean']:.3f}{asd}" if first else ""),
                         (f"{r['macro_f1_mean']:.3f}{sd}" if first else "")])
            first = False
    df = pd.DataFrame(rows, columns=["Method", "Class", "Precision", "Recall", "F$_1$",
                                     "Accuracy", "Macro F$_1$"])
    stored = STORED_NAME.get(meta.get("subset", "all"))
    df["Method"] = df["Method"].replace({"Stored severity": stored,
                                         "Stored severity+rules": stored + " + rules"})
    df["Method"] = df["Method"].str.replace("&", r"\&").str.replace("_", r"\_")
    _disp = {"Stored severity": STORED_NAME.get(meta.get("subset", "all")),
             "Stored severity+rules": STORED_NAME.get(meta.get("subset", "all")) + " + rules"}
    bt = "; ".join(f"{_disp.get(k, k)}: {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
                   for k, v in boot.items())
    cutoff = str(meta["cutoff"])[:16]
    labels = {"gold": "manual (adjudicated)", "verified_severity": "verified\\_severity"}.get(
        meta["label_source"], meta["label_source"])
    note = (f"Chronological split at {cutoff}: {meta['n_train_pool']} training-pool events, "
            f"{meta['n_test']} test events; labels: {labels}. "
            f"T-HAN and TF-IDF+LR: mean $\\pm$ s.d. over {meta['n_seeds']} seeds. "
            f"Macro-F$_1$ difference T-HAN $-$ baseline with paired-bootstrap 95\\% CI: {bt}.")
    if meta["auto_labels"]:
        note += r" \textbf{Labels are rule-generated (auto\_rule); not an independent validation.}"
    sub = meta.get("subset", "all")
    cap = "Severity estimation on held-out (future) events" + (
        "." if sub == "all" else f" ({sub} sources only).")
    return latex_table(df, cap,
                       f"tab:benchmark{meta['tag']}" + ("" if sub == "all" else f"_{sub}"), note=note,
                       col_align="llccccc", escape=False)


def run(args) -> dict:
    out = ensure_out(args.out)
    df, pre, test, cutoff, label_source, verified_by, _ = prepare(
        args.db, args.gold, args.cutoff_date, args.train_frac)
    auto_labels = (label_source == "verified_severity"
                   and any(str(k) == "auto_rule" for k in verified_by))
    if auto_labels:
        print(WARN_AUTO)
    print(f"[benchmark] cutoff={cutoff}  train pool={len(pre)} "
          f"(labelled {int(pre['train_label'].notna().sum())})  test={len(test)}  labels={label_source}")
    if len(test) < 10:
        raise SystemExit("Too few test events after the cutoff.")
    y = test["y"].to_numpy().astype(int)

    preds: dict[str, list[np.ndarray]] = {
        "Stored severity": [pred_llm(test)],
        "Stored severity+rules": [pred_llm_rules(test)],
        "AutoLabelRules": [pred_autolabel(test)],
        "TF-IDF+LR": [],
        "T-HAN": [],
    }
    # context graph for T-HAN inference
    if args.context == "train+test":
        ctx_df = pd.concat([pre, test]).drop_duplicates("id")
    else:
        ctx_df = test
    ctx_events = [event_dict(r) for _, r in ctx_df.iterrows()]
    pos = {e["id"]: i for i, e in enumerate(ctx_events)}
    test_pos = [pos[int(i)] for i in test["id"]]

    tmpdir = tempfile.mkdtemp(prefix="heldout_")
    try:
        for s in range(args.seeds):
            seed = args.seed0 + s
            preds["TF-IDF+LR"].append(pred_tfidf_lr(pre, test, seed, args.use_text))
            if not args.skip_than:
                w = train_than(args.db, pre, seed, args.epochs, args.patience, args.blind,
                               args.no_spatial, tmpdir, args.verbose)
                preds["T-HAN"].append(predict_than(w, ctx_events, test_pos, args.blind, args.no_spatial))
                print(f"[benchmark] seed {seed}: T-HAN macro-F1={macro_f1(y, preds['T-HAN'][-1]):.3f}  "
                      f"TF-IDF+LR={macro_f1(y, preds['TF-IDF+LR'][-1]):.3f}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    if args.skip_than:
        preds.pop("T-HAN")
    than_name = "T-HAN" + (" (blind)" if args.blind else "") + (" (no spatial)" if args.no_spatial else "")
    if "T-HAN" in preds:
        preds[than_name] = preds.pop("T-HAN")

    tag = args.tag
    subsets = {"all": np.ones(len(test), bool),
               "structured": (test["source_category"] == "structured").to_numpy(),
               "unstructured": (test["source_category"] == "unstructured").to_numpy()}
    per_subset, boot_all, summaries = {}, {}, []
    for sub, mask in subsets.items():
        if mask.sum() < 5:
            print(f"[benchmark] subset {sub}: only {int(mask.sum())} test events — skipped")
            continue
        p_sub = {m: [p[mask] for p in pl] for m, pl in preds.items()}
        summ = summarise(y[mask], p_sub)
        summ.insert(0, "subset", sub)
        summaries.append(summ)
        boot = {}
        if than_name in p_sub:
            for m in ("Stored severity", "Stored severity+rules", "TF-IDF+LR"):
                boot[m] = paired_bootstrap(y[mask], p_sub[than_name], p_sub[m], args.n_boot)
        boot_all[sub] = boot
        per_subset[sub] = {
            "n_test": int(mask.sum()),
            "stored_severity_is": STORED_NAME[sub],
            "class_counts": {c: int((y[mask] == i).sum()) for i, c in enumerate(SEV_CLASSES)},
            "macro_f1": {m: {"mean": float(summ[summ.method == m].macro_f1_mean.iloc[0]),
                             "sd": float(summ[summ.method == m].macro_f1_sd.iloc[0])} for m in p_sub},
            "bootstrap_than_minus_baseline": boot,
        }
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(os.path.join(out, f"benchmark{tag}_per_class.csv"), index=False)
    pred_df = test[["id", "fetched_at", "source", "source_category", "severity_origin",
                    "event_type", "road_name"]].copy()
    pred_df["true"] = [SEV_CLASSES[i] for i in y]
    for m, pl in preds.items():
        pred_df[m] = [SEV_CLASSES[i] for i in pl[0]]
    pred_df.to_csv(os.path.join(out, f"benchmark{tag}_predictions.csv"), index=False)
    meta = {"cutoff": str(cutoff), "n_train_pool": int(len(pre)),
            "n_train_labelled": int(pre["train_label"].notna().sum()), "n_test": int(len(test)),
            "label_source": label_source, "test_verified_by": verified_by,
            "auto_labels": auto_labels, "n_seeds": args.seeds, "epochs": args.epochs,
            "context": args.context, "blind": args.blind, "no_spatial": args.no_spatial,
            "use_text": args.use_text, "tag": tag}
    res = {"meta": meta, "subsets": per_subset}
    write_json(os.path.join(out, f"benchmark{tag}.json"), res)
    tsub = args.table_subset if args.table_subset in per_subset else "all"
    meta_t = dict(meta, n_test=per_subset[tsub]["n_test"], subset=tsub)
    write_text(os.path.join(out, f"table_benchmark{tag}.tex"),
               to_latex(summary[summary.subset == tsub].drop(columns="subset"),
                        boot_all.get(tsub, {}), meta_t))
    write_text(os.path.join(out, f"table_benchmark{tag}_subsets.tex"),
               subsets_latex(per_subset, meta))
    for sub, r in per_subset.items():
        print(f"\nMacro-F1 on held-out test events — {sub} (n={r['n_test']}; "
              f"'Stored severity' = {r['stored_severity_is']}):")
        for m, v in r["macro_f1"].items():
            print(f"  {m:26s} {v['mean']:.3f} ± {v['sd']:.3f}")
        for m, b in r["bootstrap_than_minus_baseline"].items():
            print(f"  {than_name} − {m}: {b['diff']:+.3f}  95% CI [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]")
    if auto_labels:
        print("  NOTE: AutoLabelRules = 1.000 by construction (labels were produced by these rules).")
    return res


STORED_NAME = {"all": "Stored severity (TomTom mapping / LLM)",
               "structured": "TomTom magnitude mapping",
               "unstructured": "LLM (schema-constrained)"}


def subsets_latex(per_subset: dict, meta: dict) -> str:
    methods = list(next(iter(per_subset.values()))["macro_f1"].keys())
    subs = [s for s in ("all", "structured", "unstructured") if s in per_subset]
    rows = []
    for m in methods:
        row = [m.replace("&", r"\&")]
        for sname in subs:
            v = per_subset[sname]["macro_f1"].get(m)
            row.append("--" if v is None else
                       (f"{v['mean']:.3f} $\\pm$ {v['sd']:.3f}" if v["sd"] > 0 else f"{v['mean']:.3f}"))
        rows.append(row)
    cols = ["Method"] + [f"{sname.capitalize()} (n={per_subset[sname]['n_test']})" for sname in subs]
    note = ("`Stored severity' is the TomTom magnitude-of-delay mapping on structured events "
            "(TomTom incidents bypass the LLM) and the schema-constrained LLM output on "
            "unstructured events.")
    if meta["auto_labels"]:
        note += r" \textbf{Labels are rule-generated (auto\_rule); not an independent validation.}"
    return latex_table(pd.DataFrame(rows, columns=cols),
                       "Held-out macro-F$_1$ by source category.",
                       f"tab:benchmark{meta['tag']}_subsets", note=note,
                       col_align="l" + "c" * len(subs), escape=False)


def build_parser():
    ap = argparse.ArgumentParser(description="Held-out chronological severity benchmark")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--gold", default=None, help="gold.csv from experiments.annotation agree")
    ap.add_argument("--cutoff-date", default=None)
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--context", choices=["train+test", "test"], default="train+test")
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--no-spatial", action="store_true")
    ap.add_argument("--use-text", action="store_true", help="add raw_text to TF-IDF features")
    ap.add_argument("--skip-than", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--table-subset", choices=["all", "structured", "unstructured"], default="all",
                    help="subset shown in the per-class LaTeX table (all subsets go to *_subsets.tex)")
    ap.add_argument("--tag", default="", help="suffix for output file names, e.g. _gold, _blind")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=DEFAULT_OUT)
    return ap


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
