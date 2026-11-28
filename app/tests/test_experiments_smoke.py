"""
Smoke tests for app/experiments (SYNTHETIC data, no network).
Run from app/:   python -m pytest tests/test_experiments_smoke.py -q
T-HAN training is marked `slow` (deselect with -m "not slow").
"""
import json
import os
import sys
import types

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

import numpy as np
import pandas as pd
import pytest

from experiments import (annotation, dataset_stats, flow_groundtruth, heldout_benchmark,
                         make_synthetic_db, sensitivity)
from experiments.common import severity_origin, source_category

GRAPH = os.path.join(APP, "cache", "graph.pkl")
needs_graph = pytest.mark.skipif(not os.path.exists(GRAPH), reason="cached graph missing")


@pytest.fixture(scope="module")
def syn_db(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    url = f"sqlite:///{d / 'syn.db'}"
    make_synthetic_db.build(url, n=400, days=20, seed=1, n_roads=60)
    return url, d


def test_categories():
    assert source_category("tomtom_traffic") == "structured"
    assert source_category("google_news_rss") == "unstructured"
    assert severity_origin("tomtom_traffic") == "tomtom_mapping"
    assert severity_origin("kolkata_police_rss") == "llm"


@needs_graph
def test_synthetic_tomtom_severity_follows_magnitude(syn_db):
    from experiments.common import load_events
    df = load_events(syn_db[0])
    tt = df[df.source == "tomtom_traffic"]
    # fetcher writes HIGH SEVERITY into the text iff mapped severity is high
    assert ((tt.raw_text.str.contains("HIGH SEVERITY")) == (tt.severity == "high")).all()
    assert (tt[tt.event_type == "road_closure"].severity == "low").all()   # magnitude 4 → low
    assert set(df.verified_by.dropna()) == {"auto_rule"}


@needs_graph
def test_dataset_stats(syn_db):
    from experiments.common import load_events
    st = dataset_stats.compute(load_events(syn_db[0]))
    assert st["n_events"] == 400
    assert st["n_llm_processed"] == st["severity_origin"]["llm"] < 400
    assert r"\label{tab:dataset}" in dataset_stats.latex(st)


@needs_graph
def test_annotation_roundtrip(syn_db, tmp_path):
    s = annotation.export(syn_db[0], 60, str(tmp_path))
    a = pd.read_csv(tmp_path / "annotator_A.csv")
    b = pd.read_csv(tmp_path / "annotator_B.csv")
    assert len(a) == len(b) == 60 and set(a.id) == set(b.id)
    assert "severity" not in a.columns and "event_type" not in a.columns   # labels withheld
    assert list(a.id) != list(b.id)                                         # different order
    rng = np.random.default_rng(0)
    for df, name in ((a, "A"), (b, "B")):
        df["gold_severity"] = rng.choice(["low", "medium", "high"], len(df))
        df["gold_event_type"] = "congestion"
        df["location_correct"] = "yes"
        df.to_csv(tmp_path / f"f_{name}.csv", index=False)
    r = annotation.agree(str(tmp_path / "f_A.csv"), str(tmp_path / "f_B.csv"), str(tmp_path))
    assert -1 <= r["gold_severity"]["cohen_kappa"] <= 1
    assert (tmp_path / "gold.csv").exists() and (tmp_path / "table_agreement.tex").exists()


def _bench_args(db, out, **kw):
    a = heldout_benchmark.build_parser().parse_args(
        ["--db", db, "--out", str(out), "--seeds", "1", "--n-boot", "50", "--epochs", "15",
         "--patience", "5"])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


@needs_graph
def test_benchmark_chronological_no_leak_baselines_only(syn_db, tmp_path):
    db = syn_db[0]
    _, pre, test, cutoff, *_ = heldout_benchmark.prepare(db, None, None, 0.7)
    assert pre.fetched_at.max() < cutoff <= test.fetched_at.min()
    assert not set(pre.id) & set(test.id)
    r = heldout_benchmark.run(_bench_args(db, tmp_path, skip_than=True, tag="_t"))
    assert r["subsets"]["all"]["macro_f1"]["AutoLabelRules"]["mean"] == pytest.approx(1.0)
    assert r["subsets"]["structured"]["stored_severity_is"] == "TomTom magnitude mapping"
    assert (tmp_path / "table_benchmark_t_subsets.tex").exists()


@pytest.mark.slow
@needs_graph
def test_benchmark_than_trains_on_train_only(syn_db, tmp_path):
    r = heldout_benchmark.run(_bench_args(syn_db[0], tmp_path, tag="_than"))
    assert "T-HAN" in r["subsets"]["all"]["macro_f1"]
    assert "T-HAN" in json.load(open(tmp_path / "benchmark_than.json"))["subsets"]["all"]["macro_f1"]


@needs_graph
def test_sensitivity_vectorised_matches_risk_model(syn_db, tmp_path):
    from experiments.common import candidate_routes_cached, load_events, od_list
    from routing.risk_model import DEFAULT_PARAMS
    cand = candidate_routes_cached(str(tmp_path), od_list()[:2], k=3)
    wins = sensitivity.event_windows(load_events(syn_db[0]), 24.0, 3, 3)
    scen = sensitivity.build_scenarios(wins, cand, 200)
    assert scen
    assert sensitivity.check_against_reference(scen, DEFAULT_PARAMS, wsi=6.0) < 1e-9
    base = [sensitivity.evaluate(sc, DEFAULT_PARAMS) for sc in scen]
    same = sensitivity.compare(scen, base, DEFAULT_PARAMS, None)
    assert same["decision_change_rate"] == 0 and same["mean_kendall_tau"] == pytest.approx(1.0)
    df = sensitivity.oat(scen, base, DEFAULT_PARAMS, None)
    assert set(df.parameter) == set(sensitivity.PARAMS_OAT)
    assert (df[df.parameter == "w_hgnn"].decision_change_rate == 0).all()   # inert offline


def test_flow_sample_points_preserve_length():
    c = [(22.5 + i * 0.001, 88.3) for i in range(30)]
    p = flow_groundtruth.sample_points(c, 400)
    from experiments.common import haversine_m
    total = sum(haversine_m(*c[i], *c[i + 1]) for i in range(len(c) - 1))
    assert sum(x[2] for x in p) == pytest.approx(total)


def test_flow_evaluate_synthetic(tmp_path):
    db = flow_groundtruth.make_synthetic_results(str(tmp_path / "f.db"), n_ticks=8, n_od=3)
    r = flow_groundtruth.evaluate(db, str(tmp_path), lag=1, n_boot=100)
    assert r["n_instances"] == 7 * 3 + 3 or r["n_instances"] == 24   # last tick falls back to lag 0
    for m in flow_groundtruth.METHODS:
        assert r["methods"][m]["mean_regret_min"] >= 0
    assert (tmp_path / "table_flow.tex").exists() and (tmp_path / "fig_flow.png").exists()


@needs_graph
def test_flow_collect_offline(syn_db, tmp_path, monkeypatch):
    """One collection pass with a fake HTTP session (no TomTom call)."""
    calls = {"n": 0}

    class FakeResp:
        status_code = 200

        def json(self):
            return {"flowSegmentData": {"currentSpeed": 20, "freeFlowSpeed": 30,
                                        "confidence": 0.9, "roadClosure": False}}

    class FakeSession:
        def get(self, url, timeout=0):
            calls["n"] += 1
            return FakeResp()

    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(Session=FakeSession))
    monkeypatch.setenv("TOMTOM_API_KEY", "dummy")
    od = tmp_path / "od.csv"
    pd.DataFrame([{"name": "Esplanade -> Sealdah", "o_lat": 22.5646, "o_lon": 88.3510,
                   "d_lat": 22.5675, "d_lon": 88.3700}]).to_csv(od, index=False)
    args = types.SimpleNamespace(db=syn_db[0], results=str(tmp_path / "flow.db"), od=str(od), k=2,
                                 interval=0.0, duration=0.0005, spacing_m=400.0,
                                 event_window_h=1e6, max_calls=40)
    flow_groundtruth.collect(args)
    import sqlite3
    con = sqlite3.connect(args.results)
    assert con.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] >= 2
    assert con.execute("SELECT COUNT(*) FROM flow").fetchone()[0] > 0
    assert 0 < calls["n"] <= 40                                   # budget respected
