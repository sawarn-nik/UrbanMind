"""
common.py — shared helpers for the journal-revision experiments.

Run every experiment from the app/ directory, e.g.
    python -m experiments.dataset_stats --db sqlite:///traffic_events.db
"""

from __future__ import annotations

import json
import math
import os
import pickle
import sys
from datetime import datetime
from typing import Iterable, Optional

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import numpy as np
import pandas as pd

DEFAULT_OUT = os.path.join(APP_DIR, "experiments", "out")
DEFAULT_DB = f"sqlite:///{os.path.join(APP_DIR, 'traffic_events.db')}"
SEV_CLASSES = ["low", "medium", "high"]
SEV_IDX = {s: i for i, s in enumerate(SEV_CLASSES)}

# ── Source categories ────────────────────────────────────────────────────────
# Structured = machine-generated feeds with fixed fields; unstructured = free text.
_STRUCTURED_PREFIXES = ("tomtom", "erail", "railway", "indian_rail", "openweather", "weather")


def source_category(source: Optional[str]) -> str:
    s = (source or "unknown").lower()
    return "structured" if s.startswith(_STRUCTURED_PREFIXES) else "unstructured"


# Origin of the stored `severity` column.  TomTom (and HERE) incidents bypass
# the LLM (llm/extractor.py → _direct_extract_tomtom): their severity is the
# TomTom magnitudeOfDelay mapped by ingestion/tomtom_fetcher._MAGNITUDE_SEVERITY
# {0,1: low, 2: medium, 3: high; 4 (closures/undefined): low}.  Only the other
# sources' severities are LLM predictions.
_MAPPED_SOURCES = {"tomtom_traffic": "tomtom_mapping", "here_traffic": "here_mapping"}


def severity_origin(source: Optional[str]) -> str:
    return _MAPPED_SOURCES.get((source or "").lower(), "llm")


def ensure_out(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def sqlite_path(db_url: str) -> str:
    if not db_url.startswith("sqlite:///"):
        raise ValueError("Only sqlite:/// URLs are supported by the experiments")
    return db_url[len("sqlite:///"):]


def load_events(db_url: str) -> pd.DataFrame:
    """All rows of traffic_events with parsed fetched_at (UTC-naive datetime)."""
    from sqlalchemy import create_engine
    eng = create_engine(db_url)
    df = pd.read_sql("SELECT * FROM traffic_events", eng)
    df["fetched_at"] = pd.to_datetime(df["fetched_at"], errors="coerce")
    df["source_category"] = df["source"].map(source_category)
    df["severity_origin"] = df["source"].map(severity_origin)
    for c in ("verified_by",):
        if c not in df.columns:
            df[c] = None
    return df


def event_dict(row) -> dict:
    """Row → event dict in the format used by hgnn.graph_builder and risk_model."""
    fa = row.get("fetched_at")
    fa = fa.to_pydatetime() if isinstance(fa, pd.Timestamp) and not pd.isna(fa) else None
    return {
        "id": int(row["id"]),
        "event_type": row.get("event_type") or "unknown",
        "severity": row.get("severity") or "low",
        "confidence": float(row["confidence"]) if row.get("confidence") is not None
                      and not pd.isna(row.get("confidence")) else 0.5,
        "road_name": row.get("road_name") if isinstance(row.get("road_name"), str) else None,
        "location": row.get("location") if isinstance(row.get("location"), str) else None,
        "source": row.get("source") or "unknown",
        "is_recent": True,
        "is_future_event": bool(row.get("is_future_event")) if row.get("is_future_event")
                           is not None and not pd.isna(row.get("is_future_event")) else False,
        "impact_duration_mins": int(row["impact_duration_mins"])
                                if row.get("impact_duration_mins") is not None
                                and not pd.isna(row.get("impact_duration_mins")) else 60,
        "lat": float(row["lat"]) if row.get("lat") is not None and not pd.isna(row.get("lat")) else None,
        "lon": float(row["lon"]) if row.get("lon") is not None and not pd.isna(row.get("lon")) else None,
        "fetched_at": fa,
        "fetched_ts": fa.timestamp() if fa else None,
    }


# ── Metrics ──────────────────────────────────────────────────────────────────

def confusion(y_true: Iterable[int], y_pred: Iterable[int], k: int = 3) -> np.ndarray:
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def prf_from_cm(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        r = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return {"precision": p, "recall": r, "f1": f,
            "support": cm.sum(1), "accuracy": tp.sum() / max(cm.sum(), 1),
            "macro_f1": float(f.mean())}


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, k: int = 3) -> float:
    return prf_from_cm(confusion(y_true, y_pred, k))["macro_f1"]


def bootstrap_ci(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo = np.percentile(values, 100 * (1 - level) / 2)
    hi = np.percentile(values, 100 * (1 + level) / 2)
    return float(lo), float(hi)


# ── LaTeX ────────────────────────────────────────────────────────────────────

def _tex_escape(x) -> str:
    s = str(x)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def latex_table(df: pd.DataFrame, caption: str, label: str, note: str = "",
                col_align: Optional[str] = None, escape: bool = True) -> str:
    cols = list(df.columns)
    align = col_align or ("l" + "r" * (len(cols) - 1))
    esc = _tex_escape if escape else str
    lines = [
        r"\begin{table}[pos=!htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\small",
        rf"\begin{{tabular}}{{@{{}}{align}@{{}}}}",
        r"\toprule",
        " & ".join(esc(c) for c in cols) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(esc(v) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(rf"\par\smallskip\footnotesize {note}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def write_text(path: str, text: str) -> None:
    with open(path, "w") as f:
        f.write(text)


def write_json(path: str, obj) -> None:
    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (datetime, pd.Timestamp)):
            return o.isoformat()
        return str(o)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)


# ── Graph / candidate routes (same edge-penalty method as route_engine) ──────

GRAPH_PATH = os.path.join(APP_DIR, "cache", "graph.pkl")
_GRAPH = {}

# Approximate landmark coordinates (lat, lon) — used only to pick OD nodes.
LANDMARKS = {
    "Howrah Station": (22.5839, 88.3428), "Sealdah": (22.5675, 88.3700),
    "Esplanade": (22.5646, 88.3510), "Sector V": (22.5726, 88.4339),
    "Park Street": (22.5530, 88.3520), "Gariahat": (22.5170, 88.3660),
    "Dum Dum": (22.6210, 88.3930), "Jadavpur": (22.4990, 88.3710),
    "Airport": (22.6547, 88.4467), "Behala": (22.4980, 88.3100),
    "Shyambazar": (22.6010, 88.3730), "New Town": (22.5800, 88.4700),
}
DEFAULT_OD_PAIRS = [
    ("Howrah Station", "Sector V"), ("Sealdah", "Airport"), ("Esplanade", "Jadavpur"),
    ("Park Street", "Dum Dum"), ("Gariahat", "Shyambazar"), ("Behala", "New Town"),
    ("Howrah Station", "Gariahat"), ("Jadavpur", "Sector V"), ("Shyambazar", "Park Street"),
    ("Airport", "Esplanade"), ("Dum Dum", "Behala"), ("New Town", "Sealdah"),
]


def load_graph(path: str = GRAPH_PATH):
    if path not in _GRAPH:
        with open(path, "rb") as f:
            _GRAPH[path] = pickle.load(f)
    return _GRAPH[path]


def od_list(od_csv: Optional[str] = None) -> list[dict]:
    """OD pairs as dicts {name, o_lat, o_lon, d_lat, d_lon}."""
    if od_csv:
        df = pd.read_csv(od_csv)
        return [dict(name=str(r.get("name", f"od{i}")), o_lat=r.o_lat, o_lon=r.o_lon,
                     d_lat=r.d_lat, d_lon=r.d_lon) for i, r in df.iterrows()]
    out = []
    for o, d in DEFAULT_OD_PAIRS:
        (ola, olo), (dla, dlo) = LANDMARKS[o], LANDMARKS[d]
        out.append(dict(name=f"{o} -> {d}", o_lat=ola, o_lon=olo, d_lat=dla, d_lon=dlo))
    return out


def k_routes(graph, o_lat, o_lon, d_lat, d_lon, k: int = 4, penalty: float = 5.0,
             min_divergence: float = 0.20, max_attempts: int = 24) -> list[list]:
    """
    Candidate node paths by iterative edge-weight penalisation — the method of
    routing/route_engine.get_k_routes (penalty 5 on used edges, weight=length,
    Jaccard divergence ≥ min_divergence).
    """
    import osmnx as ox
    src = ox.distance.nearest_nodes(graph, X=o_lon, Y=o_lat)
    dst = ox.distance.nearest_nodes(graph, X=d_lon, Y=d_lat)
    weights = {}  # (u, v, key) -> penalised length, avoids copying the graph

    def w(u, v, data):
        return min(weights.get((u, v, kk), d.get("length", 1.0)) for kk, d in data.items())

    import networkx as nx
    paths, seen = [], []
    for _ in range(max_attempts):
        if len(paths) >= k:
            break
        try:
            p = nx.shortest_path(graph, src, dst, weight=w)
        except nx.NetworkXNoPath:
            break
        es = frozenset(zip(p[:-1], p[1:]))
        if all(len(es & s) / max(len(es | s), 1) < 1 - min_divergence for s in seen):
            paths.append(p)
            seen.append(es)
        for u, v in zip(p[:-1], p[1:]):
            for kk, d in graph[u][v].items():
                weights[(u, v, kk)] = weights.get((u, v, kk), d.get("length", 1.0)) * penalty
    return paths


def path_coords(graph, nodes: list) -> list[tuple[float, float]]:
    return [(graph.nodes[n]["y"], graph.nodes[n]["x"]) for n in nodes]


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def candidate_routes_cached(out_dir: str, ods: list[dict], k: int = 4,
                            graph_path: str = GRAPH_PATH) -> list[dict]:
    """
    For each OD: list of routes {nodes, coords, road_times}.  Cached as JSON in
    out_dir/candidate_routes.json keyed by OD name and k.
    """
    from routing.risk_model import road_times_from_graph
    cache_file = os.path.join(out_dir, "candidate_routes.json")
    cache = {}
    if os.path.exists(cache_file):
        with open(cache_file) as f:
            cache = json.load(f)
    graph = None
    changed = False
    out = []
    for od in ods:
        key = f"{od['name']}|k={k}|{od['o_lat']:.4f},{od['o_lon']:.4f},{od['d_lat']:.4f},{od['d_lon']:.4f}"
        if key not in cache:
            graph = graph or load_graph(graph_path)
            paths = k_routes(graph, od["o_lat"], od["o_lon"], od["d_lat"], od["d_lon"], k=k)
            cache[key] = [{"nodes": [int(n) for n in p],
                           "coords": path_coords(graph, p),
                           "road_times": road_times_from_graph(graph, p)} for p in paths]
            changed = True
        out.append({"od": od, "routes": cache[key]})
    if changed:
        ensure_out(out_dir)
        with open(cache_file, "w") as f:
            json.dump(cache, f)
    return out
