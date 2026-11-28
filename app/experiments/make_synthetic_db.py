"""
make_synthetic_db.py — SYNTHETIC test database for the experiment scripts.

!!! SYNTHETIC DATA — FOR TESTING THE SCRIPTS ONLY. NEVER REPORT RESULTS !!!
!!! COMPUTED ON THIS DATABASE IN THE PAPER.                              !!!

Creates a SQLite DB with the real `traffic_events` schema (database/models.py,
via SQLAlchemy metadata) and ~1500 events over ~60 days:
  * ~85% source 'tomtom_traffic' with TomTom-like raw_text
    ("HIGH SEVERITY Stationary traffic", "Queuing traffic", "Slow traffic",
     "Road Closure", "Roadworks"), coordinates near the road;
  * the rest RSS / news / scraper items with news-like text;
  * real Kolkata road names from app/cache/graph.pkl;
  * TomTom rows: severity from the magnitudeOfDelay mapping (NOT the LLM),
    " — HIGH SEVERITY" in the text iff severity = high, as in tomtom_fetcher;
  * news rows: "LLM" severity with noise;
  * verified_severity from auto_label.auto_label(), verified_by='auto_rule'.

Usage (from app/):
  python -m experiments.make_synthetic_db --db sqlite:///experiments/out/synthetic.db --n 1500
"""

from __future__ import annotations

import argparse
import os
import random
from datetime import datetime, timedelta

from experiments.common import APP_DIR, ensure_out, load_graph, sqlite_path

SOURCES_UNSTRUCT = [("google_news_rss", 0.05), ("newsapi", 0.03), ("kolkata_police_rss", 0.03),
                    ("kmc_waterlogging_rss", 0.02), ("kmrc_scraper", 0.02)]


def _named_roads(graph, n: int, rng: random.Random) -> list[tuple[str, float, float, str]]:
    """(name, lat, lon, highway) for a sample of named roads."""
    by_name = {}
    for u, v, d in graph.edges(data=True):
        name = d.get("name")
        if isinstance(name, list):
            name = name[0]
        if not name or name in by_name:
            continue
        hw = d.get("highway")
        hw = hw[0] if isinstance(hw, list) else hw
        lat = (graph.nodes[u]["y"] + graph.nodes[v]["y"]) / 2
        lon = (graph.nodes[u]["x"] + graph.nodes[v]["x"]) / 2
        by_name[name] = (name, lat, lon, hw or "unclassified")
    names = sorted(by_name)
    rng.shuffle(names)
    # make sure some major arterials (used by the labelling rules) are present
    majors = [nm for nm in names if any(k in nm.lower() for k in
              ("jawaharlal nehru", "strand road", "bidhan sarani", "diamond harbour",
               "rashbehari", "bypass", "vip road", "bridge", "flyover", "setu"))]
    pick = majors[: n // 5] + [nm for nm in names if nm not in majors][: n - len(majors[: n // 5])]
    return [by_name[nm] for nm in pick]


_MAGNITUDE_SEVERITY = {0: "low", 1: "low", 2: "medium", 3: "high"}  # ingestion/tomtom_fetcher.py


def _tomtom_event(rng, road):
    """
    TomTom rows bypass the LLM: severity = magnitudeOfDelay mapping, and the
    fetcher appends " — HIGH SEVERITY" to the text exactly when severity is high.
    """
    name, lat, lon, hw = road
    kind = rng.choices(["jam", "queue", "slow", "closure", "works"],
                       weights=[0.22, 0.25, 0.23, 0.2, 0.1])[0]
    delay = rng.choice([None, 1, 3, 5, 8, 12, 18, 25])
    dtxt = f" | Delay: ~{delay} minutes" if delay is not None else ""
    if kind == "jam":
        mag, desc, etype = rng.choices([3, 2], [0.85, 0.15])[0], "Stationary traffic", "congestion"
    elif kind == "queue":
        mag, desc, etype = rng.choices([2, 1], [0.7, 0.3])[0], "Queuing traffic", "congestion"
    elif kind == "slow":
        mag, desc, etype = rng.choices([1, 2], [0.85, 0.15])[0], "Slow traffic", "congestion"
    elif kind == "closure":
        mag, desc, etype = 4, "Road Closure; Closed", "road_closure"      # magnitude 4 → "low"
    else:
        mag, desc, etype = rng.choice([0, 1]), "Roadworks; Construction", "construction"
    sev = _MAGNITUDE_SEVERITY.get(mag, "low")
    title = f"[TomTom] {etype.replace('_', ' ').title()} — {name}" + (" — HIGH SEVERITY" if sev == "high" else "")
    raw = f"{title}. {desc} | From {name}{dtxt}"
    jitter = lambda: rng.uniform(-0.0015, 0.0015)
    return dict(source="tomtom_traffic", raw_text=raw, event_type=etype, severity=sev,
                road_name=name, location=name, lat=lat + jitter(), lon=lon + jitter(),
                location_source="coordinates", location_inferred=False,
                confidence=round(rng.uniform(0.75, 0.98), 3), is_future_event=False)


def _news_event(rng, road, source):
    name, lat, lon, hw = road
    kind = rng.choice(["waterlogging", "protest", "vip_movement", "accident",
                       "metro_disruption", "diversion"])
    future = kind in ("protest", "vip_movement", "diversion") and rng.random() < 0.5
    texts = {
        "waterlogging": f"Heavy rain leaves {name} waterlogged; knee-deep water reported near the crossing.",
        "protest": f"Rally planned on {name} tomorrow afternoon; police advise commuters to avoid the stretch.",
        "vip_movement": f"VIP movement: traffic on {name} to be regulated between 10 am and 12 noon.",
        "accident": f"Truck overturns on {name}, one lane blocked, long tailbacks.",
        "metro_disruption": f"Metro services disrupted; heavy crowding and diversion of buses towards {name}.",
        "diversion": f"Traffic diverted from {name} due to repair work, says Kolkata Traffic Police.",
    }
    llm = rng.choices(["low", "medium", "high"], [0.35, 0.4, 0.25])[0]
    located = rng.random() < 0.7
    return dict(source=source, raw_text=texts[kind], event_type=kind, severity=llm,
                road_name=name if located else None, location=name if located else "Kolkata",
                lat=(lat if located else None), lon=(lon if located else None),
                location_source="road_name" if located else "llm_inferred",
                location_inferred=not located,
                confidence=round(rng.uniform(0.45, 0.9), 3), is_future_event=future)


def build(db_url: str, n: int = 1500, days: int = 60, seed: int = 42, n_roads: int = 150) -> str:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from database.models import Base, TrafficEvent
    from auto_label import auto_label

    path = sqlite_path(db_url)
    ensure_out(os.path.dirname(os.path.abspath(path)))
    if os.path.exists(path):
        os.remove(path)
    eng = create_engine(db_url)
    Base.metadata.create_all(eng)
    sess = sessionmaker(bind=eng)()

    rng = random.Random(seed)
    roads = _named_roads(load_graph(), n_roads, rng)
    t0 = datetime(2026, 6, 1)
    rows = []
    sev_score = {"low": 2, "medium": 5, "high": 10}
    for i in range(n):
        road = rng.choice(roads)
        if rng.random() < 0.85:
            ev = _tomtom_event(rng, road)
        else:
            src = rng.choices([s for s, _ in SOURCES_UNSTRUCT], [w for _, w in SOURCES_UNSTRUCT])[0]
            ev = _news_event(rng, road, src)
        fetched = t0 + timedelta(seconds=rng.uniform(0, days * 86400))
        vs, rule = auto_label(ev["raw_text"], ev["event_type"], ev["road_name"], ev["severity"])
        rows.append(TrafficEvent(
            source=ev["source"], raw_text=ev["raw_text"], fetched_at=fetched,
            published_date=fetched.strftime("%d/%m/%y"),
            event_type=ev["event_type"], transport_relevant=True,
            location=ev["location"], location_inferred=ev["location_inferred"],
            location_source=ev["location_source"], road_name=ev["road_name"],
            reason=ev["raw_text"][:120], is_future_event=ev["is_future_event"],
            lat=ev["lat"], lon=ev["lon"], severity=ev["severity"],
            severity_score=sev_score[ev["severity"]], confidence=ev["confidence"],
            llm_confidence=ev["confidence"],
            verified_severity=vs,
            impact_duration_mins=rng.choice([30, 60, 120, 240]),
        ))
    sess.add_all(rows)
    sess.commit()
    sess.close()
    # verified_by / verified_at are not ORM columns: auto_label adds them by migration
    from sqlalchemy import text
    from auto_label import _migrate
    with eng.connect() as conn:
        _migrate(conn)            # commits internally
        conn.execute(text("UPDATE traffic_events SET verified_by='auto_rule', "
                          "verified_at=fetched_at WHERE verified_severity IS NOT NULL"))
        conn.commit()
    return path


def main():
    ap = argparse.ArgumentParser(description="Build a SYNTHETIC test DB (scripts testing only).")
    ap.add_argument("--db", default=f"sqlite:///{os.path.join(APP_DIR, 'experiments', 'out', 'synthetic.db')}")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    path = build(a.db, a.n, a.days, a.seed)
    print(f"[SYNTHETIC] wrote {a.n} synthetic events to {path} — DO NOT report results from this DB.")


if __name__ == "__main__":
    main()
