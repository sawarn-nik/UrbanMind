"""
collect.py — headless, scheduled data collector (journal revision)
===================================================================

Runs one collection pass without any route request, using the SAME fetch and
extraction code as the deployed API (api._fetch_citywide, api._process_articles),
so collected events are identical in form to what the app produces.

Default mode "raw" makes NO LLM calls: TomTom incidents become events directly,
and news/advisory items are stored as "pending" for parse_pending.py, which you
run on your own machine (local Ollama model or Claude Code CLI).

Designed for GitHub Actions every 15 min (.github/workflows/collect.yml) writing
to a free Postgres (Neon/Supabase) via DATABASE_URL, but also runs locally:

    cd app && python collect.py                 # one pass, uses .env / env vars
    cd app && python collect.py --dry-run       # fetch + dedup only, no LLM, no writes
    cd app && python collect.py --stats         # print collection statistics

What it adds on top of the API pipeline
---------------------------------------
1. Recency-scoped news queries (Google News `when:1d`). Without them the RSS
   feeds return mostly weeks-old articles that the 2-day age filter discards
   (measured 0/200 recent items vs ~17/day relevant with `when:1d`).
2. `seen_items` table: every fetched item is keyed (source + url, or
   source + normalised title/description). Repeats are NOT re-sent to the LLM
   and NOT re-inserted; instead first_seen / last_seen / n_seen are updated.
   For TomTom this records how long an incident stayed active (duration
   ground truth) instead of duplicating rows (the old DB had ~47% duplicates).
3. `weather_observations` table: one city-centre OpenWeatherMap reading per
   run with the WSI, giving a weather history for the rain analysis.
4. `collector_runs` table: per-run counts and errors, for monitoring.
5. Budget guard: at most --max-llm new unstructured items go to the LLM per
   run (TomTom items never use the LLM).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Batch job that creates tables: prefer Neon's direct (unpooled) URL when present.
os.environ.setdefault("USE_DIRECT_DB_URL", "true")

from sqlalchemy import (Column, DateTime, Float, Integer, MetaData, String, Table,
                        Text, select, func, update)

# ── Recency-scoped queries (Google News `when:1d`) ───────────────────────────
NEWS_QUERIES = [
    "Kolkata traffic", "Kolkata road closed", "Kolkata traffic advisory",
    "Kolkata waterlogging", "Kolkata accident", "Kolkata metro service",
    "Kolkata rally procession", "Kolkata diversion", "Kolkata flyover",
    "Howrah traffic", "Salt Lake traffic", "EM Bypass traffic",
    "Kolkata police traffic", "Kolkata rain traffic", "Kolkata bus strike",
    "Sealdah train", "Howrah station train", "Kolkata bridge closed",
    "VIP Road Kolkata", "Kolkata jam",
]
NEWS_WINDOW = os.getenv("COLLECT_NEWS_WINDOW", "when:1d")
KOLKATA_CENTRE = (22.5726, 88.3639)

meta = MetaData()

seen_items = Table(
    "seen_items", meta,
    Column("key", String(64), primary_key=True),
    Column("source", String(60), nullable=False),
    Column("title", Text),
    Column("url", Text),
    Column("first_seen", DateTime(timezone=True), nullable=False),
    Column("last_seen", DateTime(timezone=True), nullable=False),
    Column("n_seen", Integer, nullable=False, default=1),
    Column("outcome", String(20)),      # event / dropped / filtered / pending / error
    Column("payload", Text),            # raw article JSON (pending items, for later parsing)
    Column("parsed_by", String(80)),    # e.g. "claude_cli:haiku", "ollama:llama3.2:3b"
    Column("parsed_at", DateTime(timezone=True)),
    Column("attempts", Integer, default=0),
    Column("last_error", Text),
    Column("drop_reason", String(80)),  # why a parsed item gave no event (parse_pending.py)
)

weather_observations = Table(
    "weather_observations", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("observed_at", DateTime(timezone=True), nullable=False),
    Column("lat", Float), Column("lon", Float),
    Column("rain_1h", Float), Column("wind_speed", Float),
    Column("visibility", Float), Column("temp", Float),
    Column("condition", String(60)),
    Column("wsi", Float),               # [0, 10] paper scale
)

collector_runs = Table(
    "collector_runs", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("finished_at", DateTime(timezone=True)),
    Column("n_fetched", Integer), Column("n_new", Integer),
    Column("n_repeat", Integer), Column("n_llm", Integer),
    Column("n_events", Integer), Column("n_skipped_budget", Integer),
    Column("by_source", Text),          # JSON
    Column("errors", Text),
)


def ensure_columns(engine) -> None:
    """Add columns introduced after the tables were first created (idempotent)."""
    from sqlalchemy import inspect, text
    have = {c["name"] for c in inspect(engine).get_columns("seen_items")}
    if "drop_reason" not in have:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE seen_items ADD COLUMN drop_reason VARCHAR(80)"))


# ── Helpers ──────────────────────────────────────────────────────────────────

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())).strip()


def item_key(a: dict) -> str:
    """Stable identity of a fetched item across runs."""
    src = a.get("source", "")
    if src == "tomtom_traffic":
        # TomTom URLs/titles can change slightly between polls; key on
        # category + road + rounded position (≈100 m) instead.
        lat, lon = a.get("lat"), a.get("lon")
        pos = f"{round(float(lat), 3)},{round(float(lon), 3)}" if lat is not None and lon is not None else ""
        basis = f"tomtom|{a.get('_tomtom_category','')}|{_norm(a.get('_tomtom_road',''))}|{pos}"
    elif a.get("url"):
        basis = f"{src}|{a['url'].split('?')[0]}"
    else:
        basis = f"{src}|{_norm(a.get('title',''))}|{_norm(a.get('description',''))[:200]}"
    return hashlib.sha1(basis.encode()).hexdigest()


def fetch_news_recent(max_items: int = 10) -> list[dict]:
    from ingestion.rss_fetcher import fetch_rss_for_query
    out = []
    for q in NEWS_QUERIES:
        try:
            for i in fetch_rss_for_query(f"{q} {NEWS_WINDOW}", max_items=max_items):
                out.append({
                    "title": i.get("title", ""), "description": i.get("description", ""),
                    "url": i.get("link", ""), "source": "rss_news",
                    "age_label": i.get("age_label", "unknown date"),
                    "is_recent": i.get("is_recent", True),
                    "_road": "Kolkata (news)",
                })
        except Exception as e:
            print(f"  [collect] news query failed '{q}': {e}")
        time.sleep(0.3)
    return out


# Kolkata city sections of national newspapers. They carry local incidents
# (accidents, blockades, closures) that rarely reach the Google News queries,
# and need no "Kolkata" keyword in the headline to be in scope.
CITY_DESK_FEEDS = {
    "toi_kolkata":   "https://timesofindia.indiatimes.com/rssfeeds/-2128830821.cms",
    "ie_kolkata":    "https://indianexpress.com/section/cities/kolkata/feed/",
    "hindu_kolkata": "https://www.thehindu.com/news/cities/kolkata/feeder/default.rss",
}


def fetch_city_desks(max_items: int = 60) -> list[dict]:
    from ingestion.rss_fetcher import fetch_rss
    out = []
    for name, url in CITY_DESK_FEEDS.items():
        try:
            for i in fetch_rss(url, max_items=max_items):
                out.append({
                    "title": i.get("title", ""), "description": i.get("description", ""),
                    "url": i.get("link", ""), "source": "rss_kolkata_desk",
                    "age_label": i.get("age_label", "unknown date"),
                    "is_recent": i.get("is_recent", True),
                    "_road": "Kolkata (city desk)", "_feed": name,
                })
        except Exception as e:
            print(f"  [collect] city desk '{name}' failed: {e}")
    return out


def fetch_tomtom_all(max_items: int) -> list[dict]:
    """TomTom incidents for the whole bounding box (same field mapping as api._fetch_citywide)."""
    from config import ENABLE_TOMTOM, TOMTOM_API_KEY
    if not (ENABLE_TOMTOM and TOMTOM_API_KEY):
        return []
    from ingestion.tomtom_fetcher import fetch_tomtom_incidents
    out = []
    for i in fetch_tomtom_incidents(max_items=max_items):
        out.append({
            "title": i["title"], "description": i["description"],
            "url": i.get("url", ""), "tomtom_url": i.get("tomtom_url", ""),
            "source": "tomtom_traffic", "age_label": i["age_label"],
            "is_recent": i["is_recent"], "lat": i.get("lat"), "lon": i.get("lon"),
            "_tomtom_road": i.get("_tomtom_road", ""),
            "_tomtom_category": i.get("_tomtom_category", ""),
            "_tomtom_severity": i.get("_tomtom_severity", "low"),
            "_road": i.get("_tomtom_road") or "Kolkata (TomTom)",
        })
    return out


def record_weather(conn) -> dict | None:
    from config import OPENWEATHER_API_KEY
    if not OPENWEATHER_API_KEY:
        return None
    try:
        from weather.route_weather import fetch_weather
        from weather.weather_risk import compute_weather_risk
        w = fetch_weather(*KOLKATA_CENTRE)
        if not w:
            return None
        wsi = compute_weather_risk(w)["wsi"] * 10.0
        row = dict(observed_at=datetime.now(timezone.utc), lat=KOLKATA_CENTRE[0],
                   lon=KOLKATA_CENTRE[1], rain_1h=w.get("rain_1h"),
                   wind_speed=w.get("wind_speed"), visibility=w.get("visibility"),
                   temp=w.get("temp"), condition=str(w.get("condition", ""))[:60], wsi=wsi)
        conn.execute(weather_observations.insert().values(**row))
        return row
    except Exception as e:
        print(f"  [collect] weather failed: {e}")
        return None


# ── Main pass ────────────────────────────────────────────────────────────────

_PROBE_TEXT = ("Kolkata Police: Strand Road will remain closed from 8 am to 2 pm on "
               "Sunday due to a procession; vehicles diverted via Brabourne Road.")


def llm_healthy() -> tuple[bool, str]:
    """
    One known-positive extraction. If it fails (quota, auth, model removed),
    unstructured items are left unseen for a later run instead of being
    recorded as "dropped" — otherwise an LLM outage would silently discard data.
    """
    try:
        from llm.extractor import extract_event
        ev = extract_event(_PROBE_TEXT, article={"source": "probe", "title": _PROBE_TEXT})
        if ev is None:
            return False, "LLM probe returned no event (check LLM_BACKEND / key / model)"
        return True, ""
    except Exception as e:
        return False, f"LLM probe failed: {e}"


def run_once(max_llm: int = 40, dry_run: bool = False, mode: str = "raw") -> dict:
    """
    mode="raw"  (default, GitHub Actions): TomTom → events (no LLM);
                 unstructured items that pass the pre-filter are stored with
                 outcome="pending" and their full payload, to be parsed later
                 on a local machine by parse_pending.py. No LLM call at all.
    mode="live": unstructured items are extracted immediately with the
                 configured LLM backend (needs a working LLM key).
    """
    import api                                   # reuses the deployed pipeline
    from database.models import init_db, get_session, engine

    started = datetime.now(timezone.utc)
    errors: list[str] = []
    init_db()
    meta.create_all(engine)

    # 1. Fetch (citywide sources incl. TomTom, scrapers, city RSS) + recent news
    articles = []
    try:
        articles += fetch_tomtom_all(int(os.getenv("COLLECT_TOMTOM_MAX", "200")))
    except Exception as e:
        errors.append(f"tomtom: {e}")
    try:
        articles += api._fetch_citywide(skip_tomtom=True)
    except Exception as e:
        errors.append(f"citywide: {e}")
    try:
        articles += fetch_news_recent()
    except Exception as e:
        errors.append(f"news: {e}")

    try:
        articles += fetch_city_desks()
    except Exception as e:
        errors.append(f"city_desks: {e}")

    # in-run dedup by key
    by_key: dict[str, dict] = {}
    for a in articles:
        by_key.setdefault(item_key(a), a)

    # 2. Split into new vs repeat using seen_items
    now = datetime.now(timezone.utc)
    with engine.begin() as conn:
        keys = list(by_key)
        known = set()
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            known |= {r[0] for r in conn.execute(
                select(seen_items.c.key).where(seen_items.c.key.in_(chunk)))}
        if known and not dry_run:
            conn.execute(update(seen_items)
                         .where(seen_items.c.key.in_(list(known)))
                         .values(last_seen=now, n_seen=seen_items.c.n_seen + 1))
        if not dry_run:
            record_weather(conn)

    new = [(k, a) for k, a in by_key.items() if k not in known]

    # Same pre-LLM filter as the API (age ≤ 2 days, Kolkata scope, transport
    # relevance). Items failing it are recorded as seen ("filtered") so they are
    # never reconsidered, and never cost an LLM call.
    from llm.filter import filter_articles
    kept, fstats = filter_articles([a for _, a in new], max_age_days=2)
    kept_ids = {id(a) for a in kept}
    filtered = [(k, a) for k, a in new if id(a) not in kept_ids]
    new = [(k, a) for k, a in new if id(a) in kept_ids]
    if filtered and not dry_run:
        with engine.begin() as conn:
            for k, a in filtered:
                conn.execute(seen_items.insert().values(
                    key=k, source=a.get("source", ""), title=(a.get("title") or "")[:500],
                    url=a.get("url"), first_seen=now, last_seen=now, n_seen=1,
                    outcome="filtered"))

    # Priority within the LLM budget: TomTom (no LLM) → fresh news → official
    # advisories / scrapers → generic city feeds.
    _prio = {"tomtom_traffic": 0, "rss_news": 1, "rss_kolkata_desk": 1, "rss_city": 3}
    new.sort(key=lambda ka: _prio.get(ka[1].get("source"), 2))

    llm_ok, llm_err = (True, "")
    if not dry_run and mode == "live" and any(a.get("source") != "tomtom_traffic" for _, a in new):
        llm_ok, llm_err = llm_healthy()
        if not llm_ok:
            errors.append(llm_err)
            print(f"  [collect] {llm_err} — unstructured items kept for a later run")

    n_llm = n_events = n_skipped = 0
    by_source: dict[str, dict] = {}
    session = None if dry_run else get_session()
    try:
        for k, a in new:
            src = a.get("source", "")
            stats = by_source.setdefault(src, {"new": 0, "events": 0})
            stats["new"] += 1
            outcome = "dry_run"
            if not dry_run:
                uses_llm = src != "tomtom_traffic"
                if uses_llm and mode == "raw":
                    with engine.begin() as conn:
                        conn.execute(seen_items.insert().values(
                            key=k, source=src, title=(a.get("title") or "")[:500],
                            url=a.get("url"), first_seen=now, last_seen=now, n_seen=1,
                            outcome="pending", attempts=0,
                            payload=json.dumps(a, default=str)))
                    stats["pending"] = stats.get("pending", 0) + 1
                    continue
                if uses_llm and (not llm_ok or n_llm >= max_llm):
                    # leave it unseen so a later run picks it up
                    n_skipped += 1
                    continue
                try:
                    produced = api._process_articles([a], session)
                    if uses_llm:
                        n_llm += 1
                    outcome = "event" if produced else "dropped"
                    if produced:
                        n_events += len(produced)
                        stats["events"] += len(produced)
                except Exception as e:
                    session.rollback()
                    outcome = "error"
                    errors.append(f"{src}: {e}")
                with engine.begin() as conn:
                    conn.execute(seen_items.insert().values(
                        key=k, source=src, title=(a.get("title") or "")[:500],
                        url=a.get("url"), first_seen=now, last_seen=now,
                        n_seen=1, outcome=outcome))
    finally:
        if session is not None:
            session.close()

    summary = dict(
        started_at=started, finished_at=datetime.now(timezone.utc),
        n_fetched=len(articles), n_new=len(new) + len(filtered), n_repeat=len(known),
        n_llm=n_llm, n_events=n_events, n_skipped_budget=n_skipped,
        by_source=json.dumps({**by_source, "_prefilter": fstats}), errors="\n".join(errors)[:4000] or None,
    )
    if not dry_run:
        with engine.begin() as conn:
            conn.execute(collector_runs.insert().values(**summary))
    return summary


def print_stats():
    from database.models import engine
    meta.create_all(engine)
    with engine.connect() as conn:
        def q(sql):
            from sqlalchemy import text
            return conn.execute(text(sql)).fetchall()
        print("runs:", q("SELECT COUNT(*), MIN(started_at), MAX(started_at) FROM collector_runs")[0])
        print("events by source:")
        for r in q("SELECT source, COUNT(*) FROM traffic_events GROUP BY source ORDER BY 2 DESC"):
            print(f"   {r[0]:28} {r[1]}")
        print("pending (waiting for parse_pending.py):",
              q("SELECT COUNT(*) FROM seen_items WHERE outcome = 'pending'")[0][0])
        print("seen items by outcome:")
        for r in q("SELECT source, outcome, COUNT(*) FROM seen_items GROUP BY source, outcome ORDER BY 1, 2"):
            print(f"   {r[0]:28} {str(r[1]):15} {r[2]}")
        print("weather observations:", q("SELECT COUNT(*), MAX(wsi) FROM weather_observations")[0])
        last = q("SELECT started_at, n_fetched, n_new, n_llm, n_events, errors FROM collector_runs "
                 "ORDER BY id DESC LIMIT 5")
        print("last runs (started, fetched, new, llm, events, errors):")
        for r in last:
            print("  ", r[0], r[1], r[2], r[3], r[4], (r[5] or "")[:80])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--max-llm", type=int, default=int(os.getenv("COLLECT_MAX_LLM", "40")))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--mode", choices=["raw", "live"], default=os.getenv("COLLECT_MODE", "raw"),
                    help="raw: store unstructured items for local parsing (default); live: extract now")
    args = ap.parse_args()
    if args.stats:
        print_stats()
        return
    try:
        s = run_once(max_llm=args.max_llm, dry_run=args.dry_run, mode=args.mode)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    print(f"[collect] fetched={s['n_fetched']} new={s['n_new']} repeat={s['n_repeat']} "
          f"llm={s['n_llm']} events={s['n_events']} skipped_budget={s['n_skipped_budget']}")
    print(f"[collect] by source: {s['by_source']}")
    if s["errors"]:
        print(f"[collect] errors:\n{s['errors']}")


if __name__ == "__main__":
    main()
