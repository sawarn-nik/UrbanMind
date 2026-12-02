"""
parse_pending.py — parse collected news/advisory items on your own machine
==========================================================================

The GitHub Actions collector (collect.py --mode raw) stores every new
unstructured item as `pending`. Run this script locally (manually, or each
morning via scripts/parse_daily.sh) to extract events from them with either

  * your Claude Code subscription  (--backend claude_cli --model haiku|sonnet|opus)
  * a local Ollama model           (--backend ollama --model llama3.2:3b)

It uses the deployed pipeline (api._process_articles: extraction → validation →
location resolution → confidence → duration → DB insert), so parsed events are
identical in form to the live app's, and it writes back to the same database
(DATABASE_URL, e.g. your Neon Postgres).

    cd app
    python parse_pending.py --backend claude_cli --model haiku
    python parse_pending.py --backend ollama --model llama3.2:3b --limit 50
    python parse_pending.py --dry-run          # list what is pending

Behaviour
---------
* Each event's `fetched_at` is set to when the item was published/collected
  (collection time minus the article's age at collection), not parse time.
* If the backend itself fails (CLI not logged in, usage limit, Ollama not
  running), the item stays `pending` (attempts += 1) and is retried next run.
  After --max-attempts failures it is marked `error`.
* `parsed_by` records backend:model:prompt-version for every item, and
  `drop_reason` why a dropped item produced no event (plan_or_announcement,
  out_of_area, not_transport, no_location, duplicate_of:<event id>, …).
* The same incident reported by several sites is stored once
  (api.find_cross_site_duplicate).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone


def main():
    ap = argparse.ArgumentParser(description="Parse pending collected items locally")
    ap.add_argument("--backend", choices=["claude_cli", "ollama"],
                    default=os.getenv("PARSE_BACKEND", "claude_cli"))
    ap.add_argument("--model", default=None,
                    help="claude_cli: haiku|sonnet|opus (default haiku); "
                         "ollama: model tag (default llama3.2:3b)")
    ap.add_argument("--limit", type=int, default=200, help="max items this run")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="only list pending items")
    args = ap.parse_args()

    # Backend env must be set BEFORE config / extractor are imported.
    if args.backend == "claude_cli":
        os.environ["LLM_BACKEND"] = "claude_cli"
        model = args.model or os.getenv("CLAUDE_CLI_MODEL", "haiku")
        os.environ["CLAUDE_CLI_MODEL"] = model
    else:
        os.environ["LLM_BACKEND"] = "ollama"
        model = args.model or os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        os.environ["OLLAMA_MODEL"] = model
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from llm.prompts import PROMPT_VERSION
    parsed_by = f"{args.backend}:{model}:{PROMPT_VERSION}"

    # Batch job that creates tables: prefer Neon's direct (unpooled) URL when present.
    os.environ.setdefault("USE_DIRECT_DB_URL", "true")
    from sqlalchemy import select, update, func
    from collect import seen_items, meta, ensure_columns
    from database.models import init_db, get_session, engine, TrafficEvent
    from llm.filter import parse_age_label_to_hours

    init_db()
    meta.create_all(engine)
    ensure_columns(engine)

    with engine.connect() as conn:
        rows = conn.execute(
            select(seen_items.c.key, seen_items.c.source, seen_items.c.title,
                   seen_items.c.payload, seen_items.c.first_seen, seen_items.c.attempts)
            .where(seen_items.c.outcome == "pending")
            .order_by(seen_items.c.first_seen)
            .limit(args.limit)).fetchall()
        total_pending = conn.execute(select(func.count()).select_from(seen_items)
                                     .where(seen_items.c.outcome == "pending")).scalar()

    print(f"[parse] {total_pending} pending; processing {len(rows)} with {parsed_by}")
    if args.dry_run:
        for r in rows:
            print(f"   {r.first_seen:%Y-%m-%d %H:%M}  {r.source:24} {(r.title or '')[:80]}")
        return

    if args.backend == "ollama":
        _check_ollama(model)

    import api                                   # deployed pipeline
    import llm.extractor as extractor
    from llm.claude_cli import ClaudeCLIError

    session = get_session()
    counts = {"event": 0, "dropped": 0, "retry": 0, "error": 0}
    t0 = time.time()
    try:
        for i, r in enumerate(rows, 1):
            article = json.loads(r.payload or "{}")
            extractor._llm_call_count = 0            # per-process cap is for live runs
            max_id_before = session.query(func.max(TrafficEvent.id)).scalar() or 0
            outcome, err, why = None, None, []
            try:
                produced = api._process_articles([article], session,
                                                 drop_log=why, dedupe_db=True)
                outcome = "event" if produced else "dropped"
            except ClaudeCLIError as e:
                session.rollback()
                err = str(e)
            except Exception as e:                   # e.g. Ollama connection refused
                session.rollback()
                err = f"{type(e).__name__}: {e}"

            if outcome == "event":
                # restore publication/collection time instead of parse time
                age_h = parse_age_label_to_hours(article.get("age_label", "")) or 0.0
                first_seen = r.first_seen
                if first_seen.tzinfo is None:
                    first_seen = first_seen.replace(tzinfo=timezone.utc)
                ts = (first_seen - timedelta(hours=age_h)).astimezone(timezone.utc).replace(tzinfo=None)
                session.query(TrafficEvent).filter(TrafficEvent.id > max_id_before) \
                       .update({TrafficEvent.fetched_at: ts}, synchronize_session=False)
                session.commit()

            now = datetime.now(timezone.utc)
            with engine.begin() as conn:
                if outcome:
                    conn.execute(update(seen_items).where(seen_items.c.key == r.key).values(
                        outcome=outcome, parsed_by=parsed_by, parsed_at=now,
                        attempts=(r.attempts or 0) + 1, last_error=None,
                        drop_reason=(why[0] if outcome == "dropped" and why else None)))
                    counts[outcome] += 1
                else:
                    attempts = (r.attempts or 0) + 1
                    final = attempts >= args.max_attempts
                    conn.execute(update(seen_items).where(seen_items.c.key == r.key).values(
                        outcome="error" if final else "pending",
                        attempts=attempts, last_error=(err or "")[:1000],
                        parsed_by=parsed_by))
                    counts["error" if final else "retry"] += 1
                    print(f"   ! {r.source}: {err[:160]}")
                    if "not found on PATH" in (err or "") or "Connection refused" in (err or ""):
                        print("[parse] backend unavailable — stopping; items stay pending")
                        break
            if i % 10 == 0:
                print(f"   … {i}/{len(rows)}  ({time.time() - t0:.0f}s)  {counts}")
    finally:
        session.close()

    print(f"[parse] done in {time.time() - t0:.0f}s: {counts}  (parsed_by={parsed_by})")


def _check_ollama(model: str):
    import urllib.request
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5) as r:
            tags = {m["name"] for m in json.load(r).get("models", [])}
    except Exception:
        sys.exit("[parse] Ollama is not running. Start the Ollama app (or `ollama serve`) and retry.")
    if model not in tags and f"{model}:latest" not in tags:
        sys.exit(f"[parse] Ollama model '{model}' not downloaded. Run: ollama pull {model}")


if __name__ == "__main__":
    main()
