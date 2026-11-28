# Data collection for the journal study

Two parts:

| Part | Where | How often | What it does | LLM |
|---|---|---|---|---|
| **Collect** | GitHub Actions (`.github/workflows/collect.yml` → `app/collect.py --mode raw`) | every 30 min | TomTom incidents → events; weather reading; raw news/advisory items saved as `pending` | none |
| **Parse** | your Mac (`scripts/parse_daily.sh` → `app/parse_pending.py`) | once a day (manual or 09:00 via launchd) | extracts events from `pending` items with Claude Code or a local Ollama model | Claude Code subscription **or** local Ollama |

Everything is stored in one Postgres database (free Neon tier).

## One-time setup

### 1. Database (Neon, free) — already done
The repo is linked to Neon project `nameless-sea-17890439`, branch `production` (`.neon`, `neon.ts`).
`neon deploy` (or `neon env pull`) writes `DATABASE_URL` (pooled) and `DATABASE_URL_UNPOOLED`
(direct) to `.env.local`, which `app/config.py` loads automatically. The web API uses the pooled
URL; `collect.py` and `parse_pending.py` use the direct one because they create tables.

### 2. GitHub secrets
Repository → Settings → Secrets and variables → Actions → *New repository secret*:

| Secret | Value |
|---|---|
| `DATABASE_URL` | value of `DATABASE_URL` in `.env.local` |
| `DATABASE_URL_UNPOOLED` | value of `DATABASE_URL_UNPOOLED` in `.env.local` |
| `TOMTOM_API_KEY` | TomTom key |
| `OPENWEATHER_API_KEY` | OpenWeatherMap key |
| `NEWS_API_KEY` | (optional) NewsAPI key |

Then *Actions* tab → **collect-data** → *Run workflow* once and check the log ends with
`[collect] fetched=… new=… events=…`.

### 3. Your Mac
```bash
cd UrbanMind
python3.11 -m venv .venv
.venv/bin/pip install -r req.txt -r requirements-collect.txt -r requirements-local.txt
neon env pull                                      # (re)writes .env.local with the Neon URLs
```
**Claude Code backend** (default): make sure `claude` works in a terminal and you are logged in.
**Ollama backend** (optional, fully local): install from <https://ollama.com>, then `ollama pull llama3.2:3b`
and set `PARSE_BACKEND=ollama`, `PARSE_MODEL=llama3.2:3b` in `scripts/parse.env`.

## Daily use
```bash
scripts/parse_daily.sh                                # parse everything pending
cd app && ../.venv/bin/python parse_pending.py --dry-run   # just list what is waiting
cd app && ../.venv/bin/python collect.py --stats           # collection statistics
```
Optional morning schedule: follow the comments in `scripts/com.urbanmind.parse-daily.plist`.

## Notes
- **Keep one parser model for the whole study** (`parsed_by` is recorded per item). To compare models,
  re-parse a copy of the data rather than mixing models in the main dataset.
- If Claude Code hits a usage limit or Ollama is not running, items **stay pending** and are retried next run.
- Event `fetched_at` = collection time − article age, not parse time.
- GitHub disables scheduled workflows after 60 days without repository activity: push any commit
  (or re-enable the workflow in the Actions tab) at least every ~50 days.
- Collection cost: ~96 TomTom calls/day (2 per run), well inside the free tier.
