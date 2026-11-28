#!/bin/bash
# Parse yesterday's/today's pending items on this machine.
# Usage:  scripts/parse_daily.sh                 (Claude Code, haiku)
#         PARSE_BACKEND=ollama PARSE_MODEL=llama3.2:3b scripts/parse_daily.sh
# Database: Neon URLs from .env.local in the repo root (written by `neon deploy`
# / `neon env pull`) are picked up automatically by app/config.py.
# Optional overrides (backend, model, limit) in scripts/parse.env.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f scripts/parse.env ] && { set -a; . scripts/parse.env; set +a; }
[ -f .env.local ] || [ -n "${DATABASE_URL:-}" ] || { echo "No .env.local (run: neon env pull) and no DATABASE_URL set"; exit 1; }
PY="${PYTHON:-.venv/bin/python}"
mkdir -p logs
LOG="logs/parse_$(date +%Y-%m-%d).log"
cd app
"../$PY" parse_pending.py --backend "${PARSE_BACKEND:-claude_cli}" \
    ${PARSE_MODEL:+--model "$PARSE_MODEL"} --limit "${PARSE_LIMIT:-300}" 2>&1 | tee -a "../$LOG"
