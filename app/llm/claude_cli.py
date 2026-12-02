"""
claude_cli.py — LLM backend that calls the local Claude Code CLI (`claude -p`)
===============================================================================

For LOCAL, user-triggered batch parsing only (app/parse_pending.py), using the
Claude Code subscription of the person running it. Not used by the deployed API
or by the GitHub Actions collector.

Each call:
  * renders the SAME system + human messages as the LangChain chain
    (llm/prompts.py TRAFFIC_PROMPT), so prompts are identical across backends;
  * asks for output validated against TrafficEventSchema via --json-schema;
  * runs with no tools, no MCP servers and no saved session.

Select with LLM_BACKEND=claude_cli; model alias via CLAUDE_CLI_MODEL
(default "haiku"; e.g. "sonnet" or "opus").
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
from typing import Optional

from llm.prompts import TRAFFIC_PROMPT
from llm.schema import TrafficEventSchema

CLAUDE_CLI_MODEL = os.getenv("CLAUDE_CLI_MODEL", "haiku")
CLAUDE_CLI_TIMEOUT_S = int(os.getenv("CLAUDE_CLI_TIMEOUT_S", "120"))


class ClaudeCLIError(RuntimeError):
    """The CLI itself failed (not installed, not logged in, limit reached, …).
    Distinct from 'the text contains no event' so callers can keep the item
    pending and retry later instead of discarding it."""


def _inline_refs(schema: dict) -> dict:
    """Inline Pydantic $defs/$ref so the schema is self-contained."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                return walk(copy.deepcopy(defs[name]))
            return {k: walk(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


def _all_required(schema: dict) -> dict:
    """Fields with Python defaults (needed by the non-LLM TomTom path) are
    optional in the Pydantic schema; for the LLM every field is required, so
    the model answers the scope checks explicitly instead of omitting them."""
    schema["required"] = list(schema.get("properties", {}))
    return schema


_SCHEMA_JSON = json.dumps(_all_required(_inline_refs(TrafficEventSchema.model_json_schema())))


def _messages(text: str) -> tuple[str, str]:
    msgs = TRAFFIC_PROMPT.format_messages(
        text=text,
        format_instructions="Return the result through the required structured output.",
    )
    system = "\n\n".join(m.content for m in msgs if m.type == "system")
    human = "\n\n".join(m.content for m in msgs if m.type != "system")
    return system, human


def extract_with_claude_cli(text: str, model: Optional[str] = None) -> Optional[TrafficEventSchema]:
    """
    Returns a validated TrafficEventSchema, or None if the model returned
    something that does not validate. Raises ClaudeCLIError when the CLI
    itself fails.
    """
    exe = shutil.which("claude")
    if not exe:
        raise ClaudeCLIError("`claude` CLI not found on PATH (install Claude Code and log in)")
    system, human = _messages(text)
    cmd = [
        exe, "-p",
        "--output-format", "json",
        "--json-schema", _SCHEMA_JSON,
        "--system-prompt", system,
        "--tools", "",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--model", model or CLAUDE_CLI_MODEL,
        human,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=CLAUDE_CLI_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        raise ClaudeCLIError(f"claude -p timed out after {CLAUDE_CLI_TIMEOUT_S}s") from e
    if proc.returncode != 0:
        raise ClaudeCLIError(f"claude -p exited {proc.returncode}: "
                             f"{(proc.stderr or proc.stdout)[:300]}")
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise ClaudeCLIError(f"unparseable CLI output: {proc.stdout[:200]}") from e
    if out.get("is_error"):
        raise ClaudeCLIError(f"claude -p error ({out.get('subtype')}): {str(out.get('result'))[:300]}")
    data = out.get("structured_output")
    if data is None:
        try:
            data = json.loads(out.get("result") or "")
        except Exception:
            return None
    try:
        return TrafficEventSchema.model_validate(data)
    except Exception as e:
        print(f"[ClaudeCLI] schema validation failed: {e}")
        return None
