"""Offline tests for the collector keys and the Claude CLI backend (no network, no CLI calls)."""
import json
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest


def test_item_key_stable_and_source_specific():
    from collect import item_key
    a = {"source": "rss_news", "url": "https://x.org/a?utm=1", "title": "T"}
    b = {"source": "rss_news", "url": "https://x.org/a?utm=2", "title": "T changed"}
    assert item_key(a) == item_key(b)                       # query string ignored
    tt1 = {"source": "tomtom_traffic", "_tomtom_category": "jam", "_tomtom_road": "AJC Bose Road",
           "lat": 22.54321, "lon": 88.35111, "title": "Queuing traffic"}
    tt2 = dict(tt1, title="Queuing traffic, 3 min delay", lat=22.54319)
    assert item_key(tt1) == item_key(tt2)                   # same incident across polls
    assert item_key(dict(tt1, _tomtom_road="Strand Road")) != item_key(tt1)


def test_claude_cli_schema_is_self_contained():
    from llm.claude_cli import _SCHEMA_JSON, _messages
    schema = json.loads(_SCHEMA_JSON)
    assert "$ref" not in _SCHEMA_JSON and "$defs" not in schema
    assert {"event_type", "severity", "confidence", "reason"} <= set(schema["properties"])
    system, human = _messages("Strand Road closed")
    assert "Strand Road closed" in human and len(system) > 500


def test_claude_cli_parses_structured_output(monkeypatch):
    import llm.claude_cli as cc
    payload = {"type": "result", "is_error": False, "structured_output": {
        "event_type": "road_closure", "transport_relevant": True, "location": "Strand Road",
        "location_inferred": False, "location_source": "direct", "road_name": "Strand Road",
        "severity": "high", "confidence": 0.9, "reason": "Closed for procession",
        "time_mentioned": "8 am to 2 pm", "is_future_event": True}}
    monkeypatch.setattr(cc.shutil, "which", lambda _: "/usr/bin/claude")
    monkeypatch.setattr(cc.subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        returncode=0, stdout=json.dumps(payload), stderr=""))
    ev = cc.extract_with_claude_cli("x")
    assert ev.event_type.value == "road_closure" and ev.severity.value == "high"


def test_claude_cli_failure_raises_not_none(monkeypatch):
    import llm.claude_cli as cc
    monkeypatch.setattr(cc.shutil, "which", lambda _: "/usr/bin/claude")
    monkeypatch.setattr(cc.subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        returncode=1, stdout="", stderr="usage limit reached"))
    with pytest.raises(cc.ClaudeCLIError):
        cc.extract_with_claude_cli("x")
    monkeypatch.setattr(cc.shutil, "which", lambda _: None)
    with pytest.raises(cc.ClaudeCLIError):
        cc.extract_with_claude_cli("x")
