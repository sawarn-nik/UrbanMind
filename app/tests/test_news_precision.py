"""Offline tests for prompt-v2 news precision rules (no network, no LLM)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm.schema import TrafficEventSchema


def _ev(**kw):
    base = dict(event_type="accident", transport_relevant=True, location="EM Bypass near Ruby",
                road_name="EM Bypass", severity="medium", confidence=0.8,
                reason="Bus hits divider on EM Bypass", in_study_area=True,
                is_plan_or_announcement=False)
    base.update(kw)
    return TrafficEventSchema(**base)


def test_drop_reasons():
    from llm.filter import drop_reason, is_valid_extracted_event
    assert drop_reason(_ev()) is None and is_valid_extracted_event(_ev())
    assert drop_reason(_ev(is_plan_or_announcement=True)) == "plan_or_announcement"
    assert drop_reason(_ev(in_study_area=False)) == "out_of_area"
    # backstop: the observed failure — model kept "VIP Road, Bhopal" in scope
    assert drop_reason(_ev(location="VIP Road, Bhopal", road_name="VIP Road")) == "out_of_area"
    assert drop_reason(_ev(transport_relevant=False)) == "not_transport"
    assert drop_reason(_ev(confidence=0.05)) == "low_confidence"
    # local roads named after other cities are not out of area
    assert drop_reason(_ev(location="Delhi Road, Dankuni")) is None
    assert drop_reason(_ev(location="Mumbai Kolkata Road to Andul")) is None
    assert drop_reason(_ev(location="Bihari Lal Road, Kolkata")) is None
    # structured feeds skip the backstop entirely (observed: 2 TomTom jams dropped)
    assert drop_reason(_ev(location="Bhopal Street"), source="tomtom_traffic") is None
    assert drop_reason(_ev(location="Bhopal Street"), source="rss_news") == "out_of_area"


def test_non_llm_path_defaults_stay_in_scope():
    # TomTom/HERE direct extraction never sets the scope fields
    ev = TrafficEventSchema(event_type="congestion", severity="low", confidence=0.8, reason="Jam")
    assert ev.in_study_area is True and ev.is_plan_or_announcement is False


def test_claude_schema_requires_scope_fields():
    from llm.claude_cli import _SCHEMA_JSON
    req = set(json.loads(_SCHEMA_JSON)["required"])
    assert {"in_study_area", "is_plan_or_announcement", "event_type"} <= req


def test_prompt_mentions_scope_and_version():
    from llm.prompts import SYSTEM_MESSAGE, PROMPT_VERSION
    assert PROMPT_VERSION == "p2"
    assert "in_study_area" in SYSTEM_MESSAGE and "is_plan_or_announcement" in SYSTEM_MESSAGE


def test_city_desk_source_is_kolkata_scoped_but_relevance_checked():
    from llm.filter import filter_articles
    mk = lambda t: {"title": t, "description": "", "source": "rss_kolkata_desk",
                    "age_label": "3h ago", "is_recent": True}
    kept, _ = filter_articles([mk("1 dies, 4 injured in two-wheeler accidents"),
                               mk("IIM Calcutta professor wins Mahalanobis Medal")], max_age_days=2)
    assert [a["title"] for a in kept] == ["1 dies, 4 injured in two-wheeler accidents"]


def test_cross_site_duplicate(tmp_path, monkeypatch):
    from datetime import datetime
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from database.models import Base, TrafficEvent
    import api
    eng = create_engine(f"sqlite:///{tmp_path/'t.db'}")
    Base.metadata.create_all(eng)
    s = sessionmaker(bind=eng)()
    s.add(TrafficEvent(source="rss_news", raw_text="x", event_type="accident", location="VIP Road near Kaikhali",
                       reason="Truck overturns on VIP Road near Kaikhali, traffic slow",
                       fetched_at=datetime.utcnow()))
    s.add(TrafficEvent(source="tomtom_traffic", raw_text="x", event_type="road_closure", location="Strand Road",
                       reason="Closed", fetched_at=datetime.utcnow()))
    s.commit()
    f = api.find_cross_site_duplicate
    assert f(s, "accident", "VIP Road, Kaikhali", "Truck overturned at Kaikhali on VIP Road") is not None
    assert f(s, "accident", "Park Circus seven-point crossing", "Bike hits bus") is None
    assert f(s, "protest", "VIP Road near Kaikhali", "Truck overturns") is None      # other type
    assert f(s, "road_closure", "Strand Road", "Closed") is None                       # TomTom ignored


def test_geocode_candidates():
    from api import _geocode_candidates as c
    assert c("VIP Road near Kaikhali")[:2] == ["Kaikhali", "VIP Road"]
    got = c("Airport approach road, Kolkata (Netaji Subhas Chandra Bose International Airport area)")
    assert "Netaji Subhas Chandra Bose International Airport" in got
    assert c("Kolkata") == []
