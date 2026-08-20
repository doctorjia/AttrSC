"""Regression tests for the complete, type-aware Tier 1 gate."""
from __future__ import annotations

import numpy as np

from attrsc.cache.attrsc import AttrSC
from attrsc.cache.entry import AttrPayload, CacheEntry
from attrsc.decompose.rule_based import parse_ts_range
from attrsc.decompose.schema import (
    AttrType,
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    RawSubGoal,
    SemanticSubGoal,
    TimeSubGoal,
)


def _entry() -> CacheEntry:
    return CacheEntry(query="cached", answer="answer", query_embedding=np.ones(4))


def _payload(value, raw_text: str = "") -> AttrPayload:
    return AttrPayload(value=value, raw_text=raw_text, embedding=np.ones(4))


def test_entity_and_category_are_not_conflated() -> None:
    cache = AttrSC()
    entry = _entry()
    entry.add_attribute(AttrType.ENTITY, _payload("Python", "Python"))
    entry.add_attribute(AttrType.CATEGORY, _payload("database", "database"))

    category = EntitySubGoal(type=AttrType.CATEGORY, value="Python")
    assert not cache._passes_hard_gate(entry, [category])

    entry = _entry()
    entry.add_attribute(AttrType.CATEGORY, _payload("programming language", "programming language"))
    matching = EntitySubGoal(type=AttrType.CATEGORY, value="programming language")
    assert cache._passes_hard_gate(entry, [matching])


def test_explicit_query_type_requires_same_entry_bucket() -> None:
    cache = AttrSC(missing_attribute_policy="strict")
    entry = _entry()
    assert not cache._passes_hard_gate(
        entry,
        [EntitySubGoal(type=AttrType.ENTITY, value="France")],
    )
    assert not cache._passes_hard_gate(entry, [GeoSubGoal(name="Paris")])


def test_entry_only_typed_constraint_is_rejected() -> None:
    cache = AttrSC(missing_attribute_policy="strict")
    entry = _entry()
    entry.add_attribute(AttrType.NUMERIC, _payload(42, "42"))
    assert not cache._passes_hard_gate(
        entry,
        [SemanticSubGoal(description="How many are there?")],
    )


def test_raw_and_semantic_goals_are_tier2_only() -> None:
    cache = AttrSC()
    entry = _entry()
    assert cache._passes_hard_gate(
        entry,
        [RawSubGoal(description="free text"), SemanticSubGoal(description="free text")],
    )


def test_compatible_policy_treats_missing_extraction_as_unknown() -> None:
    cache = AttrSC(missing_attribute_policy="compatible")
    entry = _entry()
    entry.add_attribute(AttrType.NUMERIC, _payload(42, "42"))
    assert cache._passes_hard_gate(entry, [SemanticSubGoal(description="How many?")])
    assert cache._passes_hard_gate(
        _entry(),
        [EntitySubGoal(type=AttrType.ENTITY, value="France")],
    )


def test_default_gate_is_typed_not_lexical() -> None:
    entry = _entry()
    entry.content_tokens = {"revenue", "company"}
    goals = [SemanticSubGoal(description="weather forecast")]
    query_tokens = {"weather", "forecast"}
    assert AttrSC()._passes_hard_gate(
        entry,
        goals,
        test_content_tokens=query_tokens,
    )
    assert not AttrSC(gate_profile="extended")._passes_hard_gate(
        entry,
        goals,
        test_content_tokens=query_tokens,
    )


def test_numeric_units_must_be_compatible_when_both_are_known() -> None:
    cache = AttrSC(numeric_scale=0.1)
    entry = _entry()
    entry.add_attribute(
        AttrType.NUMERIC,
        _payload({"value": 10, "unit": "USD"}, "10 USD"),
    )
    assert cache._passes_hard_gate(entry, [NumericSubGoal(value=10, unit="dollars")])
    assert not cache._passes_hard_gate(entry, [NumericSubGoal(value=10, unit="percent")])


def test_coordinate_geography_uses_distance() -> None:
    cache = AttrSC()
    entry = _entry()
    entry.add_attribute(
        AttrType.GEO,
        _payload({"name": None, "lat": 48.8566, "lon": 2.3522}, "48.8566,2.3522"),
    )
    assert cache._passes_hard_gate(entry, [GeoSubGoal(lat=48.86, lon=2.35)])
    assert not cache._passes_hard_gate(entry, [GeoSubGoal(lat=51.5074, lon=-0.1278)])


def test_year_payload_spans_the_full_year() -> None:
    cache = AttrSC()
    entry = _entry()
    interval = parse_ts_range("2023", "2023")
    assert interval is not None and interval[1] > interval[0]
    entry.add_attribute(AttrType.TIME, _payload(list(interval), "2023"))
    assert cache._passes_hard_gate(entry, [TimeSubGoal(start="2023", end="2023")])
