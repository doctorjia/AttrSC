"""Tests for AttrSC.lookup_two_tier() and _passes_hard_gate()."""
from __future__ import annotations

import numpy as np
import pytest

from attrhc.cache.attrhc import AttrSC, LookupState, _normalize_entity
from attrhc.cache.entry import AttrPayload, CacheEntry
from attrhc.decompose.schema import (
    AttrType, EntitySubGoal, GeoSubGoal, NumericSubGoal,
    SemanticSubGoal, TimeSubGoal,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_cache() -> AttrSC:
    return AttrSC(max_capacity=100)


def _make_entry(
    query: str,
    query_emb: np.ndarray,
    entity_name: str | None = None,
    time_range: tuple[float, float] | None = None,
    numeric_val: float | None = None,
    answer: str = "cached answer",
) -> CacheEntry:
    entry = CacheEntry(
        query=query,
        answer=answer,
        query_embedding=query_emb.astype(np.float32),
        evidence_ids=["doc1"],
    )
    if entity_name is not None:
        entry.add_attribute(
            AttrType.ENTITY,
            AttrPayload(
                value=entity_name,
                embedding=np.ones(8, dtype=np.float32),
                raw_text=entity_name,
            ),
        )
    if time_range is not None:
        entry.add_attribute(
            AttrType.TIME,
            AttrPayload(
                value=time_range,
                embedding=np.zeros(6, dtype=np.float32),
                raw_text=f"{time_range[0]}..{time_range[1]}",
            ),
        )
    if numeric_val is not None:
        entry.add_attribute(
            AttrType.NUMERIC,
            AttrPayload(
                value=numeric_val,
                embedding=np.zeros(8, dtype=np.float32),
                raw_text=str(numeric_val),
            ),
        )
    return entry


def _vec(val: float, dim: int = 16) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[0] = val
    return v / (np.linalg.norm(v) + 1e-9)


# ── _normalize_entity ─────────────────────────────────────────────────────────

def test_normalize_entity_strips_punct():
    assert _normalize_entity("Apple Inc.") == "apple inc"


def test_normalize_entity_lowercases():
    assert _normalize_entity("MICROSOFT") == "microsoft"


def test_normalize_entity_variants_match():
    assert _normalize_entity("Apple Inc.") == _normalize_entity("apple inc")


# ── Tier 1: hard gate — entity ────────────────────────────────────────────────

def test_hard_gate_blocks_wrong_entity():
    """Entry has 'Microsoft'; query asks about 'Apple' → Tier 1 miss."""
    cache = _make_cache()
    entry = _make_entry("Microsoft query", _vec(1.0), entity_name="Microsoft")
    cache.insert(entry)

    query_emb = _vec(1.0)  # cosine = 1.0 (would be a hit if gate were skipped)
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    result = cache.lookup_two_tier(sub_goals, query_emb, cosine_threshold=0.0)
    assert result.state == LookupState.NONE


def test_hard_gate_passes_same_entity():
    """Entry and query both have 'Apple' → Tier 1 passes, Tier 2 decides."""
    cache = _make_cache()
    query_emb = _vec(1.0)
    entry = _make_entry("Apple query", query_emb, entity_name="Apple")
    cache.insert(entry)

    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    result = cache.lookup_two_tier(sub_goals, query_emb, cosine_threshold=0.0)
    assert result.state == LookupState.ALL


def test_hard_gate_case_insensitive():
    """'Apple Inc.' in cache vs 'apple inc' in query → same canonical form."""
    cache = _make_cache()
    query_emb = _vec(1.0)
    entry = _make_entry("Apple Inc. query", query_emb, entity_name="Apple Inc.")
    cache.insert(entry)

    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="apple inc")]
    result = cache.lookup_two_tier(sub_goals, query_emb, cosine_threshold=0.0)
    assert result.state == LookupState.ALL


# ── Tier 2: cosine threshold ─────────────────────────────────────────────────

def test_tier2_cosine_threshold_hit():
    """Same entity, cosine = 1.0 ≥ 0.70 → ALL."""
    cache = _make_cache()
    q_emb = _vec(1.0)
    entry = _make_entry("Apple question", q_emb, entity_name="Apple")
    cache.insert(entry)

    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    result = cache.lookup_two_tier(sub_goals, q_emb, cosine_threshold=0.70)
    assert result.state == LookupState.ALL
    assert result.answer == "cached answer"


def test_tier2_cosine_threshold_miss():
    """Same entity but cosine < threshold → NONE."""
    cache = _make_cache()
    entry_emb = _vec(1.0)
    entry = _make_entry("Apple question", entry_emb, entity_name="Apple")
    cache.insert(entry)

    # Very different query embedding — cosine will be near 0
    query_emb = _vec(0.0)
    query_emb = np.zeros(16, dtype=np.float32)
    query_emb[1] = 1.0  # orthogonal to entry_emb

    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    result = cache.lookup_two_tier(sub_goals, query_emb, cosine_threshold=0.70)
    assert result.state == LookupState.NONE


# ── Tier 1: time interval ────────────────────────────────────────────────────

def test_time_overlap_hard_hit():
    """Entry covers 2020; query asks within same range → Tier 1 passes → ALL."""
    cache = _make_cache()
    from datetime import datetime, timezone
    t2020_s = datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp()
    t2020_e = datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp()

    q_emb = _vec(1.0)
    entry = _make_entry("2020 event", q_emb, time_range=(t2020_s, t2020_e))
    cache.insert(entry)

    sub_goals = [TimeSubGoal(start="2020", end="2020")]
    result = cache.lookup_two_tier(sub_goals, q_emb, cosine_threshold=0.0)
    assert result.state == LookupState.ALL


def test_time_nonoverlap_hard_miss():
    """Entry covers 2010; query asks about 2020 — no overlap → NONE."""
    cache = _make_cache()
    from datetime import datetime, timezone
    t2010_s = datetime(2010, 1, 1, tzinfo=timezone.utc).timestamp()
    t2010_e = datetime(2011, 1, 1, tzinfo=timezone.utc).timestamp()

    q_emb = _vec(1.0)
    entry = _make_entry("2010 event", q_emb, time_range=(t2010_s, t2010_e))
    cache.insert(entry)

    sub_goals = [TimeSubGoal(start="2020", end="2020")]
    result = cache.lookup_two_tier(sub_goals, q_emb, cosine_threshold=0.0)
    assert result.state == LookupState.NONE


# ── Hard gate: empty entity bucket (FP regression) ────────────────────────────

def test_no_entity_bucket_passes_tier1_hits_at_high_cosine():
    """Entry with no entity bucket passes Tier 1 (skipped) and hits if Tier 2 cosine is high.

    Scenario: warmup query is informal keyword-style ('albany mn population') and
    produces no NER entities → no ENTITY/GEO bucket.  A formal paraphrase test query
    ('What is the population of Albany, MN?') extracts GeoSubGoal.  Old behaviour
    (return False) caused a false negative.  New behaviour (continue) lets Tier 2
    decide via cosine: identical embedding → omega=1.0 ≥ threshold → HIT (correct).
    """
    cache = _make_cache()
    q_emb = _vec(1.0)
    # Entry built from informal query with no entity/geo bucket
    generic_entry = _make_entry("albany mn population", q_emb)
    cache.insert(generic_entry)

    sub_goals = [
        GeoSubGoal(name="Albany"),
        SemanticSubGoal(description="What is the population of Albany, MN?"),
    ]
    # Same embedding → cosine=1.0 → omega=1.0 ≥ 0.85 → HIT
    result = cache.lookup_two_tier(sub_goals, q_emb, cosine_threshold=0.85)
    assert result.state == LookupState.ALL


def test_no_bucket_entry_misses_at_high_threshold_with_different_embedding():
    """No-bucket entry passes Tier 1 but is rejected by Tier 2 when embeddings differ.

    This verifies that precision is maintained by Tier 2's cosine threshold:
    a semantically unrelated query cannot hit a no-bucket entry because
    different-topic embeddings produce low cosine (< 0.85 threshold).
    """
    cache = _make_cache()
    # Entry embedding pointing in direction 0
    entry_emb = _vec(1.0)
    generic_entry = _make_entry("albany mn population", entry_emb)
    cache.insert(generic_entry)

    # Query embedding orthogonal to entry → cosine=0 → omega=0.5 < 0.85 → MISS
    perp_emb = np.zeros(16, dtype=np.float32)
    perp_emb[1] = 1.0
    sub_goals = [
        GeoSubGoal(name="Boston"),
        SemanticSubGoal(description="What is the population of Boston?"),
    ]
    result = cache.lookup_two_tier(sub_goals, perp_emb, cosine_threshold=0.85)
    assert result.state == LookupState.NONE


def test_no_geo_bucket_passes_tier1_hits_when_semantically_similar():
    """Entry with no geo bucket passes Tier 1 and hits at high cosine threshold."""
    cache = _make_cache()
    q_emb = _vec(1.0)
    entry = _make_entry("dayton ohio population is what", q_emb)  # no geo bucket
    cache.insert(entry)

    sub_goals = [
        GeoSubGoal(name="Dayton"),
        SemanticSubGoal(description="What is the population of Dayton, Ohio?"),
    ]
    result = cache.lookup_two_tier(sub_goals, q_emb, cosine_threshold=0.85)
    assert result.state == LookupState.ALL


def test_hard_gate_entity_query_still_hits_correct_entry():
    """Entity query correctly hits an entry that DOES have the matching entity."""
    cache = _make_cache()
    q_emb = _vec(1.0)
    # Two entries: one with entity, one generic
    entity_entry = _make_entry("Rachel Carson query", q_emb, entity_name="Rachel Carson")
    generic_entry = _make_entry("what is a corporation", _vec(0.5))
    cache.insert(entity_entry)
    cache.insert(generic_entry)

    sub_goals = [
        EntitySubGoal(type=AttrType.ENTITY, value="Rachel Carson"),
        SemanticSubGoal(description="what did Rachel Carson write"),
    ]
    result = cache.lookup_two_tier(sub_goals, q_emb, cosine_threshold=0.0)
    assert result.state == LookupState.ALL
    assert result.answer == "cached answer"


# ── SemanticSubGoal pass-through ──────────────────────────────────────────────

def test_semantic_subgoal_passthrough():
    """Purely semantic sub-goal: Tier 1 is no-op, Tier 2 cosine decides."""
    cache = _make_cache()
    q_emb = _vec(1.0)
    entry = _make_entry("some cached query", q_emb)  # no entity/time/numeric
    cache.insert(entry)

    sub_goals = [SemanticSubGoal(description="explain photosynthesis")]
    result = cache.lookup_two_tier(sub_goals, q_emb, cosine_threshold=0.70)
    # cosine ≈ 1.0 ≥ 0.70 → should hit
    assert result.state == LookupState.ALL


def test_semantic_only_empty_cache():
    cache = _make_cache()
    sub_goals = [SemanticSubGoal(description="anything")]
    result = cache.lookup_two_tier(sub_goals, _vec(1.0))
    assert result.state == LookupState.NONE


# ── Realistic document-derived time scenarios ─────────────────────────────────
#
# Each group below corresponds to a plausible document in the knowledge base:
#   Scenario A  — 2020 US election news
#   Scenario B  — COVID-19 2021 statistics report
#   Scenario C  — World War II historical overview (pre-Unix-epoch dates)
#   Scenario D  — Compound entity + time gate (two company earnings entries)
#   Scenario E  — Two-entry cache; Tier 1 selects by year match
#
# All time ranges are stored as Unix float tuples in the cache entry (the
# normal format produced by DocEnricher). Queries use ISO year / YYYY-MM
# strings as produced by RuleBasedDecomposer.
# ─────────────────────────────────────────────────────────────────────────────

from datetime import datetime, timezone as _tz


def _ts(year: int, month: int = 1, day: int = 1) -> float:
    return datetime(year, month, day, tzinfo=_tz.utc).timestamp()


# ── Scenario A: 2020 US election ──────────────────────────────────────────────
# Document: "The 2020 US presidential election was held on November 3, 2020.
#            Joe Biden defeated Donald Trump."
# Cached Q: "Who won the 2020 presidential election?"
# Cached time range: full-year 2020

def test_time_election_2020_same_year_hits():
    """'2020 election results' query hits a cached 2020-election entry."""
    cache = _make_cache()
    q_emb = _vec(1.0)
    entry = _make_entry(
        "Who won the 2020 presidential election?", q_emb,
        time_range=(_ts(2020), _ts(2021)),
        answer="Joe Biden won the 2020 presidential election.",
    )
    cache.insert(entry)

    sub_goals = [TimeSubGoal(start="2020", end="2020")]
    result = cache.lookup_two_tier(sub_goals, _vec(0.9), cosine_threshold=0.0)
    assert result.state == LookupState.ALL
    assert "Biden" in result.answer


def test_time_election_2016_misses_2020_entry():
    """'2016 election' should not hit a 2020-election entry."""
    cache = _make_cache()
    entry = _make_entry(
        "Who won the 2020 presidential election?", _vec(1.0),
        time_range=(_ts(2020), _ts(2021)),
    )
    cache.insert(entry)

    sub_goals = [TimeSubGoal(start="2016", end="2016")]
    result = cache.lookup_two_tier(sub_goals, _vec(1.0), cosine_threshold=0.0)
    assert result.state == LookupState.NONE


# ── Scenario B: COVID-19 2021 statistics ──────────────────────────────────────
# Document: "COVID-19 deaths in 2021 totalled approximately 3.5 million
#            worldwide."
# Cached Q: "How many people died from COVID in 2021?"
# Cached time range: full-year 2021

def test_time_covid_midyear_2021_hits():
    """A mid-2021 (YYYY-MM) query is contained in the cached 2021 range."""
    cache = _make_cache()
    q_emb = _vec(1.0)
    entry = _make_entry(
        "How many people died from COVID in 2021?", q_emb,
        time_range=(_ts(2021), _ts(2022)),
        answer="Approximately 3.5 million COVID deaths in 2021.",
    )
    cache.insert(entry)

    # "COVID update June 2021" — decomposer emits YYYY-MM
    sub_goals = [TimeSubGoal(start="2021-06", end="2021-06")]
    result = cache.lookup_two_tier(sub_goals, _vec(0.9), cosine_threshold=0.0)
    assert result.state == LookupState.ALL


def test_time_covid_2022_misses_2021_entry():
    """A mid-2022 COVID query must not hit a 2021-only entry.

    Note: querying the bare year "2022" hits the boundary point (2022-01-01 is
    the inclusive upper bound of the stored range), so we use "2022-06" to
    ensure the point is clearly outside.
    """
    cache = _make_cache()
    entry = _make_entry(
        "How many people died from COVID in 2021?", _vec(1.0),
        time_range=(_ts(2021), _ts(2022)),
    )
    cache.insert(entry)

    sub_goals = [TimeSubGoal(start="2022-06", end="2022-06")]
    result = cache.lookup_two_tier(sub_goals, _vec(1.0), cosine_threshold=0.0)
    assert result.state == LookupState.NONE


# ── Scenario C: World War II (pre-epoch dates) ────────────────────────────────
# Document: "World War II lasted from September 1, 1939 to September 2, 1945."
# Cached Q: "When did World War II take place?"
# Cached time range: 1939-01-01 to 1946-01-01

def test_time_wwii_1944_contained_hits():
    """'What happened in 1944?' is a point inside the WWII 1939–1945 range."""
    cache = _make_cache()
    q_emb = _vec(1.0)
    entry = _make_entry(
        "When did World War II take place?", q_emb,
        time_range=(_ts(1939), _ts(1946)),
        answer="World War II lasted from 1939 to 1945.",
    )
    cache.insert(entry)

    sub_goals = [TimeSubGoal(start="1944", end="1944")]
    result = cache.lookup_two_tier(sub_goals, _vec(0.9), cosine_threshold=0.0)
    assert result.state == LookupState.ALL


def test_time_wwii_1950_postwar_misses():
    """1950 is after the WWII range; the point is not contained → NONE."""
    cache = _make_cache()
    entry = _make_entry(
        "When did World War II take place?", _vec(1.0),
        time_range=(_ts(1939), _ts(1946)),
    )
    cache.insert(entry)

    sub_goals = [TimeSubGoal(start="1950", end="1950")]
    result = cache.lookup_two_tier(sub_goals, _vec(1.0), cosine_threshold=0.0)
    assert result.state == LookupState.NONE


def test_time_wwii_range_query_overlaps():
    """A '1940–1945' range query has sufficient Jaccard overlap with the WWII entry.

    Entry range: [1939, 1946] = 7 years.
    Query range: [1940, 1945] = 5 years.
    Intersection = 5 years; union = 7 years → Jaccard = 5/7 ≈ 0.71 ≥ 0.5.

    A narrower query like [1940, 1943] (3 years) would give Jaccard ≈ 0.43 < 0.5
    and correctly miss — this test uses a wide-enough range to verify HIT.
    """
    cache = _make_cache()
    q_emb = _vec(1.0)
    entry = _make_entry(
        "When did World War II take place?", q_emb,
        time_range=(_ts(1939), _ts(1946)),
        answer="World War II lasted from 1939 to 1945.",
    )
    cache.insert(entry)

    sub_goals = [TimeSubGoal(start="1940", end="1945")]
    result = cache.lookup_two_tier(sub_goals, _vec(0.9), cosine_threshold=0.0)
    assert result.state == LookupState.ALL


# ── Scenario D: Compound entity + time gate ───────────────────────────────────
# Two documents: Apple Q4-2023 earnings and Google Q4-2023 earnings.
# A query mentioning "Apple" + "2023" must select Apple, not Google.

def test_entity_time_compound_gate_selects_matching_entity():
    """Apple+2023 sub-goals pass for Apple entry, blocked for Google entry."""
    cache = _make_cache()
    t2023 = (_ts(2023), _ts(2024))
    apple_entry = _make_entry(
        "What was Apple's revenue in 2023?", _vec(1.0),
        entity_name="Apple", time_range=t2023,
        answer="Apple revenue 2023: $394B",
    )
    google_entry = _make_entry(
        "What was Google's revenue in 2023?", _vec(1.0),
        entity_name="Google", time_range=t2023,
        answer="Google revenue 2023: $307B",
    )
    cache.insert(apple_entry)
    cache.insert(google_entry)

    sub_goals = [
        EntitySubGoal(type=AttrType.ENTITY, value="Apple"),
        TimeSubGoal(start="2023", end="2023"),
    ]
    result = cache.lookup_two_tier(sub_goals, _vec(1.0), cosine_threshold=0.0)
    assert result.state == LookupState.ALL
    assert "Apple" in result.answer


# ── Scenario E: Two-entry cache, correct year selected ───────────────────────
# Two cached questions: one about 2019, another about 2023.
# A query for 2023 must only surface the 2023 entry via Tier 1.

def test_time_multi_entry_only_matching_year_survives():
    """With a 2019-entry and a 2023-entry, a '2023' query hits only 2023."""
    cache = _make_cache()
    entry_2019 = _make_entry(
        "Major events of 2019", _vec(1.0),
        time_range=(_ts(2019), _ts(2020)),
        answer="2019 highlights",
    )
    entry_2023 = _make_entry(
        "Major events of 2023", _vec(1.0),
        time_range=(_ts(2023), _ts(2024)),
        answer="2023 highlights",
    )
    cache.insert(entry_2019)
    cache.insert(entry_2023)

    sub_goals = [TimeSubGoal(start="2023", end="2023")]
    result = cache.lookup_two_tier(sub_goals, _vec(1.0), cosine_threshold=0.0)
    assert result.state == LookupState.ALL
    assert result.answer == "2023 highlights"


def test_lookup_updates_tier2_stats():
    """After a lookup, Tier-1-passing entries get tier2_exposure_count incremented."""
    cache = _make_cache()
    emb = np.ones(8, dtype=np.float32)
    entry = _make_entry("what is X", emb, entity_name="X")
    cache.insert(entry)

    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="X")]
    cache.lookup_two_tier(sub_goals, emb, cosine_threshold=0.5)

    assert entry.tier2_exposure_count == 1
    assert entry.tier2_cos_sum > 0.0
    assert cache._lookup_count == 1


def test_lookup_count_increments_on_miss():
    """_lookup_count increments even when Tier 1 returns no candidates."""
    cache = _make_cache()
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="nobody")]
    cache.lookup_two_tier(sub_goals, np.ones(8, dtype=np.float32))
    assert cache._lookup_count == 1
