"""Integration tests for the Phase 2 answer-content coverage hard gate.

These tests construct realistic CacheEntry + sub-goal combinations and
verify that `_passes_hard_gate` correctly:
  - REJECTS lookups where the cached answer is missing a typed value the
    test query asks for (the 25% residual FP class from v2)
  - PASSES valid paraphrases whose cached answer covers all sub-goals
  - DEGRADES gracefully when no signature is computed (legacy entries)
"""
from __future__ import annotations

import numpy as np
import pytest

from attrhc.cache.attrhc import AttrHC
from attrhc.cache.attrhc import _word_boundary_match  # helper for direct test
from attrhc.cache.entry import AttrPayload, CacheEntry
from attrhc.cache.answer_signature import extract_answer_signature
from attrhc.decompose.schema import (
    AttrType, EntitySubGoal, GeoSubGoal, NumericSubGoal, SemanticSubGoal,
    TimeSubGoal,
)


# ── Helpers ─────────────────────────────────────────────────────────────────


def _make_entry(query: str, answer: str, entities=None, time_iso=None) -> CacheEntry:
    """Build a CacheEntry with typed buckets + answer_signature."""
    rng = np.random.default_rng(abs(hash(query)) % (2**32))
    emb = rng.standard_normal(8).astype(np.float32)
    emb = emb / np.linalg.norm(emb)
    entry = CacheEntry(
        query=query,
        answer=answer,
        query_embedding=emb,
    )
    for ent in entities or []:
        entry.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value=ent, embedding=np.zeros(8, dtype=np.float32), raw_text=ent),
        )
    if time_iso:
        from datetime import datetime, timezone
        try:
            ts = datetime.fromisoformat(time_iso).timestamp()
        except ValueError:
            ts = 0.0
        entry.add_attribute(
            AttrType.TIME,
            AttrPayload(
                value=(ts, ts), embedding=np.zeros(8, dtype=np.float32),
                raw_text=time_iso,
            ),
        )
    entry.answer_signature = extract_answer_signature(answer)
    return entry


def _norm_emb(query: str) -> np.ndarray:
    """Build a unit-normalized embedding that depends on the query string
    (so two queries don't accidentally match each other perfectly)."""
    rng = np.random.default_rng(abs(hash(query)) % (2**32))
    v = rng.standard_normal(8).astype(np.float32)
    return v / np.linalg.norm(v)


def _make_match_emb(target_query: str) -> np.ndarray:
    """Build a query embedding that has cosine ≈ 1.0 with a given cached
    entry's query embedding. Used in end-to-end tests to bypass the
    randomness of random embeddings and ensure the cosine test passes.
    """
    rng = np.random.default_rng(abs(hash(target_query)) % (2**32))
    v = rng.standard_normal(8).astype(np.float32)
    return v / np.linalg.norm(v)


# ── The motivating 25% residual FP ───────────────────────────────────────────


def test_taylor_swift_residual_fp_rejected():
    """The exact case from v2: warmup cached "taylor swift" (name only).
    Test asks "which year did taylor swift release her first album?".
    Old hard gate: passes (entity matches, no time bucket → skip). Cosine 0.87 → HIT.
    Returns "taylor swift" → F1=0.33 FP.
    New hard gate: REJECTS because test asks for year, answer has no year.
    """
    cache = AttrHC(max_capacity=10)
    warmup_entry = _make_entry(
        query="what is taylor swift?",
        answer="taylor swift",
        entities=["taylor swift"],
    )
    cache.insert(warmup_entry)

    test_emb = _norm_emb("which year did taylor swift release her first album?")
    decomp = [
        EntitySubGoal(type=AttrType.ENTITY, value="taylor swift"),
        TimeSubGoal(start="1989", end="1989", granularity="year"),
    ]
    result = cache.lookup_two_tier(decomp, test_emb, cosine_threshold=0.70)
    assert result.state.name == "NONE", (
        f"Expected NONE (rejected by answer-coverage check), got {result.state.name}"
    )


def test_year_ask_rejected_when_answer_has_no_year():
    """Direct test of `_answer_covers_test_subgoals` for year-ask without
    year in answer."""
    entry = _make_entry(query="what is taylor swift?", answer="taylor swift")
    decomp = [TimeSubGoal(start="2020", end="2020", granularity="year")]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is False


# ── PASSES: valid paraphrases whose answers cover all sub-goals ─────────────


def test_year_ask_passes_when_answer_has_year():
    entry = _make_entry(
        query="when was taylor swift born?",
        answer="Taylor Swift was born on December 13, 1989.",
        entities=["taylor swift"],
    )
    decomp = [
        EntitySubGoal(type=AttrType.ENTITY, value="taylor swift"),
        TimeSubGoal(start="1989", end="1989", granularity="year"),
    ]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is True


def test_numeric_ask_passes_when_answer_has_number():
    entry = _make_entry(
        query="how many grammys does kanye west have?",
        answer="Kanye West has 24 Grammy Awards.",
        entities=["kanye west"],
    )
    decomp = [
        EntitySubGoal(type=AttrType.ENTITY, value="kanye west"),
        NumericSubGoal(value=24.0),
    ]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is True


def test_numeric_ask_fails_when_answer_lacks_number():
    """Answer has an entity (Taylor Swift) but no number — test asks for
    a count. The check should reject because the answer doesn't contain
    a number, even though it has other typed content.
    """
    entry = _make_entry(
        query="how many grammys does taylor swift have?",
        answer="taylor swift",  # has entity but no number
    )
    decomp = [
        EntitySubGoal(type=AttrType.ENTITY, value="taylor swift"),
        NumericSubGoal(value=24.0),
    ]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is False


def test_entity_ask_passes_when_answer_mentions_entity():
    entry = _make_entry(
        query="what is taylor swift?",
        answer="Taylor Swift is an American singer.",
    )
    decomp = [EntitySubGoal(type=AttrType.ENTITY, value="taylor swift")]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is True


def test_entity_ask_fails_when_answer_mentions_different_entity():
    """Critical test: test asks for "Meryl Streep" but cache only has
    "taylor swift" in the answer. Should reject."""
    entry = _make_entry(
        query="what is taylor swift?",
        answer="Taylor Swift is an American singer.",
    )
    decomp = [EntitySubGoal(type=AttrType.ENTITY, value="meryl streep")]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is False


# ── Grading: only the test that should pass also passes ────────────────────


def test_lookup_two_tier_full_flow_with_coverage_rejection():
    """End-to-end: build a cache, populate it, run a query that should be
    rejected by the answer-coverage check."""
    cache = AttrHC(max_capacity=10)
    warmup_query = "what is taylor swift?"
    warmup_entry = _make_entry(
        query=warmup_query,
        answer="taylor swift",
        entities=["taylor swift"],
    )
    # Reuse the warmup's query_embedding so cosine ≈ 1.0 (we are
    # testing the hard gate, not the cosine threshold).
    test_emb = warmup_entry.query_embedding.copy()
    cache.insert(warmup_entry)

    # Query that asks for a year — should be REJECTED by coverage check
    decomp_year = [
        EntitySubGoal(type=AttrType.ENTITY, value="taylor swift"),
        TimeSubGoal(start="2010", end="2010", granularity="year"),
    ]
    result = cache.lookup_two_tier(decomp_year, test_emb, cosine_threshold=0.50)
    assert result.state.name == "NONE"


def test_lookup_two_tier_full_flow_with_coverage_pass():
    """End-to-end: query whose answer covers all sub-goals should HIT."""
    cache = AttrHC(max_capacity=10)
    warmup_query = "when was taylor swift born?"
    warmup_entry = _make_entry(
        query=warmup_query,
        answer="Taylor Swift was born on December 13, 1989.",
        entities=["taylor swift"],
    )
    test_emb = warmup_entry.query_embedding.copy()
    cache.insert(warmup_entry)

    # Query that asks for a year — should PASS coverage check
    decomp_year = [
        EntitySubGoal(type=AttrType.ENTITY, value="taylor swift"),
        TimeSubGoal(start="1989", end="1989", granularity="year"),
    ]
    result = cache.lookup_two_tier(decomp_year, test_emb, cosine_threshold=0.50)
    assert result.state.name == "ALL", (
        f"Expected ALL (covered sub-goals), got {result.state.name}. "
        f"Result: {result}"
    )
    assert "1989" in result.answer


# ── Graceful degradation: no signature → defer to existing logic ───────────


def test_no_signature_returns_true_after_lazy_backfill_computes_no_content():
    """Phase 3: legacy entry with empty answer (e.g. "") triggers lazy
    backfill, but the resulting signature has has_content=False, which
    still triggers graceful degradation (return True)."""
    entry = CacheEntry(
        query="when was X born?",
        answer="",  # empty answer → no typed content
        query_embedding=np.zeros(8, dtype=np.float32),
    )
    assert entry.answer_signature is None
    decomp = [TimeSubGoal(start="1989", end="1989", granularity="year")]
    result = AttrHC._answer_covers_test_subgoals(entry, decomp)
    assert result is True
    # After lazy backfill, signature is set but has_content is False
    assert entry.answer_signature is not None
    assert entry.answer_signature.has_content is False


def test_empty_signature_returns_true():
    """Answer with no typed content (e.g. 'I don't know') — coverage check
    passes (nothing to check)."""
    entry = _make_entry(query="when was taylor swift born?", answer="I don't know")
    assert entry.answer_signature.has_content is False
    decomp = [TimeSubGoal(start="1989", end="1989", granularity="year")]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is True


# ── Edge cases: geo, semantic, time-fallback to text_lower ────────────────


def test_geo_ask_passes_when_answer_mentions_geo():
    entry = _make_entry(query="where is taylor swift from?", answer="She is from the United States.")
    decomp = [GeoSubGoal(type=AttrType.GEO, name="the united states")]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is True


def test_geo_ask_fails_when_answer_mentions_different_geo():
    """Test: ask for 'france' but cached answer says 'germany'."""
    entry = _make_entry(
        query="what is the capital of germany?",
        answer="The capital of Germany is Berlin.",
    )
    decomp = [GeoSubGoal(type=AttrType.GEO, name="france")]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is False


def test_semantic_ask_passes():
    entry = _make_entry(query="explain taylor swift's career", answer="A long bio.")
    decomp = [SemanticSubGoal(description="explain taylor swift's career")]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is True


def test_year_falls_back_to_text_lower_when_years_list_empty():
    """Some answers have year-like text not in `years` (e.g., "nineteen
    eighty-nine" which NER doesn't catch). text_lower fallback catches it."""
    entry = _make_entry(
        query="when was taylor swift born?",
        answer="She was born in the year 1989.",
    )
    # Force the years list to be empty
    entry.answer_signature.years = []
    decomp = [TimeSubGoal(start="1989", end="1989", granularity="year")]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is True


# ── Review-driven coverage: edge cases the original suite missed ───────────────


def test_numeric_word_boundary_no_false_positive_on_year():
    """Critical fix: '0' must NOT match '1980', '1990', etc. via
    substring alone. The word-boundary check prevents this."""
    entry = _make_entry(
        query="what's the eps?",
        answer="EPS is 0",  # answer is "0" (string), not embedded in "1980"
    )
    decomp = [NumericSubGoal(value=0.0)]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is True

    # Now: answer text "1980" should NOT count as containing "0"
    entry2 = _make_entry(query="x", answer="released in 1980.")
    decomp2 = [NumericSubGoal(value=0.0)]
    assert AttrHC._answer_covers_test_subgoals(entry2, decomp2) is False


def test_numeric_decimal_value_covered():
    """EPS = 0.23 (decimal) — answer "0.23" should match the goal."""
    entry = _make_entry(query="what's the eps of mmlp?", answer="0.23")
    decomp = [NumericSubGoal(value=0.23)]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is True


def test_numeric_comma_grouped_value_covered():
    """1,000,000 in the answer should match NumericSubGoal(value=1_000_000)."""
    entry = _make_entry(query="what's the revenue?", answer="Revenue was $1,000,000")
    decomp = [NumericSubGoal(value=1_000_000.0)]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is True


def test_multi_word_entity_substring_match():
    """Multi-word entity 'United Nations' should be found in answer text
    via simple substring matching."""
    entry = _make_entry(query="where was the UN founded?", answer="The United Nations was founded in 1945.")
    decomp = [EntitySubGoal(type=AttrType.ENTITY, value="united nations")]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is True


def test_time_subgoal_with_only_end_triggers_year_check():
    """TimeSubGoal(start=None, end="2020") should still trigger the
    year-coverage check via g.end."""
    entry = _make_entry(
        query="what was the population in 2020?",
        answer="The population in 2020 was 50 million.",
    )
    decomp = [TimeSubGoal(start=None, end="2020", granularity="year")]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is True


def test_time_subgoal_with_only_end_fails_when_no_year_in_answer():
    """TimeSubGoal(start=None, end="2020") but answer has no year → reject."""
    # Answer has entity "France" (typed content) so has_content=True,
    # but no year in the answer. Should fail the year-coverage check.
    entry = _make_entry(
        query="what was the population of france in 2020?",
        answer="France's population is in the millions.",  # has entity, no year
    )
    decomp = [TimeSubGoal(start=None, end="2020", granularity="year")]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is False


def test_geo_abbreviation_us_united_states():
    """'She is from the US' should match GeoSubGoal('the united states')
    via abbreviation expansion."""
    entry = _make_entry(
        query="where is taylor swift from?",
        answer="She is from the US.",
    )
    decomp = [GeoSubGoal(type=AttrType.GEO, name="the united states")]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is True


def test_geo_abbreviation_uk_united_kingdom():
    """UK → United Kingdom abbreviation expansion."""
    entry = _make_entry(
        query="where is the queen from?",
        answer="She lives in the UK.",
    )
    decomp = [GeoSubGoal(type=AttrType.GEO, name="united kingdom")]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is True


def test_geo_unknown_abbreviation_still_rejects():
    """Unknown abbreviation 'XY' should not falsely match."""
    entry = _make_entry(
        query="where is it from?",
        answer="It is from the XY.",
    )
    decomp = [GeoSubGoal(type=AttrType.GEO, name="france")]
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is False


def test_word_boundary_helper_direct():
    """Direct test of the word-boundary helper."""
    assert _word_boundary_match("1989", "She was born in 1989.") is True
    assert _word_boundary_match("0", "released in 1980.") is False  # ← key fix
    assert _word_boundary_match("0", "EPS is 0") is True
    assert _word_boundary_match("5", "Revenue was $5 million") is True
    assert _word_boundary_match("5", "year 1955") is False
    assert _word_boundary_match("uconn", "UConn Huskies are great") is True
    assert _word_boundary_match("", "anything") is False
    assert _word_boundary_match("anything", "") is False


# ── Phase 3: lazy backfill for legacy entries (no signature) ────────────────


def test_lazy_backfill_computes_signature_on_first_lookup():
    """A legacy entry with no `answer_signature` should have one computed
    on the first lookup (lazy backfill), and that signature should be
    memoised on the entry for subsequent lookups."""
    entry = CacheEntry(
        query="what is taylor swift?",
        answer="taylor swift",
        query_embedding=np.zeros(8, dtype=np.float32),
    )
    assert entry.answer_signature is None

    # First lookup triggers lazy backfill
    decomp = [EntitySubGoal(type=AttrType.ENTITY, value="taylor swift")]
    AttrHC._answer_covers_test_subgoals(entry, decomp)

    # Signature should now be populated
    assert entry.answer_signature is not None
    assert any("taylor swift" in e for e in entry.answer_signature.entities)
    # Memoised: same object, not recomputed
    sig1 = entry.answer_signature
    AttrHC._answer_covers_test_subgoals(entry, decomp)
    assert entry.answer_signature is sig1


def test_lazy_backfill_correctly_rejects_after_computation():
    """Critical: the original residual FP case. A legacy entry with no
    signature, when looked up against a year-ask, must correctly REJECT
    after lazy backfill."""
    entry = CacheEntry(
        query="what is taylor swift?",
        answer="taylor swift",  # no year in answer
        query_embedding=np.zeros(8, dtype=np.float32),
    )
    entry.add_attribute(AttrType.ENTITY,
        AttrPayload(value="taylor swift",
                    embedding=np.zeros(8, dtype=np.float32),
                    raw_text="taylor swift"))
    # Legacy: no answer_signature

    decomp = [
        EntitySubGoal(type=AttrType.ENTITY, value="taylor swift"),
        TimeSubGoal(start="1989", end="1989", granularity="year"),
    ]
    # Even though signature was None, the check correctly rejects
    # (after lazy backfill) because the answer has no year.
    assert AttrHC._answer_covers_test_subgoals(entry, decomp) is False


def test_lazy_backfill_full_flow_lookup():
    """End-to-end: a legacy entry (no signature) should still be correctly
    rejected by lookup_two_tier when the year-coverage check fires."""
    cache = AttrHC(max_capacity=10)
    warmup_query = "what is taylor swift?"
    rng = np.random.default_rng(abs(hash(warmup_query)) % (2**32))
    emb = rng.standard_normal(8).astype(np.float32)
    emb /= np.linalg.norm(emb)
    warmup_entry = CacheEntry(
        query=warmup_query,
        answer="taylor swift",
        query_embedding=emb,
    )
    warmup_entry.add_attribute(AttrType.ENTITY,
        AttrPayload(value="taylor swift",
                    embedding=np.zeros(8, dtype=np.float32),
                    raw_text="taylor swift"))
    # No answer_signature — simulates a legacy entry
    assert warmup_entry.answer_signature is None
    test_emb = warmup_entry.query_embedding.copy()
    cache.insert(warmup_entry)

    decomp = [
        EntitySubGoal(type=AttrType.ENTITY, value="taylor swift"),
        TimeSubGoal(start="1989", end="1989", granularity="year"),
    ]
    result = cache.lookup_two_tier(decomp, test_emb, cosine_threshold=0.50)
    assert result.state.name == "NONE"
    # And the entry should now have a signature (lazy backfill)
    assert warmup_entry.answer_signature is not None
