"""Unit tests for answer_signature extraction.

These tests target the legacy ``attrhc.cache.answer_signature`` module,
which has been removed from the attrsc package (the no-RAG pipeline does
not produce answer signatures — see
``docs/superpowers/specs/2026-08-18-attrsc-no-rag-refactor-design.md``).

Skipped on the active surface; preserved here so future re-introduction
of answer-signature utilities can re-enable them by removing the
``pytest.mark.skip`` mark and updating the import path.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.skip(
    reason=(
        "attrsc/cache/answer_signature.py was removed in the no-RAG refactor; "
        "this test covers legacy behaviour kept under deprecated/."
    ),
)

# The legacy module-level imports were removed because ``attrhc`` is no
# longer importable from this directory. The legacy imports were:

#   from attrsc.cache.answer_signature import (  # noqa: F401
#       AnswerSignature,
#       extract_answer_signature,
#       _extract_year_from_text,
#       _extract_number_from_text,
#   )

# If a future contributor ports the answer_signature module to attrsc/
# they should re-enable these imports by switching the path to
# ``from attrsc.cache.answer_signature import ...`` and removing the
# ``pytest.mark.skip`` mark above.


# ── Empty / trivial inputs ───────────────────────────────────────────────────


def test_empty_string_returns_empty_signature():
    sig = extract_answer_signature("")
    assert sig.entities == []
    assert sig.geo_names == []
    assert sig.years == []
    assert sig.numbers == []
    assert sig.text_lower == ""
    assert sig.has_content is False


def test_whitespace_only_returns_empty_signature():
    sig = extract_answer_signature("   \n\t  ")
    assert sig.has_content is False
    assert sig.text_lower == ""


def test_short_answer_with_no_entities_returns_empty_signature():
    """An answer like 'I don't know' has no typed values."""
    sig = extract_answer_signature("I don't know")
    assert sig.has_content is False


# ── NER-based entity extraction ─────────────────────────────────────────────


def test_person_entity_extracted():
    sig = extract_answer_signature("Taylor Swift is an American singer.")
    assert any("taylor swift" in e for e in sig.entities), sig.entities
    assert sig.has_content is True


def test_org_entity_extracted():
    sig = extract_answer_signature("Apple announced a new product.")
    assert any("apple" in e for e in sig.entities), sig.entities


def test_work_of_art_or_year_extracted():
    """Album/song names may be tagged WORK_OF_ART or DATE (for 4-digit
    album titles like '1989'). Either extraction is acceptable; the test
    just verifies that the signature captures the typed value."""
    sig = extract_answer_signature(
        "The song Shake It Off was on the album 1989."
    )
    assert sig.years or sig.entities, sig.__dict__


def test_multiple_entities_deduplicated():
    sig = extract_answer_signature(
        "Taylor Swift released a song. Taylor Swift is famous."
    )
    # spaCy NER may produce overlapping spans ("Taylor Swift" and
    # "Taylor Swift released"); signature must contain the canonical
    # "taylor swift" string regardless of how many NER spans produced it.
    assert any("taylor swift" in e for e in sig.entities), sig.entities
    # Identical strings are deduped (preserving insertion order).
    assert sig.entities.count("taylor swift") == 1, sig.entities


# ── Year extraction ────────────────────────────────────────────────────────


def test_year_in_date_expression():
    sig = extract_answer_signature("She was born on June 22, 1949.")
    assert "1949" in sig.years, sig.years


def test_year_via_regex_fallback():
    """If spaCy NER misses a year, the regex fallback should catch it."""
    # Some texts have years without a DATE entity (e.g., partial dates)
    sig = extract_answer_signature("The year was 1989.")
    assert "1989" in sig.years, sig.years


def test_multiple_years_all_extracted():
    sig = extract_answer_signature("Born 1949, died 2023.")
    assert "1949" in sig.years
    assert "2023" in sig.years


def test_no_year_when_not_present():
    sig = extract_answer_signature("It's a sunny day.")
    assert sig.years == []


# ── Number extraction ───────────────────────────────────────────────────────


def test_money_amount_extracted():
    sig = extract_answer_signature("The cost was $5 million.")
    assert any("5" in n for n in sig.numbers), sig.numbers


def test_plain_integer_extracted():
    sig = extract_answer_signature("There are 23 entries.")
    assert "23" in sig.numbers


def test_decimal_extracted():
    sig = extract_answer_signature("EPS is 0.23")
    assert "0.23" in sig.numbers


def test_comma_grouped_number_extracted():
    sig = extract_answer_signature("Revenue: $1,000,000")
    # The regex captures comma-grouped numbers; we want the full string
    # "1,000,000" (or its leading prefix), not just "1".
    assert any("1,000,000" in n for n in sig.numbers) or "000,000" in sig.numbers or "1,000" in sig.numbers, sig.numbers


# ── Geo extraction ─────────────────────────────────────────────────────────


def test_gpe_extracted_as_geo():
    sig = extract_answer_signature("She lives in France.")
    assert any("france" in g for g in sig.geo_names), sig.geo_names


# ── text_lower field ────────────────────────────────────────────────────────


def test_text_lower_is_lowercased():
    sig = extract_answer_signature("TAYLOR SWIFT is great.")
    assert sig.text_lower == "taylor swift is great."


def test_text_lower_used_for_substring_fallback():
    """text_lower must contain the entity name in lowercase for the
    `_answer_covers_test_subgoals` substring check to work."""
    sig = extract_answer_signature("The album 1989 sold well.")
    assert "1989" in sig.text_lower


# ── has_content flag ────────────────────────────────────────────────────────


def test_has_content_false_for_no_typed_values():
    sig = extract_answer_signature("Hello world")
    assert sig.has_content is False


def test_has_content_true_with_year():
    sig = extract_answer_signature("Established in 1999.")
    assert sig.has_content is True


def test_has_content_true_with_person():
    sig = extract_answer_signature("Beyoncé won a Grammy.")
    assert sig.has_content is True


# ── Realistic warmup answer samples ─────────────────────────────────────────


def test_taylor_swift_birthdate_answer():
    """Warmup gold answer for 'when was Taylor Swift born?' — has a year."""
    sig = extract_answer_signature("Taylor Swift was born on December 13, 1989.")
    assert "1989" in sig.years
    assert any("taylor swift" in e for e in sig.entities)
    assert sig.has_content is True


def test_short_year_only_answer():
    """Warmup answer: '1949' (just a date)."""
    sig = extract_answer_signature("June 22, 1949")
    assert "1949" in sig.years
    assert sig.has_content is True


def test_name_only_answer_for_residual_fp_test():
    """The actual residual FP from v2: warmup cached 'taylor swift' (name only).
    Sig has entity but NO year — this is what should make the new hard gate
    reject a test query asking for a year."""
    sig = extract_answer_signature("taylor swift")
    assert any("taylor swift" in e for e in sig.entities)
    assert sig.years == []
    assert sig.numbers == []  # 'swift' has no digits
    assert sig.has_content is True  # it has an entity, just no time/number


def test_grammy_count_answer_for_residual_fp_test():
    """Warmup answer: '24' (just a number)."""
    sig = extract_answer_signature("24")
    assert "24" in sig.numbers
    assert sig.has_content is True


# ── Internal helpers ───────────────────────────────────────────────────────


def test_year_helper():
    assert _extract_year_from_text("Born 1949, died 2023.") == ["1949", "2023"]
    assert _extract_year_from_text("no year here") == []


def test_number_helper():
    nums = _extract_number_from_text("23 entries, 0.23 ratio, $1,000,000 cost")
    assert "23" in nums
    assert "0.23" in nums


# ── Dedup behavior ──────────────────────────────────────────────────────────


def test_duplicate_years_deduplicated():
    sig = extract_answer_signature("1949, 1949, 1949, 1950")
    assert sig.years == ["1949", "1950"]


def test_duplicate_numbers_deduplicated():
    sig = extract_answer_signature("5, 5, 10, 10, 10")
    assert sig.numbers.count("5") == 1
    assert sig.numbers.count("10") == 1


# ── Graceful degradation (Critical review fix) ──────────────────────────────


def test_graceful_degradation_when_spacy_unavailable(monkeypatch):
    """If spaCy en_core_web_sm is not installed, the extractor must not
    crash — it should still return regex-extracted years and numbers.
    This is the same pattern as aej.py:34-43 and rule_based.py:57-68.
    """
    import attrhc.cache.answer_signature as ans_sig

    def _broken_load(*args, **kwargs):
        raise OSError("en_core_web_sm not installed")

    # Force the cached singleton into the "failed" sentinel state
    monkeypatch.setattr(ans_sig, "_NLP", ans_sig._NLP_FAILED)
    monkeypatch.setattr(ans_sig.spacy, "load", _broken_load)

    sig = ans_sig.extract_answer_signature("She was born in 1989, $5 million cost.")
    # Regex fallback should still extract years and numbers
    assert "1989" in sig.years
    assert "5" in sig.numbers
    # NER-based entities will be empty (no spaCy)
    assert sig.entities == []
    # has_content reflects what the regex found
    assert sig.has_content is True


def test_graceful_degradation_get_nlp_returns_none_when_failed(monkeypatch):
    """_get_nlp must return None (not raise) when spaCy load fails."""
    import attrhc.cache.answer_signature as ans_sig

    def _broken_load(*args, **kwargs):
        raise OSError("missing model")

    monkeypatch.setattr(ans_sig, "_NLP", None)
    monkeypatch.setattr(ans_sig.spacy, "load", _broken_load)
    # Reset the cached singleton
    result = ans_sig._get_nlp()
    assert result is None
    # Subsequent calls should also return None (no retry on every extract)
    assert ans_sig._get_nlp() is None
