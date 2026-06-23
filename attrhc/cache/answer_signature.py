"""DEPRECATED — answer signature is ablation-only in AttrSC v5.

Reason: `extract_answer_signature` is part of the AEJ escalation /
FPR-decouple ablation paths. v5's production hard gate
(`AttrSC._passes_hard_gate` in `attrhc.cache.attrhc`) does NOT consume
`AnswerSignature`; it uses the typed sub-goal bucket match from v5 §2.1.

Kept in place because `deprecated/experiments/exp_fpr_decouple.py` and the
`attrsc_adaptive_v0` ablation paths still import it. Do not use in new code.

---

Answer signature extraction for AttrSC (historical reference).

Purpose
-------
AttrSC's hard gate originally checked that the cached entry's *typed buckets*
covered the test query's sub-goals. That alone fails on a class of FPs where
the cached answer is *structurally incomplete* for what the test query asks
(e.g., warmup cached "taylor swift" for "what is taylor swift?"; test
"which year did taylor swift release her first album?" hits the cache
because entity matches and there's no time bucket on the entry, but the
answer is missing the year).

This module computes an `AnswerSignature` from the cached answer's text at
insert time. The signature records what *typed values the answer actually
contains*: entity names, years, numbers, geo mentions. At lookup time,
`_passes_hard_gate` can then check that the test query's sub-goals are
*covered by the answer's content*, not just by the entry's bucket.

Design choices
--------------
- Pure rule-based: spaCy NER + regex. No model training, no LLM calls.
- Backward compatible: signature is optional on CacheEntry; lookup degrades
  gracefully when the field is absent.
- Loose entity matching: case-insensitive, partial_ratio ≥ 80 covers
  "Taylor Swift" matching "swift", plurals, etc.

API
---
    AnswerSignature    (dataclass: entities, years, numbers, geo_names,
                                   text_lower, has_content)
    extract_answer_signature(text, nlp=None) -> AnswerSignature

Tests
-----
    pytest tests/test_answer_signature.py
"""
from __future__ import annotations

import logging
import re
import warnings

warnings.warn(
    "attrhc.cache.answer_signature is DEPRECATED — answer signature is "
    "ablation-only in AttrSC v5.",
    DeprecationWarning,
    stacklevel=2,
)
import threading
from dataclasses import dataclass, field
from typing import Optional

import spacy

log = logging.getLogger(__name__)


# ── Regex patterns (compiled once) ──────────────────────────────────────────

# 4-digit year (1000-2999), used as a primary fallback signal
_YEAR_RE = re.compile(r"\b([12]\d{3})\b")

# Numeric tokens: integer, decimal, comma-grouped (e.g., "1,000", "3.14").
# Note: this regex loses magnitude suffixes like "5M" or "5 million" — Phase 2
# callers that need exact numeric coverage should fall back to a `text_lower`
# substring check against the goal's value (see `_answer_covers_test_subgoals`).
_NUMBER_RE = re.compile(r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b|\b\d+\b")

# spaCy en_core_web_sm model is loaded once per process. We use a sentinel
# (`_NLP_FAILED`) instead of `None` to distinguish "not yet loaded" from
# "load failed" — the latter is a permanent state, so we don't retry on
# every extract (which would slow down a degraded-but-running pipeline).
_NLP: Optional[spacy.language.Language] = None
_NLP_FAILED = object()
_NLP_LOCK = threading.Lock()


def _get_nlp() -> Optional[spacy.language.Language]:
    """Load spaCy en_core_web_sm on first use, with graceful fallback.

    Returns the cached `Language` model on success, or `None` if the model
    isn't installed. Callers must treat `None` as "extract entities via the
    regex fallback only" and must not crash.

    Failure is permanent within a process: once `_NLP_FAILED` is recorded,
    subsequent calls return `None` without retrying the (slow) `spacy.load`
    call. This is the same pattern as aej.py:34-43 and
    rule_based.py:57-68.
    """
    global _NLP
    if _NLP is not None and _NLP is not _NLP_FAILED:  # type: ignore[unreachable]
        return _NLP
    with _NLP_LOCK:
        if _NLP is None:
            try:
                log.debug("Loading spaCy en_core_web_sm for answer_signature...")
                _NLP = spacy.load(
                    "en_core_web_sm", disable=["parser", "tagger", "lemmatizer"]
                )
            except Exception as exc:
                # Don't crash the pipeline if spaCy is unavailable.
                log.warning(
                    "spaCy en_core_web_sm unavailable (%s); answer_signature "
                    "will fall back to regex-only extraction",
                    exc,
                )
                _NLP = _NLP_FAILED  # type: ignore[assignment]
    return None if _NLP is _NLP_FAILED else _NLP  # type: ignore[return-value]


# ── Data class ──────────────────────────────────────────────────────────────


@dataclass
class AnswerSignature:
    """Typed signature extracted from a cached answer's text.

    Fields
    ------
    entities : list[str]
        PERSON / ORG / WORK_OF_ART / PRODUCT / EVENT / NORP / FAC mentions
        detected by spaCy NER. Lowercased and deduplicated.
    geo_names : list[str]
        GPE / LOC mentions. Lowercased and deduplicated.
    years : list[str]
        4-digit year strings (e.g., "1989"). Extracted from DATE/TIME NER
        spans plus regex fallback over the full text.
    numbers : list[str]
        Numeric tokens (integer / decimal / comma-grouped). Extracted from
        MONEY/QUANTITY/CARDINAL/ORDINAL/PERCENT NER spans plus regex
        fallback. Note: magnitude suffixes like "5M" or "5 million" are
        dropped by the regex; Phase 2 callers that need exact numeric
        coverage should fall back to a `text_lower` substring check.
    text_lower : str
        Full lowercased answer text (whitespace-stripped). Used by
        `_answer_covers_test_subgoals` for cheap substring matching when
        an entity mention in the sub-goal is not in `entities` (e.g.,
        subword match like "swift" matching "taylor swift").
    """

    entities: list[str] = field(default_factory=list)
    geo_names: list[str] = field(default_factory=list)
    years: list[str] = field(default_factory=list)
    numbers: list[str] = field(default_factory=list)
    text_lower: str = ""

    @property
    def has_content(self) -> bool:
        """True iff at least one typed list is non-empty.

        Computed (not stored) so it cannot drift if `entities` / `years` /
        etc. are mutated after construction. Lets callers distinguish
        "no signature was computed" (entry too short) from "signature was
        computed but answer has no typed values" (e.g., answer = "I don't
        know").
        """
        return bool(
            self.entities or self.geo_names or self.years or self.numbers
        )

    def __bool__(self) -> bool:
        return self.has_content


# ── Year / number extractors ────────────────────────────────────────────────


def _extract_year_from_text(text: str) -> list[str]:
    """Extract all 4-digit years (1000-2999) from a string."""
    return _YEAR_RE.findall(text)


def _extract_number_from_text(text: str) -> list[str]:
    """Extract all numeric tokens from a string."""
    return _NUMBER_RE.findall(text)


# ── Main extractor ──────────────────────────────────────────────────────────


# spaCy NER labels that we treat as "entity mentions" for the signature.
# (Excluded: ordinals are subsumed by numbers, dates are subsumed by years.)
_ENTITY_LABELS = frozenset({
    "PERSON", "ORG", "PRODUCT", "EVENT", "WORK_OF_ART", "NORP", "FAC",
    "LAW", "LANGUAGE",  # rare but still "named thing"
})
_GEO_LABELS = frozenset({"GPE", "LOC"})
_DATE_LABELS = frozenset({"DATE", "TIME"})
_NUM_LABELS = frozenset({"MONEY", "QUANTITY", "PERCENT", "CARDINAL", "ORDINAL"})


def extract_answer_signature(
    text: str,
    nlp: spacy.language.Language | None = None,
) -> AnswerSignature:
    """Compute an `AnswerSignature` from a cached answer's text.

    The signature records what typed values the answer actually contains
    (named entities, years, numbers, geo). Used by `_passes_hard_gate` to
    reject lookups where the cached answer is structurally incomplete for
    the test query's sub-goals.

    Parameters
    ----------
    text : str
        The cached answer text. May be empty or whitespace-only.
    nlp : spacy.language.Language, optional
        Pre-loaded spaCy model. If None, loads a cached singleton. Pass
        an explicit model in tight loops to avoid repeated lookups.

    Returns
    -------
    AnswerSignature
        A signature with all fields populated. `has_content=False` iff the
        answer had no typed values (e.g., "I don't know" or empty string).
    """
    if not text or not text.strip():
        return AnswerSignature()

    sig = AnswerSignature(text_lower=text.lower().strip())

    nlp = nlp or _get_nlp()
    if nlp is None:
        # spaCy unavailable — fall back to regex-only extraction.
        # The signature is still useful (years, numbers, text_lower).
        # spaCy-based entity extraction is silently skipped.
        for y in _extract_year_from_text(text):
            if y not in sig.years:
                sig.years.append(y)
        for n in _extract_number_from_text(text):
            if n not in sig.numbers:
                sig.numbers.append(n)
        return sig

    # spaCy en_core_web_sm is case-sensitive. Lowercased answer text (e.g.,
    # "taylor swift" from the CRAG warmup pool) produces no entities. To
    # make the extractor robust to lowercase / mixed-case answers, we also
    # run NER on a Title-Cased version and merge the entity sets.
    doc = nlp(text)
    doc_titled = nlp(text.title())

    # NER pass (original casing)
    for ent in doc.ents:
        etext = ent.text.lower().strip()
        if not etext:
            continue
        if ent.label_ in _ENTITY_LABELS:
            sig.entities.append(etext)
        elif ent.label_ in _GEO_LABELS:
            sig.geo_names.append(etext)
        elif ent.label_ in _DATE_LABELS:
            for y in _extract_year_from_text(ent.text):
                sig.years.append(y)
        elif ent.label_ in _NUM_LABELS:
            # Strip currency symbols and noise to get the bare number
            for n in _extract_number_from_text(ent.text):
                sig.numbers.append(n)

    # NER pass (title-cased — catches lowercase entities like "taylor swift")
    for ent in doc_titled.ents:
        etext = ent.text.lower().strip()
        if not etext:
            continue
        if ent.label_ in _ENTITY_LABELS and etext not in sig.entities:
            sig.entities.append(etext)
        elif ent.label_ in _GEO_LABELS and etext not in sig.geo_names:
            sig.geo_names.append(etext)

    # Regex fallback for years (catches things NER missed: "released in 06"
    # → 06 doesn't match the 4-digit pattern, but "released in 2006" does)
    for y in _extract_year_from_text(text):
        if y not in sig.years:
            sig.years.append(y)

    # Regex fallback for numbers
    for n in _extract_number_from_text(text):
        if n not in sig.numbers:
            sig.numbers.append(n)

    # Deduplicate (preserving order)
    sig.entities = list(dict.fromkeys(sig.entities))
    sig.geo_names = list(dict.fromkeys(sig.geo_names))
    sig.years = list(dict.fromkeys(sig.years))
    sig.numbers = list(dict.fromkeys(sig.numbers))

    return sig
