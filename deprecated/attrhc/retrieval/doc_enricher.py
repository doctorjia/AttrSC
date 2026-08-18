"""Document attribute enricher for typed skyline retrieval.

Extracts typed attributes from document text using spaCy NER + regex,
then encodes them with the appropriate encoder so SkylineRetriever can
compute type-specific phi scores (Jaccard for TIME, proximity for NUMERIC,
cosine over entity_embs / geo_embs for ENTITY / GEO).

No LLM calls — extraction is O(text_length) via spaCy en_core_web_sm.
Batch encoding minimises TextEncoder API calls: all entity and geo texts
across a batch are encoded in a single encoder.encode() call.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .content_db import Document

log = logging.getLogger(__name__)

# Regex to pull the first number from a string like "3.5 billion" → 3.5
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")

# spaCy entity labels → entity_embs (text-space)
_ENTITY_LABELS = {"PERSON", "ORG", "PRODUCT", "EVENT", "WORK_OF_ART", "NORP", "FAC"}
# spaCy entity labels → geo_embs (text-space)
_GEO_LABELS = {"GPE", "LOC"}
# spaCy entity labels → time_ranges (Unix ts pairs)
_TIME_LABELS = {"DATE", "TIME"}
# spaCy entity labels → numeric_vals
_NUM_LABELS = {"MONEY", "QUANTITY", "PERCENT", "CARDINAL", "ORDINAL"}


def parse_ts_range(
    text: str,
    today: "datetime | None" = None,
) -> tuple[float, float] | None:
    """Parse a spaCy date/time string to a (start_ts, end_ts) Unix range.

    Pure 4-digit year "2020" → [jan1_2020, jan1_2021) to avoid degenerate
    Jaccard intervals. All other dates produce (ts, ts) point intervals.

    Extended (v2): handles relative-date expressions that spaCy NER flags
    as DATE but dateutil cannot parse — "last/previous/this/next X" where
    X ∈ {day, week, month, year, monday-sunday, trading day, weekend,
    quarter, decade}.  These were previously silent-dropped by
    RuleBasedDecomposer, causing hard-gate blind spots on v7 main hn.
    `today` defaults to datetime.now(UTC); callers can pin it for
    reproducibility.
    """
    from datetime import datetime, timezone, timedelta

    text = text.strip()
    # Pure 4-digit year → full-year range
    m = re.fullmatch(r"\d{4}", text)
    if m:
        try:
            year = int(text)
            t0 = datetime(year, 1, 1, tzinfo=timezone.utc).timestamp()
            t1 = datetime(year + 1, 1, 1, tzinfo=timezone.utc).timestamp()
            return (t0, t1)
        except Exception:
            return None
    # Relative-date patterns: "last/previous/this/next <X>"
    rel = _try_relative(text, today or datetime.now(timezone.utc))
    if rel is not None:
        return rel
    # Try dateutil for richer expressions
    try:
        from dateutil import parser as dp
        ts = dp.parse(text, default=None).timestamp()
        return (ts, ts)
    except Exception:
        pass
    # Fallback: grab first 4-digit year
    ym = re.search(r"\b(\d{4})\b", text)
    if ym:
        try:
            year = int(ym.group(1))
            t0 = datetime(year, 1, 1, tzinfo=timezone.utc).timestamp()
            t1 = datetime(year + 1, 1, 1, tzinfo=timezone.utc).timestamp()
            return (t0, t1)
        except Exception:
            pass
    return None


# ── Relative date parser (v2 extension) ──────────────────────────────────
# day-of-week → weekday() (Mon=0)
_DOW = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
        "friday": 4, "saturday": 5, "sunday": 6}


def _today_midnight_utc(d):
    from datetime import timezone
    return d.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=timezone.utc)


def _quarter_range_utc(d):
    from datetime import datetime, timezone
    q = (d.month - 1) // 3
    start = datetime(d.year, q * 3 + 1, 1, tzinfo=timezone.utc)
    end = datetime(d.year, q * 3 + 4, 1, tzinfo=timezone.utc) if q < 3 \
        else datetime(d.year + 1, 1, 1, tzinfo=timezone.utc)
    return start, end


def _month_range_utc(d):
    from datetime import datetime, timezone
    if d.month == 1:
        prev = datetime(d.year - 1, 12, 1, tzinfo=timezone.utc)
    else:
        prev = datetime(d.year, d.month - 1, 1, tzinfo=timezone.utc)
    this = datetime(d.year, d.month, 1, tzinfo=timezone.utc)
    return prev, this


def _year_range_utc(d):
    from datetime import datetime, timezone
    prev = datetime(d.year - 1, 1, 1, tzinfo=timezone.utc)
    this = datetime(d.year, 1, 1, tzinfo=timezone.utc)
    return prev, this


def _decade_range_utc(d):
    from datetime import datetime, timezone
    base = (d.year // 10) * 10
    return (datetime(base, 1, 1, tzinfo=timezone.utc),
            datetime(base + 10, 1, 1, tzinfo=timezone.utc))


def _week_range_utc(d, quant: str):
    from datetime import timedelta
    base = _today_midnight_utc(d)
    monday_this_week = base - timedelta(days=base.weekday())
    if quant == "last":
        return (monday_this_week - timedelta(weeks=1), monday_this_week)
    if quant == "next":
        return (monday_this_week + timedelta(weeks=1),
                monday_this_week + timedelta(weeks=2))
    return (monday_this_week, monday_this_week + timedelta(weeks=1))


def _point_range_utc(d):
    """Single-day point range — returns (ts, ts+1day) as Unix floats."""
    from datetime import timedelta
    midnight = _today_midnight_utc(d)
    return (midnight.timestamp(), (midnight + timedelta(days=1)).timestamp())


_GRAN_FN = {
    "day":         _point_range_utc,
    "month":       _month_range_utc,
    "quarter":     _quarter_range_utc,
    "year":        _year_range_utc,
    "decade":      _decade_range_utc,
    "trading day": _point_range_utc,
    "weekday":     _point_range_utc,
}


def _try_relative(text: str, today, _depth: int = 0) -> "tuple[float, float] | None":
    if _depth > 8:  # guard against infinite strip-and-recurse loops
        return None
    from datetime import timedelta
    t = text.lower().strip()
    # Strip leading "the"
    if t.startswith("the "):
        t = t[4:]

    # Bare: yesterday / today / tomorrow
    if t == "yesterday":
        return _point_range_utc(today - timedelta(days=1))
    if t == "today":
        return _point_range_utc(today)
    if t == "tomorrow":
        return _point_range_utc(today + timedelta(days=1))

    # Compound: "trading day in 2023" → resolve "trading day" with year-anchor
    year_m = re.search(r"\b(?:in|of|for)\s+(\d{4})\b", t)
    if year_m:
        from datetime import datetime, timezone
        year = int(year_m.group(1))
        anchor = datetime(year, 12, 31, tzinfo=timezone.utc)
        t_clean = re.sub(r"\s+(?:in|of|for)\s+\d{4}\b", "", t).strip()
        if not t_clean or t_clean == t:  # no progress — bail rather than loop
            return None
        rng = _try_relative(t_clean, anchor, _depth=_depth + 1)
        if rng is not None:
            return rng

    # Detect quantifier
    quant = "last"  # default for bare "monday" / "week" / etc.
    if t.startswith(("last ", "previous ", "past ")):
        t = t.split(" ", 1)[1]
        quant = "last"
    elif t.startswith(("this ", "current ")):
        t = t.split(" ", 1)[1]
        quant = "this"
    elif t.startswith(("next ", "upcoming ", "following ")):
        t = t.split(" ", 1)[1]
        quant = "next"

    # Day-of-week
    if t in _DOW:
        target_dow = _DOW[t]
        if quant == "next":
            delta = (target_dow - today.weekday()) % 7
            if delta == 0: delta = 7
            d = today + timedelta(days=delta)
        else:  # last / this
            delta = (today.weekday() - target_dow) % 7
            if quant == "last" and delta == 0:
                delta = 7
            d = today - timedelta(days=delta)
        return _point_range_utc(d)

    # Week (multi-word)
    if t == "week":
        s, e = _week_range_utc(today, quant)
        return (s.timestamp(), e.timestamp())

    # Granularity
    if t in _GRAN_FN:
        # For "this X" we want range containing today.
        # For "last X" / "next X" we offset anchor by one period back/forward.
        if quant == "last":
            anchor = _sub_one_period(today, t)
        elif quant == "next":
            anchor = _add_one_period(today, t)
        else:
            anchor = today
        s, e = _GRAN_FN[t](anchor)
        # _GRAN_FN entries return either (ts, ts) or (datetime, datetime) — normalize
        if hasattr(s, 'timestamp'):
            s = s.timestamp(); e = e.timestamp()
        return (s, e)
    return None


def _sub_one_period(today, gran: str):
    from datetime import timedelta
    if gran == "day": return today - timedelta(days=1)
    if gran == "month":
        from datetime import datetime, timezone
        return today.replace(day=1) - timedelta(days=1) if today.month > 1 \
            else today.replace(year=today.year - 1, month=12, day=1)
    if gran == "quarter":
        from datetime import datetime, timezone
        q = (today.month - 1) // 3
        if q > 0:
            return today.replace(month=q * 3, day=1)
        return today.replace(year=today.year - 1, month=10, day=1)
    if gran == "year":
        return today.replace(year=today.year - 1, month=1, day=1)
    if gran == "decade":
        return today.replace(year=today.year - 10, month=1, day=1)
    if gran in ("trading day", "weekday"):
        return today - timedelta(days=1)
    return today - timedelta(days=1)


def _add_one_period(today, gran: str):
    from datetime import timedelta
    if gran == "day": return today + timedelta(days=1)
    if gran == "month":
        from datetime import datetime, timezone
        if today.month < 12:
            return today.replace(month=today.month + 1, day=1)
        return today.replace(year=today.year + 1, month=1, day=1)
    if gran == "quarter":
        from datetime import datetime, timezone
        q = (today.month - 1) // 3
        if q < 3:
            return today.replace(month=q * 3 + 4, day=1)
        return today.replace(year=today.year + 1, month=1, day=1)
    if gran == "year":
        return today.replace(year=today.year + 1, month=1, day=1)
    if gran == "decade":
        return today.replace(year=today.year + 10, month=1, day=1)
    if gran in ("trading day", "weekday"):
        return today + timedelta(days=1)
    return today + timedelta(days=1)


@dataclass
class _DocAnnotation:
    entity_texts: list[str] = field(default_factory=list)
    geo_texts: list[str] = field(default_factory=list)
    time_ranges: list[tuple[float, float]] = field(default_factory=list)
    numeric_vals: list[float] = field(default_factory=list)


def _annotate(text: str, nlp) -> _DocAnnotation:
    """Run spaCy on text, return typed raw annotations (no encoding yet)."""
    ann = _DocAnnotation()
    try:
        doc = nlp(text)
    except Exception as exc:
        log.debug("spaCy failed: %s", exc)
        return ann

    for ent in doc.ents:
        label = ent.label_
        if label in _ENTITY_LABELS:
            t = ent.text.strip()
            if t:
                ann.entity_texts.append(t)
        elif label in _GEO_LABELS:
            t = ent.text.strip()
            if t:
                ann.geo_texts.append(t)
        elif label in _TIME_LABELS:
            rng = parse_ts_range(ent.text)
            if rng is not None:
                ann.time_ranges.append(rng)
        elif label in _NUM_LABELS:
            m = _NUM_RE.search(ent.text)
            if m:
                try:
                    ann.numeric_vals.append(float(m.group()))
                except ValueError:
                    pass
    return ann


_NLP = None


def _get_nlp():
    global _NLP
    if _NLP is None:
        try:
            import spacy
            _NLP = spacy.load("en_core_web_sm")
        except Exception as exc:
            log.warning("spaCy en_core_web_sm unavailable (%s); enrichment will be skipped", exc)
            _NLP = False  # sentinel: tried and failed
    return _NLP if _NLP is not False else None


class DocEnricher:
    """Enrich Document objects with typed attribute fields.

    Parameters
    ----------
    text_encoder : TextEncoder | OpenAIEmbedding
        Used to encode entity and geo strings.
    batch_size : int
        Number of texts per encoder.encode() call.
    geo_encoder : GeoEncoder | None
        When provided, uses GeoCoordLookup (coordinate-based) instead of
        text_encoder for geo entity name embeddings. Produces 8d vectors
        in GeoEncoder space. Default None uses text_encoder (768d).
    """

    def __init__(self, text_encoder, batch_size: int = 256, geo_encoder=None) -> None:
        self.text_encoder = text_encoder
        self.batch_size = batch_size
        self.geo_encoder = geo_encoder
        self._geo_lookup = None
        if geo_encoder is not None:
            from .geo_lookup import GeoCoordLookup
            self._geo_lookup = GeoCoordLookup()

    # ------------------------------------------------------------------

    def enrich(self, doc: Document) -> Document:
        """Enrich a single document in-place and return it."""
        nlp = _get_nlp()
        if nlp is None:
            return doc
        ann = _annotate(doc.text, nlp)
        self._apply_annotation(doc, ann, entity_texts=ann.entity_texts, geo_texts=ann.geo_texts)
        return doc

    def enrich_batch(self, docs: list[Document]) -> list[Document]:
        """Enrich a list of documents; single encoder call for all entity/geo texts."""
        nlp = _get_nlp()
        if nlp is None:
            return docs

        annotations: list[_DocAnnotation] = []
        all_entity_texts: list[str] = []
        all_geo_texts: list[str] = []
        entity_offsets: list[int] = []   # start index of each doc's entities in all_entity_texts
        geo_offsets: list[int] = []

        for doc in docs:
            ann = _annotate(doc.text, nlp)
            annotations.append(ann)
            entity_offsets.append(len(all_entity_texts))
            all_entity_texts.extend(ann.entity_texts)
            geo_offsets.append(len(all_geo_texts))
            all_geo_texts.extend(ann.geo_texts)

        # Single encode call for entities
        entity_embs_flat = self._encode_texts(all_entity_texts)
        if self.geo_encoder is not None and self._geo_lookup is not None:
            geo_embs_flat = self._geo_lookup.encode_batch(all_geo_texts, self.geo_encoder)
        else:
            geo_embs_flat = self._encode_texts(all_geo_texts)

        # Distribute back to documents
        for i, (doc, ann) in enumerate(zip(docs, annotations)):
            doc.time_ranges = ann.time_ranges
            doc.numeric_vals = ann.numeric_vals

            e_start = entity_offsets[i]
            e_end = entity_offsets[i + 1] if i + 1 < len(entity_offsets) else len(all_entity_texts)
            doc.entity_embs = entity_embs_flat[e_start:e_end]
            doc.entity_names = all_entity_texts[e_start:e_end]

            g_start = geo_offsets[i]
            g_end = geo_offsets[i + 1] if i + 1 < len(geo_offsets) else len(all_geo_texts)
            doc.geo_embs = geo_embs_flat[g_start:g_end]
            doc.geo_names = all_geo_texts[g_start:g_end]

        return docs

    # ------------------------------------------------------------------

    def _encode_texts(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        out: list[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i : i + self.batch_size]
            embs = self.text_encoder.encode(chunk)
            out.extend(embs)
        return out

    def _apply_annotation(
        self,
        doc: Document,
        ann: _DocAnnotation,
        entity_texts: list[str],
        geo_texts: list[str],
    ) -> None:
        doc.time_ranges = ann.time_ranges
        doc.numeric_vals = ann.numeric_vals
        doc.entity_embs = self._encode_texts(entity_texts)
        doc.entity_names = entity_texts
        if self.geo_encoder is not None and self._geo_lookup is not None:
            doc.geo_embs = self._geo_lookup.encode_batch(geo_texts, self.geo_encoder)
        else:
            doc.geo_embs = self._encode_texts(geo_texts)
        doc.geo_names = geo_texts
