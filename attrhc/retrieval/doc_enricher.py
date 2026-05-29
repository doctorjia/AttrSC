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


def _parse_ts_range(text: str) -> tuple[float, float] | None:
    """Parse a spaCy date/time string to a (start_ts, end_ts) Unix range.

    Pure 4-digit year "2020" → [jan1_2020, jan1_2021) to avoid degenerate
    Jaccard intervals. All other dates produce (ts, ts) point intervals.
    """
    from datetime import datetime, timezone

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
            rng = _parse_ts_range(ent.text)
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
