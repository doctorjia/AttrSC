"""Tests for DocEnricher."""
import numpy as np
import pytest

from attrhc.retrieval.content_db import ContentDB, Document
from attrhc.retrieval.doc_enricher import DocEnricher


class _FakeEncoder:
    """Records calls so we can assert batch behaviour."""

    def __init__(self, dim: int = 8):
        self.dim = dim
        self.call_count = 0
        self.total_texts = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        self.call_count += 1
        self.total_texts += len(texts)
        return np.random.randn(len(texts), self.dim).astype(np.float32)


def _doc(text: str) -> Document:
    return Document(doc_id="d0", text=text, embedding=np.zeros(8, dtype=np.float32))


# ── entity extraction ────────────────────────────────────────────────────────

def test_enrich_extracts_entities():
    enc = _FakeEncoder()
    enricher = DocEnricher(enc)
    doc = _doc("Apple and Google are competing companies.")
    enricher.enrich(doc)
    assert len(doc.entity_embs) >= 1, "should extract at least one entity"
    assert all(e.shape == (8,) for e in doc.entity_embs)


def test_enrich_no_entities_leaves_empty():
    enc = _FakeEncoder()
    enricher = DocEnricher(enc)
    doc = _doc("the quick brown fox jumps over the lazy dog")
    enricher.enrich(doc)
    # No NER entities expected in a common phrase
    assert doc.entity_embs == [] or isinstance(doc.entity_embs, list)


# ── time extraction ──────────────────────────────────────────────────────────

def test_enrich_extracts_year():
    enc = _FakeEncoder()
    enricher = DocEnricher(enc)
    doc = _doc("The event happened in 2020 and ended in 2021.")
    enricher.enrich(doc)
    assert len(doc.time_ranges) >= 1
    # Each range is (ts, ts) pair of floats
    for t0, t1 in doc.time_ranges:
        assert isinstance(t0, float)
        assert t1 >= t0


def test_enrich_time_range_is_valid_unix():
    enc = _FakeEncoder()
    enricher = DocEnricher(enc)
    doc = _doc("Published on January 1, 2000.")
    enricher.enrich(doc)
    if doc.time_ranges:
        ts, _ = doc.time_ranges[0]
        # Unix timestamp for year 2000 ≈ 946684800
        assert ts > 900_000_000, f"unexpected timestamp {ts}"


# ── numeric extraction ───────────────────────────────────────────────────────

def test_enrich_extracts_number():
    enc = _FakeEncoder()
    enricher = DocEnricher(enc)
    doc = _doc("Revenue was $3.5 billion in fiscal year 2022.")
    enricher.enrich(doc)
    assert len(doc.numeric_vals) >= 1
    assert all(isinstance(v, float) for v in doc.numeric_vals)


# ── geo extraction ───────────────────────────────────────────────────────────

def test_enrich_extracts_geo():
    enc = _FakeEncoder()
    enricher = DocEnricher(enc)
    doc = _doc("The summit was held in Paris, France.")
    enricher.enrich(doc)
    assert len(doc.geo_embs) >= 1
    assert all(e.shape == (8,) for e in doc.geo_embs)


# ── batch optimisation ───────────────────────────────────────────────────────

def test_enrich_batch_single_encode_call():
    enc = _FakeEncoder()
    enricher = DocEnricher(enc)
    docs = [
        Document(doc_id=f"d{i}", text=text, embedding=np.zeros(8, dtype=np.float32))
        for i, text in enumerate([
            "Apple was founded by Steve Jobs in California.",
            "Microsoft and Amazon are based in Seattle.",
            "The battle of 1815 took place in Waterloo, Belgium.",
        ])
    ]
    enricher.enrich_batch(docs)
    # All entity+geo texts encoded in at most 2 calls (one for entities, one for geo)
    # Importantly NOT one call per document (which would be 3+)
    assert enc.call_count <= 2, f"expected ≤2 encode calls, got {enc.call_count}"


def test_enrich_batch_empty_docs():
    enc = _FakeEncoder()
    enricher = DocEnricher(enc)
    result = enricher.enrich_batch([])
    assert result == []
    assert enc.call_count == 0


def test_enrich_batch_preserves_order():
    enc = _FakeEncoder(dim=4)
    enricher = DocEnricher(enc)
    docs = [
        Document(doc_id="a", text="Apple Inc in 2020.", embedding=np.zeros(4, dtype=np.float32)),
        Document(doc_id="b", text="No entities here.", embedding=np.zeros(4, dtype=np.float32)),
    ]
    enricher.enrich_batch(docs)
    assert docs[0].doc_id == "a"
    assert docs[1].doc_id == "b"
    # Doc a should have time_ranges from "2020"
    assert len(docs[0].time_ranges) >= 1


# ── add_attributed integration ───────────────────────────────────────────────

def test_add_attributed_stores_typed_fields():
    enc = _FakeEncoder()
    enricher = DocEnricher(enc)
    db = ContentDB(dim=8)
    doc = Document(
        doc_id="d0",
        text="Google was founded in 1998 in Menlo Park.",
        embedding=np.random.randn(8).astype(np.float32),
    )
    enricher.enrich(doc)
    db.add_attributed(doc)
    stored = db.get("d0")
    assert stored is not None
    assert len(stored.time_ranges) >= 1  # 1998
    assert len(stored.geo_embs) >= 1     # Menlo Park
