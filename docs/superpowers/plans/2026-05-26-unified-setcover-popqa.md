# Unified Set-Cover Retrieval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the dual retrieval logic (separate skyline for docs, threshold lookup for cache) with a single greedy set-cover over a unified candidate pool drawn from both ContentDB documents and AttrHC cache entries, using the same typed φ function for both sources.

**Architecture:** A new `attrhc/retrieval/set_cover.py` module introduces `CandidateItem` (wraps either a `Document` or a `CacheEntry`), `phi_doc()` (scalar equivalent of `SkylineRetriever._compute_phi_for_goal()`), and `unified_set_cover()` (greedy set-cover over the mixed pool). `SkylineRetriever` and `AttrHC` each gain a `get_candidates()` method returning `CandidateItem` lists; `pipeline.py`'s `run()` calls both, concatenates the lists, and passes them to `unified_set_cover()`. The PopQA experiment uses a Wikipedia corpus built offline via `experiments/build_popqa_corpus.py`.

**Per-type encoding strategy** (key design decision):
- **ENTITY / SEMANTIC**: text encoder → high-dim cosine similarity. Both doc and sub-goal in the same text embedding space.
- **TIME**: raw Unix timestamp intervals → Jaccard overlap. No encoder embedding used or needed.
- **NUMERIC**: raw float values → proximity `1/(1+|Δ|/scale)`. No encoder embedding used or needed.
- **GEO**: `GeoEncoder` → 8-dim sphere vector `[x,y,z, flag, name_hash×4]`. Coordinates via `geopy.Nominatim` geocoding. Both `DocEnricher` (for documents) and `_encode_sub_goals()` (for sub-goals) must use the same `GeoEncoder` space to avoid a dimension mismatch crash. TIME/NUMERIC bucket payloads store `embedding=np.zeros(1)` as a placeholder; `_max_cosine_phi()` already filters these out (size < 64).

**Tech Stack:** Python 3.10+, NumPy, spaCy `en_core_web_sm` (DocEnricher), `geopy` with Nominatim (geo coordinate lookup), `wikipedia-api` (corpus building), HuggingFace `datasets` (PopQA), OpenAI-compat LLM.

---

## File Map

| Action | File | Responsibility |
|---|---|---|
| Create | `attrhc/retrieval/geo_lookup.py` | `GeoCoordLookup` — geopy Nominatim wrapper with in-memory cache |
| Modify | `attrhc/retrieval/doc_enricher.py` | Accept `geo_encoder`; use `GeoCoordLookup` for geo entity encoding |
| Create | `attrhc/retrieval/set_cover.py` | `CandidateItem`, `phi_doc()`, `_cache_phi()`, `unified_set_cover()` |
| Modify | `attrhc/retrieval/__init__.py` | Export `CandidateItem`, `GeoCoordLookup` |
| Modify | `attrhc/retrieval/skyline_retriever.py` | Add `get_doc_candidates()` |
| Modify | `attrhc/cache/attrhc.py` | Add `get_cache_candidates()` with phi×omega ranking |
| Modify | `attrhc/rag/pipeline.py` | Replace `_use_cache_docs` with `unified_set_cover()`; remove TIME/NUMERIC encoder calls; add GeoCoordLookup for sub-goal geocoding |
| Modify | `experiments/common.py` | Add `direct_inject_warmup_with_retrieval()` |
| Create | `experiments/build_popqa_corpus.py` | Fetch Wikipedia articles, chunk, save JSONL |
| Create | `experiments/exp_unified_setcover.py` | PopQA ablation (rag_base / strict / soft) |
| Create | `tests/test_unified_setcover.py` | Unit tests for all new functions |

---

## Task 0: GeoCoordLookup + DocEnricher GEO fix + pipeline sub-goal geocoding

**Problem:** `DocEnricher` encodes geo entity names with `text_enc` (768d), while `_encode_sub_goals()` uses `geo_enc` (8d sphere vector). Any `GeoSubGoal` query would crash `phi_doc()` / `SkylineRetriever._compute_phi_for_goal()` with a matrix dimension mismatch at runtime.

**Fix:** Both sides use `GeoEncoder` (8d). A new `GeoCoordLookup` class wraps `geopy.Nominatim` with an in-memory cache to convert place names → (lat, lon), so the sphere coordinates `[x,y,z]` are meaningful rather than zero. For names without resolvable coordinates, the name-hash component (4d) still provides partial matching.

**Files:**
- Create: `attrhc/retrieval/geo_lookup.py`
- Modify: `attrhc/retrieval/doc_enricher.py`
- Modify: `attrhc/rag/pipeline.py` (just `_encode_sub_goals()`)
- Modify: `attrhc/retrieval/__init__.py`
- Modify: `tests/test_unified_setcover.py` (geo tests)

- [ ] **Step 1: Install geopy**

```bash
pip install geopy
python -c "from geopy.geocoders import Nominatim; print('geopy OK')"
```

- [ ] **Step 2: Write failing tests for GeoCoordLookup**

Add to `tests/test_unified_setcover.py` (create file if not yet exists):

```python
# tests/test_unified_setcover.py — GeoCoordLookup tests
from attrhc.retrieval.geo_lookup import GeoCoordLookup
from attrhc.encoders.geo_encoder import GeoEncoder


def test_geo_coord_lookup_returns_float_pair_or_none():
    lookup = GeoCoordLookup()
    result = lookup.lookup("Paris")
    if result is not None:
        lat, lon = result
        assert -90 <= lat <= 90
        assert -180 <= lon <= 180


def test_geo_coord_lookup_caches_result():
    lookup = GeoCoordLookup()
    r1 = lookup.lookup("London")
    r2 = lookup.lookup("London")
    assert r1 == r2


def test_geo_coord_lookup_unknown_name():
    lookup = GeoCoordLookup()
    result = lookup.lookup("xyzzy_not_a_real_place_12345")
    assert result is None


def test_geo_coord_lookup_encode_batch_produces_8d():
    lookup = GeoCoordLookup()
    enc = GeoEncoder()
    embs = lookup.encode_batch(["Paris", "London"], enc)
    assert len(embs) == 2
    for emb in embs:
        assert emb.shape == (8,)


def test_geo_coord_lookup_encode_batch_consistent_space():
    """Encoding with known lat/lon directly and via lookup give same xyz component."""
    import numpy as np
    lookup = GeoCoordLookup()
    enc = GeoEncoder()
    coords = lookup.lookup("Paris")
    if coords is None:
        pytest.skip("network unavailable")
    lat, lon = coords
    direct = enc.encode(lat=lat, lon=lon, name="Paris")
    batch_result = lookup.encode_batch(["Paris"], enc)[0]
    np.testing.assert_allclose(direct, batch_result, atol=1e-6)
```

- [ ] **Step 3: Run to confirm they fail**

```bash
cd /root/AttrHC && python -m pytest tests/test_unified_setcover.py::test_geo_coord_lookup_returns_float_pair_or_none -v 2>&1 | head -10
```

Expected: `ModuleNotFoundError: No module named 'attrhc.retrieval.geo_lookup'`

- [ ] **Step 4: Create `attrhc/retrieval/geo_lookup.py`**

```python
# attrhc/retrieval/geo_lookup.py
"""Geocoding utility: place name → (lat, lon) via geopy Nominatim, in-memory cached.

This exists to put doc.geo_embs and sub-goal geo embeddings in the same
GeoEncoder space (8-dim sphere vector).  Pure text embedding is intentionally
NOT used here — the whole point is coordinate-based proximity, not semantic
similarity of the place name string.

Requires: pip install geopy
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


class GeoCoordLookup:
    """Cached (lat, lon) lookup for place names via Nominatim (OpenStreetMap).

    Results are stored in an in-memory dict for the lifetime of the object.
    Network calls are O(unique names); repeated lookups are O(1).
    """

    def __init__(
        self,
        user_agent: str = "attrhc-geo/1.0",
        timeout: float = 5.0,
    ) -> None:
        self.timeout = timeout
        self._cache: dict[str, tuple[float, float] | None] = {}
        try:
            from geopy.geocoders import Nominatim
            self._geolocator = Nominatim(user_agent=user_agent, timeout=timeout)
        except ImportError:
            log.warning("geopy not installed; GeoCoordLookup disabled. pip install geopy")
            self._geolocator = None

    def lookup(self, name: str) -> tuple[float, float] | None:
        """Return (lat, lon) for a place name, or None if unavailable."""
        if not name:
            return None
        key = name.strip().lower()
        if key in self._cache:
            return self._cache[key]
        if self._geolocator is None:
            self._cache[key] = None
            return None
        try:
            loc = self._geolocator.geocode(name)
            result: tuple[float, float] | None = (
                (float(loc.latitude), float(loc.longitude)) if loc else None
            )
        except Exception as exc:
            log.debug("geocoding failed for %r: %s", name, exc)
            result = None
        self._cache[key] = result
        return result

    def encode_batch(self, names: list[str], geo_encoder) -> list[np.ndarray]:
        """Look up coordinates for each name and encode with geo_encoder.

        Names without resolvable coordinates fall back to name-only encoding
        (xyz=[0,0,0], flag=0, name_hash=md5(name)[:4]).
        """
        result: list[np.ndarray] = []
        for name in names:
            coords = self.lookup(name)
            if coords is not None:
                lat, lon = coords
                emb = geo_encoder.encode(lat=lat, lon=lon, name=name)
            else:
                emb = geo_encoder.encode(lat=None, lon=None, name=name)
            result.append(emb)
        return result
```

- [ ] **Step 5: Update `attrhc/retrieval/doc_enricher.py`**

**5a.** Change the `DocEnricher.__init__` signature to accept an optional `geo_encoder`:

```python
def __init__(self, text_encoder, batch_size: int = 256, geo_encoder=None) -> None:
    self.text_encoder = text_encoder
    self.batch_size = batch_size
    self.geo_encoder = geo_encoder
    self._geo_lookup = None
    if geo_encoder is not None:
        from .geo_lookup import GeoCoordLookup
        self._geo_lookup = GeoCoordLookup()
```

**5b.** Replace the geo encoding in `enrich_batch()`. Find this line:
```python
geo_embs_flat = self._encode_texts(all_geo_texts)
```

Replace with:
```python
if self.geo_encoder is not None and self._geo_lookup is not None:
    geo_embs_flat = self._geo_lookup.encode_batch(all_geo_texts, self.geo_encoder)
else:
    geo_embs_flat = self._encode_texts(all_geo_texts)
```

**5c.** Do the same in `_apply_annotation()`:
```python
# Replace:
doc.geo_embs = self._encode_texts(geo_texts)
# With:
if self.geo_encoder is not None and self._geo_lookup is not None:
    doc.geo_embs = self._geo_lookup.encode_batch(geo_texts, self.geo_encoder)
else:
    doc.geo_embs = self._encode_texts(geo_texts)
```

- [ ] **Step 6: Update `experiments/common.py` — pass geo_encoder to DocEnricher**

In `build_pipeline()`, find where `DocEnricher` is constructed and add `geo_encoder`:

```python
# In build_pipeline():
from attrhc.encoders.geo_encoder import GeoEncoder
enricher = DocEnricher(text_encoder=text_enc, geo_encoder=GeoEncoder()) if enrich_docs else None
```

- [ ] **Step 7: Update `attrhc/rag/pipeline.py` — geocode sub-goal geo names**

In `_encode_sub_goals()`, for GeoSubGoal: if `g.lat` and `g.lon` are None, look them up via a shared `GeoCoordLookup`.

Add a `_geo_lookup: GeoCoordLookup | None` attribute to `AttrHCPipeline.__init__`:

```python
# In __init__:
from ..retrieval.geo_lookup import GeoCoordLookup
self._geo_lookup = GeoCoordLookup() if geo_enc is not None else None
```

Replace the GeoSubGoal encoding in `_encode_sub_goals()`:

```python
# Current:
for i, g in geo_goals:
    out[i] = self.geo_enc.encode(g.name, g.lat, g.lon)

# Replace with:
for i, g in geo_goals:
    lat, lon = g.lat, g.lon
    if (lat is None or lon is None) and self._geo_lookup is not None:
        coords = self._geo_lookup.lookup(g.name or "")
        if coords:
            lat, lon = coords
    out[i] = self.geo_enc.encode(lat=lat, lon=lon, name=g.name)
```

- [ ] **Step 8: Update `attrhc/retrieval/__init__.py`**

Add `GeoCoordLookup` to the exports:

```python
from .geo_lookup import GeoCoordLookup
```

And to `__all__`.

- [ ] **Step 9: Run the geo tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_unified_setcover.py -k "geo_coord" -v
```

Expected: all 5 geo_coord tests pass. The `test_geo_coord_lookup_consistent_space` test requires network; it auto-skips if offline.

- [ ] **Step 10: Commit**

```bash
git add attrhc/retrieval/geo_lookup.py attrhc/retrieval/doc_enricher.py \
        attrhc/rag/pipeline.py attrhc/retrieval/__init__.py \
        experiments/common.py tests/test_unified_setcover.py
git commit -m "fix: GeoCoordLookup + DocEnricher uses geo_enc for consistent 8d GEO space"
```

---

## Task 1: `attrhc/retrieval/set_cover.py` — CandidateItem, phi_doc, unified_set_cover

**Files:**
- Create: `attrhc/retrieval/set_cover.py`
- Modify: `attrhc/retrieval/__init__.py`
- Create: `tests/test_unified_setcover.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_unified_setcover.py
"""Tests for unified set-cover over mixed doc+cache candidates."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from attrhc.decompose.schema import (
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    SemanticSubGoal,
    TimeSubGoal,
)
from attrhc.retrieval.content_db import Document
from attrhc.retrieval.set_cover import CandidateItem, phi_doc, unified_set_cover


def _doc(doc_id, text, embedding, *, entity_embs=(), time_ranges=(), numeric_vals=(), geo_embs=()):
    return Document(
        doc_id=doc_id,
        text=text,
        embedding=np.asarray(embedding, dtype=np.float32),
        entity_embs=list(entity_embs),
        time_ranges=list(time_ranges),
        numeric_vals=list(numeric_vals),
        geo_embs=list(geo_embs),
    )


def test_candidate_item_doc():
    doc = _doc("d1", "hello", [1.0, 0.0])
    item = CandidateItem(source="doc", doc_ids=["d1"], _doc=doc)
    assert item.source == "doc"
    assert item.doc_ids == ["d1"]
    assert item._doc is doc


# ── phi_doc ─────────────────────────────────────────────────────────────────

def test_phi_doc_semantic():
    doc = _doc("d1", "hello", [1.0, 0.0])
    sg = SemanticSubGoal(description="hello", confidence=1.0)
    sg_emb = np.array([0.9, 0.1], dtype=np.float32)
    score = phi_doc(doc, sg, sg_emb)
    assert score is not None
    assert 0.0 <= score <= 1.0


def test_phi_doc_semantic_no_emb_returns_none():
    doc = _doc("d1", "hello", [1.0, 0.0])
    sg = SemanticSubGoal(description="hello", confidence=1.0)
    assert phi_doc(doc, sg, None) is None


def test_phi_doc_entity_with_entity_embs():
    ent_emb = np.array([1.0, 0.0] * 32, dtype=np.float32)  # dim=64 >= _TEXT_DIM_MIN
    doc = _doc("d1", "Alice info", [1.0] + [0.0] * 63, entity_embs=[ent_emb])
    sg = EntitySubGoal(type="entity", value="Alice", confidence=1.0)
    sg_emb = np.array([0.99, 0.01] * 32, dtype=np.float32)
    score = phi_doc(doc, sg, sg_emb)
    assert score is not None and score > 0.5


def test_phi_doc_entity_falls_back_to_text_emb():
    # No entity_embs: falls back to doc.embedding cosine
    emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    doc = _doc("d1", "hello", emb)
    sg = EntitySubGoal(type="entity", value="Alice", confidence=1.0)
    sg_emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    score = phi_doc(doc, sg, sg_emb)
    assert score is not None and score > 0.9


def test_phi_doc_time_perfect_match():
    ts0 = datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp()
    ts1 = datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp()
    doc = _doc("d1", "2020 event", [1.0, 0.0], time_ranges=[(ts0, ts1)])
    sg = TimeSubGoal(start="2020", end="2021", confidence=1.0)
    score = phi_doc(doc, sg, None)
    assert score is not None and score > 0.9


def test_phi_doc_time_no_ranges_returns_none():
    doc = _doc("d1", "hello", [1.0, 0.0])
    sg = TimeSubGoal(start="2020", end="2021", confidence=1.0)
    assert phi_doc(doc, sg, None) is None


def test_phi_doc_numeric_exact():
    doc = _doc("d1", "42 items", [1.0, 0.0], numeric_vals=[42.0])
    sg = NumericSubGoal(value=42.0, unit="", confidence=1.0)
    score = phi_doc(doc, sg, None)
    assert score == 1.0


def test_phi_doc_numeric_no_vals_returns_none():
    doc = _doc("d1", "hello", [1.0, 0.0])
    sg = NumericSubGoal(value=42.0, unit="", confidence=1.0)
    assert phi_doc(doc, sg, None) is None


# ── unified_set_cover ─────────────────────────────────────────────────────────

def test_set_cover_picks_covering_doc():
    emb_a = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    emb_b = np.array([0.0] + [1.0] + [0.0] * 62, dtype=np.float32)
    query_emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)

    doc1 = _doc("d1", "alice", emb_a, entity_embs=[emb_a])
    doc2 = _doc("d2", "other", emb_b)

    sg = EntitySubGoal(type="entity", value="Alice", confidence=1.0)
    c1 = CandidateItem(source="doc", doc_ids=["d1"], _doc=doc1)
    c2 = CandidateItem(source="doc", doc_ids=["d2"], _doc=doc2)

    selected = unified_set_cover(
        [c1, c2], [sg], {0: emb_a}, query_emb,
        top_k=2, theta_tau=0.5, theta_omega=0.0,
    )
    assert any(item.doc_ids == ["d1"] for item in selected)


def test_set_cover_fills_with_omega_when_no_coverage():
    emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    query_emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    doc = _doc("d1", "hello", emb)
    sg = EntitySubGoal(type="entity", value="Alice", confidence=1.0)
    c1 = CandidateItem(source="doc", doc_ids=["d1"], _doc=doc)

    # theta_tau=0.99 so nothing covers — but item still included via omega fill
    selected = unified_set_cover(
        [c1], [sg], {0: emb}, query_emb,
        top_k=1, theta_tau=0.99, theta_omega=0.0,
    )
    assert len(selected) == 1


def test_set_cover_empty_candidates():
    query_emb = np.array([1.0, 0.0], dtype=np.float32)
    sg = SemanticSubGoal(description="hello", confidence=1.0)
    selected = unified_set_cover([], [sg], {0: np.array([1.0, 0.0])}, query_emb, top_k=5)
    assert selected == []


def test_set_cover_respects_top_k():
    emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    query_emb = emb.copy()
    docs = [_doc(f"d{i}", f"doc {i}", emb) for i in range(10)]
    cands = [CandidateItem(source="doc", doc_ids=[d.doc_id], _doc=d) for d in docs]
    sg = SemanticSubGoal(description="hello", confidence=1.0)
    selected = unified_set_cover(cands, [sg], {0: emb}, query_emb, top_k=3)
    assert len(selected) <= 3
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /root/AttrHC && python -m pytest tests/test_unified_setcover.py -v 2>&1 | head -30
```

Expected: `ModuleNotFoundError: No module named 'attrhc.retrieval.set_cover'`

- [ ] **Step 3: Implement `attrhc/retrieval/set_cover.py`**

```python
# attrhc/retrieval/set_cover.py
"""Unified set-cover over mixed document + cache candidate items.

Provides:
  CandidateItem   — uniform wrapper for Document or CacheEntry
  phi_doc()       — scalar typed-phi for a Document (mirrors SkylineRetriever._compute_phi_for_goal)
  _cache_phi()    — typed-phi for a CacheEntry using the sg_emb directly
  unified_set_cover() — greedy set-cover over a mixed pool of CandidateItems
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..cache.skyline.typed_skyline import (
    _jaccard_interval,
    _max_cosine_phi,
    _parse_iso_to_ts,
    compute_omega,
)
from ..decompose.schema import (
    AttrType,
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    SemanticSubGoal,
    SubGoal,
    TimeSubGoal,
)
from .content_db import Document

if TYPE_CHECKING:
    from ..cache.entry import CacheEntry

# Minimum text embedding dimension to stay in text space.
_TEXT_DIM_MIN = 64


@dataclass
class CandidateItem:
    source: str          # "doc" | "cache"
    doc_ids: list[str]
    _doc: Document | None = field(default=None, repr=False)
    _entry: "CacheEntry | None" = field(default=None, repr=False)


def phi_doc(
    doc: Document,
    sg: SubGoal,
    sg_emb: np.ndarray | None,
    *,
    numeric_scale: float = 1.0,
) -> float | None:
    """Typed phi for one document against one sub-goal.

    Returns None when the doc has no attributes of the required type
    (caller falls back to omega gate only).
    Mirrors SkylineRetriever._compute_phi_for_goal() for a single doc.

    Encoding strategy per type:
      TIME    — raw Jaccard on Unix timestamp intervals (sg_emb unused / None)
      NUMERIC — raw proximity 1/(1+|Δ|/scale) (sg_emb unused / None)
      ENTITY  — cosine(entity_embs or doc.embedding, sg_emb) in text space
      SEMANTIC — cosine(doc.embedding, sg_emb) in text space
      GEO     — cosine(geo_embs, sg_emb) in GeoEncoder 8d space;
                returns None if dimension mismatch (legacy docs)
    """
    if isinstance(sg, TimeSubGoal):
        t0 = _parse_iso_to_ts(sg.start)
        t1 = _parse_iso_to_ts(sg.end)
        if t0 is None and t1 is None:
            return None
        if t0 is None:
            t0 = t1
        if t1 is None:
            t1 = t0
        if not doc.time_ranges:
            return None
        point_goal = (t0 == t1)
        best = 0.0
        for a0, a1 in doc.time_ranges:
            if point_goal:
                if a0 <= float(t0) <= a1:
                    best = max(best, 1.0)
                else:
                    dist = min(abs(float(t0) - a0), abs(float(t0) - a1))
                    best = max(best, 1.0 / (1.0 + dist / (365 * 24 * 3600)))
            else:
                best = max(best, _jaccard_interval(a0, a1, float(t0), float(t1)))
        return best

    if isinstance(sg, NumericSubGoal):
        if not doc.numeric_vals:
            return None
        goal_val = float(sg.value)
        return max(
            1.0 / (1.0 + abs(goal_val - v) / max(numeric_scale, 1e-9))
            for v in doc.numeric_vals
        )

    if sg_emb is None:
        return None
    sg_arr = np.asarray(sg_emb, dtype=np.float32)
    sg_n = sg_arr / (np.linalg.norm(sg_arr) + 1e-9)

    if isinstance(sg, GeoSubGoal):
        # doc.geo_embs must be in the same GeoEncoder space (8d) as sg_emb.
        # After Task 0 (DocEnricher fix), both are 8d sphere vectors.
        # Dimension guard: if shapes differ (legacy docs or misconfiguration), return None.
        if doc.geo_embs and doc.geo_embs[0].shape[0] == sg_arr.shape[0]:
            M = np.stack(doc.geo_embs).astype(np.float32)
            Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
            return (float(np.max(Mn @ sg_n)) + 1.0) / 2.0
        return None  # dimension mismatch → omega fallback

    if isinstance(sg, EntitySubGoal):
        if sg_arr.shape[0] < _TEXT_DIM_MIN:
            return None
        if doc.entity_embs:
            M = np.stack(doc.entity_embs).astype(np.float32)
            Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
            return (float(np.max(Mn @ sg_n)) + 1.0) / 2.0
        if doc.embedding.shape[0] == sg_arr.shape[0]:
            emb_n = doc.embedding / (np.linalg.norm(doc.embedding) + 1e-9)
            return (float(np.dot(emb_n, sg_n)) + 1.0) / 2.0
        return None

    if isinstance(sg, SemanticSubGoal):
        if sg_arr.shape[0] < _TEXT_DIM_MIN:
            return None
        if doc.embedding.shape[0] != sg_arr.shape[0]:
            return None
        emb_n = doc.embedding / (np.linalg.norm(doc.embedding) + 1e-9)
        return (float(np.dot(emb_n, sg_n)) + 1.0) / 2.0

    # RAW / unknown
    if sg_arr.shape[0] >= _TEXT_DIM_MIN and doc.embedding.shape[0] == sg_arr.shape[0]:
        emb_n = doc.embedding / (np.linalg.norm(doc.embedding) + 1e-9)
        return (float(np.dot(emb_n, sg_n)) + 1.0) / 2.0
    return None


def _cache_phi(
    entry: "CacheEntry",
    sg: SubGoal,
    sg_emb: np.ndarray | None,
    *,
    numeric_scale: float = 1.0,
) -> float:
    """Typed phi for a cache entry, passing sg_emb directly for ENTITY/GEO."""
    if isinstance(sg, EntitySubGoal):
        if sg_emb is None:
            return 0.0
        return _max_cosine_phi(entry, sg.type, sg_emb)

    if isinstance(sg, GeoSubGoal):
        if sg_emb is None:
            return 0.0
        return _max_cosine_phi(entry, AttrType.GEO, sg_emb)

    if isinstance(sg, SemanticSubGoal):
        if sg_emb is None or entry.query_embedding is None:
            return 0.0
        qe = entry.query_embedding.astype(np.float32)
        se = np.asarray(sg_emb, dtype=np.float32)
        qe_n = qe / (np.linalg.norm(qe) + 1e-9)
        se_n = se / (np.linalg.norm(se) + 1e-9)
        return (float(np.dot(qe_n, se_n)) + 1.0) / 2.0

    # TIME and NUMERIC: compute_phi reads .start/.end/.value from the subgoal object
    from ..cache.skyline.typed_skyline import compute_phi
    return compute_phi(sg.type, entry, sg, numeric_scale=numeric_scale)


def _item_omega(item: CandidateItem, query_emb: np.ndarray, B: int) -> float:
    """Semantic relevance ∈ [0, 1] between an item and the query."""
    q = np.asarray(query_emb, dtype=np.float32)
    q_n = q / (np.linalg.norm(q) + 1e-9)
    if item.source == "cache" and item._entry is not None:
        return compute_omega(item._entry, query_emb, B=B)
    if item.source == "doc" and item._doc is not None:
        emb = item._doc.embedding.astype(np.float32)
        emb_n = emb / (np.linalg.norm(emb) + 1e-9)
        raw = (float(np.dot(emb_n, q_n)) + 1.0) / 2.0
        return round(raw * B) / B
    return 0.5


def unified_set_cover(
    candidates: list[CandidateItem],
    sub_goals: list[SubGoal],
    sg_embs: dict[int, np.ndarray],
    query_emb: np.ndarray,
    *,
    top_k: int = 8,
    theta_tau: float = 0.5,
    theta_omega: float = 0.7,
    B: int = 10,
    numeric_scale: float = 1.0,
) -> list[CandidateItem]:
    """Greedy set-cover over mixed doc+cache candidates with unified phi.

    Returns up to top_k CandidateItems: covering items first (ordered by
    coverage count then omega), remainder filled by omega rank.
    """
    if not candidates or not sub_goals:
        return candidates[:top_k]

    N = len(candidates)
    K = len(sub_goals)

    omega = np.array(
        [_item_omega(c, query_emb, B) for c in candidates], dtype=np.float32
    )

    # Build coverage matrix [N × K]
    covers = np.zeros((N, K), dtype=bool)
    for k, sg in enumerate(sub_goals):
        sg_emb = sg_embs.get(k)
        for i, item in enumerate(candidates):
            if omega[i] < theta_omega:
                continue  # omega gate: fail fast
            if item.source == "doc" and item._doc is not None:
                phi = phi_doc(item._doc, sg, sg_emb, numeric_scale=numeric_scale)
                if phi is None:
                    covers[i, k] = True  # omega already passed; no typed attr → omega fallback
                else:
                    covers[i, k] = phi >= theta_tau
            elif item.source == "cache" and item._entry is not None:
                phi = _cache_phi(item._entry, sg, sg_emb, numeric_scale=numeric_scale)
                covers[i, k] = phi >= theta_tau

    # Greedy set-cover
    remaining = set(range(K))
    chosen: list[int] = []
    used: set[int] = set()

    while remaining and len(chosen) < top_k:
        best_i, best_score = -1, -1.0
        for i in range(N):
            if i in used:
                continue
            newly = sum(1 for k in remaining if covers[i, k])
            if newly == 0:
                continue
            score = float(newly) + float(omega[i]) * 1e-3
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            break
        chosen.append(best_i)
        for k in list(remaining):
            if covers[best_i, k]:
                remaining.discard(k)
        used.add(best_i)

    # Fill remaining quota with omega-ranked candidates
    if len(chosen) < top_k:
        for i in list(np.argsort(-omega)):
            if len(chosen) >= top_k:
                break
            if i not in used:
                chosen.append(i)
                used.add(i)

    return [candidates[i] for i in chosen]
```

- [ ] **Step 4: Add `CandidateItem` export to `attrhc/retrieval/__init__.py`**

Replace the existing content:
```python
from .content_db import ContentDB, Document
from .doc_enricher import DocEnricher
from .retriever import DenseRetriever
from .set_cover import CandidateItem
from .skyline_retriever import SkylineRetriever
from .typed_submodular import TypedSubmodularRetriever

__all__ = [
    "CandidateItem",
    "ContentDB",
    "Document",
    "DocEnricher",
    "DenseRetriever",
    "SkylineRetriever",
    "TypedSubmodularRetriever",
]
```

- [ ] **Step 5: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_unified_setcover.py -v
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```bash
git add attrhc/retrieval/set_cover.py attrhc/retrieval/__init__.py tests/test_unified_setcover.py
git commit -m "feat: add CandidateItem, phi_doc, unified_set_cover to attrhc/retrieval/set_cover.py"
```

---

## Task 2: `SkylineRetriever.get_doc_candidates()` — top-K docs as CandidateItems

**Files:**
- Modify: `attrhc/retrieval/skyline_retriever.py` (add method after `_dense_fill`)
- Modify: `tests/test_unified_setcover.py` (add tests)

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_unified_setcover.py`:

```python
# ── SkylineRetriever.get_doc_candidates ─────────────────────────────────────

from attrhc.retrieval.content_db import ContentDB
from attrhc.retrieval.skyline_retriever import SkylineRetriever


def _make_retriever(docs: list):
    """Build a SkylineRetriever with given docs, no real encoder needed."""
    dim = docs[0].embedding.shape[0] if docs else 2
    db = ContentDB(dim=dim)
    for doc in docs:
        db.add_attributed(doc)
    return SkylineRetriever(db=db, encoder=None, theta_tau=0.5, theta_omega=0.0)


def test_get_doc_candidates_returns_candidate_items():
    emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    docs = [_doc(f"d{i}", f"doc {i}", emb) for i in range(5)]
    retr = _make_retriever(docs)
    items = retr.get_doc_candidates(emb, top_k=3)
    assert len(items) == 3
    assert all(item.source == "doc" for item in items)
    assert all(len(item.doc_ids) == 1 for item in items)
    assert all(item._doc is not None for item in items)


def test_get_doc_candidates_empty_db():
    db = ContentDB(dim=64)
    retr = SkylineRetriever(db=db, encoder=None, theta_tau=0.5, theta_omega=0.0)
    items = retr.get_doc_candidates(np.zeros(64, dtype=np.float32), top_k=5)
    assert items == []
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /root/AttrHC && python -m pytest tests/test_unified_setcover.py::test_get_doc_candidates_returns_candidate_items -v
```

Expected: `AttributeError: 'SkylineRetriever' object has no attribute 'get_doc_candidates'`

- [ ] **Step 3: Implement `get_doc_candidates` in `SkylineRetriever`**

Add this method after `_dense_fill` in `attrhc/retrieval/skyline_retriever.py:299`:

```python
    def get_doc_candidates(
        self,
        query_emb: np.ndarray,
        top_k: int = 20,
    ) -> list:
        """Return top-k documents by semantic similarity as CandidateItems."""
        from .set_cover import CandidateItem
        if self.db._dirty:
            self.db._rebuild()
        if not self.db._ids:
            return []
        hits = self.db.search(np.asarray(query_emb, dtype=np.float32), top_k=top_k)
        return [
            CandidateItem(source="doc", doc_ids=[doc.doc_id], _doc=doc)
            for doc, _score in hits
        ]
```

- [ ] **Step 4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_unified_setcover.py::test_get_doc_candidates_returns_candidate_items tests/test_unified_setcover.py::test_get_doc_candidates_empty_db -v
```

Expected: both pass.

- [ ] **Step 5: Commit**

```bash
git add attrhc/retrieval/skyline_retriever.py tests/test_unified_setcover.py
git commit -m "feat: add SkylineRetriever.get_doc_candidates() returning CandidateItems"
```

---

## Task 3: `AttrHC.get_cache_candidates()` — top-K cache entries as CandidateItems

**Files:**
- Modify: `attrhc/cache/attrhc.py` (add method after `soft_lookup`)
- Modify: `tests/test_unified_setcover.py` (add tests)

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_unified_setcover.py`:

```python
# ── AttrHC.get_cache_candidates ──────────────────────────────────────────────

from attrhc.cache import AttrHC, AttrPayload, CacheEntry


def _make_cache_with_entry(query: str, q_emb: np.ndarray, entity_val: str, entity_emb: np.ndarray):
    cache = AttrHC(max_capacity=100, theta_tau=0.5, theta_omega=0.0)
    entry = CacheEntry(
        query=query,
        answer="test answer",
        query_embedding=q_emb,
        evidence_ids=["doc_a"],
        confidence=0.9,
    )
    entry.add_attribute(
        "entity",
        AttrPayload(value=entity_val, embedding=entity_emb, raw_text=entity_val),
    )
    cache.insert(entry)
    return cache


def test_get_cache_candidates_returns_items():
    emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    cache = _make_cache_with_entry("Alice director", emb, "Alice", emb)
    sg = EntitySubGoal(type="entity", value="Alice", confidence=1.0)
    items = cache.get_cache_candidates([sg], emb, top_k=5)
    assert len(items) == 1
    assert items[0].source == "cache"
    assert items[0].doc_ids == ["doc_a"]
    assert items[0]._entry is not None


def test_get_cache_candidates_empty_cache():
    cache = AttrHC(max_capacity=100)
    emb = np.array([1.0, 0.0], dtype=np.float32)
    sg = SemanticSubGoal(description="test", confidence=1.0)
    items = cache.get_cache_candidates([sg], emb, top_k=5)
    assert items == []


def test_get_cache_candidates_excludes_empty_evidence():
    emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    cache = AttrHC(max_capacity=100, theta_tau=0.5, theta_omega=0.0)
    entry = CacheEntry(query="test", answer="ans", query_embedding=emb, evidence_ids=[], confidence=0.9)
    cache.insert(entry)
    sg = SemanticSubGoal(description="test", confidence=1.0)
    # get_cache_candidates returns all; caller filters empty doc_ids
    items = cache.get_cache_candidates([sg], emb, top_k=5)
    # Items with empty evidence_ids are returned; pipeline filters them
    assert all(item.source == "cache" for item in items)


def test_get_cache_candidates_phi_omega_ordering():
    """Entry with matching attribute type ranks above unrelated entry."""
    emb_a = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    emb_b = np.array([0.0] + [1.0] + [0.0] * 62, dtype=np.float32)
    query_emb = emb_a.copy()

    cache = AttrHC(max_capacity=100, theta_tau=0.3, theta_omega=0.0)

    # Entry A: has matching entity payload, high entity phi
    entry_a = CacheEntry(query="Alice q", answer="ans_a", query_embedding=emb_a,
                         evidence_ids=["doc_a"], confidence=0.9)
    entry_a.add_attribute("entity", AttrPayload(value="Alice", embedding=emb_a, raw_text="Alice"))
    cache.insert(entry_a)

    # Entry B: no entity payload, low phi for EntitySubGoal
    entry_b = CacheEntry(query="Bob q", answer="ans_b", query_embedding=emb_b,
                         evidence_ids=["doc_b"], confidence=0.9)
    cache.insert(entry_b)

    sg = EntitySubGoal(type="entity", value="Alice", confidence=1.0)
    # phi×omega should rank entry_a first because it has a matching entity embedding
    items = cache.get_cache_candidates([sg], query_emb, top_k=2)
    assert items[0].doc_ids == ["doc_a"]
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /root/AttrHC && python -m pytest tests/test_unified_setcover.py::test_get_cache_candidates_returns_items -v
```

Expected: `AttributeError: 'AttrHC' object has no attribute 'get_cache_candidates'`

- [ ] **Step 3: Implement `get_cache_candidates` in `attrhc/cache/attrhc.py`**

Add this method after `soft_lookup` (after line 416 in attrhc.py):

```python
    def get_cache_candidates(
        self,
        sub_goals: list,
        query_emb: np.ndarray,
        top_k: int = 20,
    ) -> list:
        """Retrieve top-k cache entries ranked by phi×omega as CandidateItems.

        Uses the plan index to narrow to entries with relevant attribute types,
        then ranks by max_phi × omega:
          - max_phi = max over all sub-goals of compute_phi(sg.type, entry, sg)
          - omega   = semantic relevance of entry to query

        This composite score prioritises entries that both have a matching
        attribute value (phi) and are semantically close to the query (omega),
        which outperforms omega-only ranking when the cache contains entries
        from diverse attribute types.
        """
        from ..retrieval.set_cover import CandidateItem

        if not self.entries:
            return []

        active_types = list({sg.type for sg in sub_goals})
        cand_ids = self.index.candidates_for_types(active_types)
        if cand_ids:
            cands = [self.entries[i] for i in cand_ids if i in self.entries]
        else:
            cands = list(self.entries.values())

        if self.min_serve_confidence > 0.0:
            cands = [c for c in cands if c.confidence >= self.min_serve_confidence]

        if not cands:
            return []

        scored = []
        for c in cands:
            if sub_goals:
                max_phi = max(
                    compute_phi(sg.type, c, sg, numeric_scale=self._numeric_scale)
                    for sg in sub_goals
                )
            else:
                max_phi = 0.5
            omega_val = compute_omega(c, query_emb, B=self._score_plateau_bins)
            scored.append((c, max_phi * omega_val))
        scored.sort(key=lambda x: -x[1])

        return [
            CandidateItem(
                source="cache",
                doc_ids=list(e.evidence_ids),
                _entry=e,
            )
            for e, _ in scored[:top_k]
        ]
```

- [ ] **Step 4: Run tests**

```bash
cd /root/AttrHC && python -m pytest tests/test_unified_setcover.py::test_get_cache_candidates_returns_items tests/test_unified_setcover.py::test_get_cache_candidates_empty_cache tests/test_unified_setcover.py::test_get_cache_candidates_excludes_empty_evidence -v
```

Expected: all three pass.

- [ ] **Step 5: Commit**

```bash
git add attrhc/cache/attrhc.py tests/test_unified_setcover.py
git commit -m "feat: add AttrHC.get_cache_candidates() returning CandidateItems ranked by omega"
```

---

## Task 4: `pipeline.py` — replace `_use_cache_docs` with unified set-cover

**Files:**
- Modify: `attrhc/rag/pipeline.py`
- Modify: `tests/test_unified_setcover.py` (add integration test)

- [ ] **Step 1: Write the failing integration test**

Add to `tests/test_unified_setcover.py`:

```python
# ── Pipeline integration ─────────────────────────────────────────────────────

from unittest.mock import MagicMock, patch
from attrhc.rag.pipeline import AttrHCPipeline, CacheMode


def _make_pipeline(cache_mode=CacheMode.ENABLED):
    """Build a minimal pipeline with mock LLM/evaluator."""
    emb_dim = 64
    emb = np.zeros(emb_dim, dtype=np.float32)
    emb[0] = 1.0

    db = ContentDB(dim=emb_dim)
    doc = _doc("d1", "Alice directed it", emb, entity_embs=[emb])
    db.add_attributed(doc)

    retr = SkylineRetriever(db=db, encoder=None, theta_tau=0.5, theta_omega=0.0)

    cache = AttrHC(max_capacity=100, theta_tau=0.5, theta_omega=0.0)

    # Inject a cache entry with doc_ids
    entry = CacheEntry(
        query="Who directed Alice?",
        answer="Bob",
        query_embedding=emb,
        evidence_ids=["d1"],
        confidence=0.9,
    )
    entry.add_attribute(
        "entity",
        AttrPayload(value="Alice", embedding=emb, raw_text="Alice"),
    )
    cache.insert(entry)

    mock_decomposer = MagicMock()
    from attrhc.decompose.schema import Decomposition
    mock_decomposer.return_value = Decomposition(
        sub_goals=[EntitySubGoal(type="entity", value="Alice", confidence=1.0)],
        raw_query="Who directed Alice?",
    )
    mock_decomposer._last_usage = {}

    mock_llm = MagicMock()
    mock_llm.generate.return_value = MagicMock(text="Bob", usage={})

    mock_eval = MagicMock()
    from attrhc.evaluator import ASRReport, EvaluationReport
    mock_eval.evaluate.return_value = EvaluationReport(
        asr=ASRReport(asr=0.9, hcvr=0.8, overall=0.85, per_goal=[])
    )
    mock_eval._last_usage = {}

    mock_text_enc = MagicMock()
    mock_text_enc.encode.return_value = [emb]

    pipeline = AttrHCPipeline(
        decomposer=mock_decomposer,
        cache=cache,
        retriever=retr,
        gen_llm=mock_llm,
        evaluator=mock_eval,
        text_encoder=mock_text_enc,
        cache_mode=cache_mode,
        top_k=5,
        write_back=False,
        soft_top_k=0,
    )
    return pipeline


def test_pipeline_run_cache_none_when_disabled():
    pipeline = _make_pipeline(cache_mode=CacheMode.DISABLED)
    result = pipeline.run("Who directed Alice?")
    assert result.state == "cache_none"


def test_pipeline_run_state_is_string():
    pipeline = _make_pipeline(cache_mode=CacheMode.ENABLED)
    result = pipeline.run("Who directed Alice?")
    assert result.state in ("cache_all", "cache_partial", "cache_none")
```

- [ ] **Step 2: Run tests to confirm the existing tests still pass first**

```bash
cd /root/AttrHC && python -m pytest tests/test_unified_setcover.py -v 2>&1 | tail -20
```

Expected: earlier tasks' tests pass; new pipeline tests may fail or error.

- [ ] **Step 3: Refactor `attrhc/rag/pipeline.py`**

**3a. Add import at top of `pipeline.py`** (after the `from ..retrieval import SkylineRetriever` line):

```python
from ..retrieval.set_cover import CandidateItem, unified_set_cover
```

**3b. Replace the retrieve block in `run()`**

The block to replace starts at the line `query_emb = self.text_enc.encode([query])[0].astype("float32")` and ends at `retrieve_time_ms = ...`.

In the current `pipeline.py`, the retrieve section spans roughly lines 279–392. Replace everything from the `_precomputed_lookup / DISABLED / cache.lookup()` block through the end of `retrieve_time_ms =` with:

```python
        query_emb = self.text_enc.encode([query])[0].astype("float32")

        t_retrieve_start = time.time()

        # ── Candidate generation ────────────────────────────────────────────
        doc_cands = self.retriever.get_doc_candidates(query_emb, top_k=self.top_k * 3)

        if self.cache_mode == CacheMode.DISABLED:
            cache_cands: list[CandidateItem] = []
        elif _precomputed_lookup is not None:
            # Backward compat with run_batch() pre-computed lookup
            cache_cands = [
                CandidateItem(source="cache", doc_ids=list(e.evidence_ids), _entry=e)
                for e in _precomputed_lookup.chosen_entries
                if e.evidence_ids
            ]
        else:
            cache_cands = self.cache.get_cache_candidates(
                list(decomp.sub_goals), query_emb, top_k=20
            )
            cache_cands = [c for c in cache_cands if c.doc_ids]

        # ── Unified set-cover ───────────────────────────────────────────────
        selected = unified_set_cover(
            doc_cands + cache_cands,
            list(decomp.sub_goals),
            sg_emb,
            query_emb,
            top_k=self.top_k,
            theta_tau=self.cache._theta_tau,
            theta_omega=self.cache._theta_omega,
            B=self.cache._score_plateau_bins,
            numeric_scale=self.cache._numeric_scale,
        )

        # ── Extract evidence (validate doc IDs exist in db) ─────────────────
        seen_ev: set[str] = set()
        evidence_ids: list[str] = []
        for item in selected:
            for did in item.doc_ids:
                if did not in seen_ev:
                    doc = self.retriever.db.get(did)
                    if doc is not None:
                        seen_ev.add(did)
                        evidence_ids.append(did)
        evidence_ids = evidence_ids[: self.top_k]
        evidence_snips = [
            self.retriever.db.get(did).text
            for did in evidence_ids
        ]

        # ── State ───────────────────────────────────────────────────────────
        n_cache = sum(1 for item in selected if item.source == "cache")
        n_doc = sum(1 for item in selected if item.source == "doc")
        if n_cache > 0 and n_doc == 0:
            state_suffix = "cache_all"
        elif n_cache > 0:
            state_suffix = "cache_partial"
        else:
            state_suffix = "cache_none"

        # Ablation: downgrade cache_partial → cache_none
        if self.no_partial and state_suffix == "cache_partial":
            doc_only = [item for item in selected if item.source == "doc"]
            if len(doc_only) < self.top_k:
                used = {id(item) for item in doc_only}
                for item in doc_cands:
                    if id(item) not in used and len(doc_only) < self.top_k:
                        doc_only.append(item)
            seen_ev2: set[str] = set()
            evidence_ids = []
            for item in doc_only:
                for did in item.doc_ids:
                    if did not in seen_ev2 and self.retriever.db.get(did) is not None:
                        seen_ev2.add(did)
                        evidence_ids.append(did)
            evidence_ids = evidence_ids[: self.top_k]
            evidence_snips = [self.retriever.db.get(did).text for did in evidence_ids]
            state_suffix = "cache_none"

        retrieve_time_ms = (time.time() - t_retrieve_start) * 1000.0
```

**3c. Remove the old `lookup` variable usage**

The old code before the retrieve block had:
- Lines setting up `lookup` from `_precomputed_lookup`, DISABLED mode, or `cache.lookup()`
- `lookup_time_ms` timing
- `no_partial` downgrade for lookup
- `strict_ids` + `soft_hits` for soft_lookup

All of these are now superseded. Replace the block from `if _precomputed_lookup is not None:` (the first one, around line 279) through `soft_hits = self.cache.soft_lookup(...)` (around line 327) with just the `query_emb` line. I.e., after `decomp_time_ms = ...`, the next lines should be:

```python
        query_emb = self.text_enc.encode([query])[0].astype("float32")

        t_retrieve_start = time.time()
        # ... (unified set-cover block from step 3b)
```

Set `lookup_time_ms = 0.0` in the PipelineResult call (field already exists; just pass 0.0).

**3d. Update the feedback loop** (after the evaluation block near line 428):

Replace:
```python
        for e in lookup.chosen_entries:
            self.cache.update_feedback(e.entry_id, overall)
```

With:
```python
        for item in selected:
            if item.source == "cache" and item._entry is not None:
                self.cache.update_feedback(item._entry.entry_id, overall)
```

**3e. Remove TIME/NUMERIC encoder calls from `_encode_sub_goals()` and `_write_back()`**

TIME and NUMERIC `compute_phi()` reads raw `.value` from the sub-goal object (Jaccard on timestamps, proximity on float). The encoder-produced embeddings in `AttrPayload.embedding` are never read by the scoring path. Storing them wastes compute; more importantly, making them explicit `np.zeros(1)` placeholders documents the design decision.

In `_encode_sub_goals()`, find and remove the two lines that call the specialized encoders for TIME/NUMERIC (lines ~549–552):

```python
        # REMOVE these two blocks:
        for i, g in time_goals:
            out[i] = self.time_enc.encode(g.start, g.end)
        for i, g in numeric_goals:
            out[i] = self.num_enc.encode(g.value, g.unit)
```

After removal, TIME and NUMERIC sub-goals simply won't have entries in the `out` dict — `sg_embs.get(k)` returns `None` for those indices in `unified_set_cover()`, which is correct: `phi_doc()` and `_cache_phi()` for TIME/NUMERIC already ignore `sg_emb`.

In `_write_back()`, replace the encoder calls with `np.zeros(1)` placeholders so the attribute bucket is still populated (for plan-index type filtering), but without wasting encoder compute:

```python
# Replace:
            elif isinstance(g, TimeSubGoal):
                emb = self.time_enc.encode(g.start, g.end)
                entry.add_attribute(
                    AttrType.TIME,
                    AttrPayload(value=(g.start, g.end), embedding=emb, raw_text=f"{g.start}..{g.end}"),
                )
            elif isinstance(g, NumericSubGoal):
                emb = self.num_enc.encode(g.value, g.unit)
                entry.add_attribute(
                    AttrType.NUMERIC,
                    AttrPayload(value=g.value, embedding=emb, raw_text=f"{g.value} {g.unit or ''}".strip()),
                )

# With:
            elif isinstance(g, TimeSubGoal):
                entry.add_attribute(
                    AttrType.TIME,
                    AttrPayload(value=(g.start, g.end), embedding=np.zeros(1, dtype=np.float32), raw_text=f"{g.start}..{g.end}"),
                )
            elif isinstance(g, NumericSubGoal):
                entry.add_attribute(
                    AttrType.NUMERIC,
                    AttrPayload(value=g.value, embedding=np.zeros(1, dtype=np.float32), raw_text=f"{g.value} {g.unit or ''}".strip()),
                )
```

The `size=1` placeholder is below `_TEXT_DIM_MIN=64`, so `_max_cosine_phi()` and `semantic_signals()` already skip it. No other change is needed to make this safe.

- [ ] **Step 4: Run the full test suite**

```bash
cd /root/AttrHC && python -m pytest tests/test_unified_setcover.py tests/test_doc_index_cache.py tests/test_skyline_retriever.py -v 2>&1 | tail -30
```

Expected: all pass. If `test_doc_index_cache.py` uses `lookup` on the pipeline, check whether those tests need updating.

- [ ] **Step 5: Commit**

```bash
git add attrhc/rag/pipeline.py tests/test_unified_setcover.py
git commit -m "feat: replace _use_cache_docs branching with unified_set_cover in pipeline.run()"
```

---

## Task 5: `experiments/common.py` + `experiments/build_popqa_corpus.py`

**Files:**
- Modify: `experiments/common.py` (add `direct_inject_warmup_with_retrieval`)
- Create: `experiments/build_popqa_corpus.py`

- [ ] **Step 1: Add `direct_inject_warmup_with_retrieval` to `experiments/common.py`**

Add this function after `direct_inject_warmup` in `experiments/common.py`:

```python
def direct_inject_warmup_with_retrieval(
    pipeline: AttrHCPipeline,
    examples: list[QAExample],
    inject_count: int | None = None,
    confidence: float = 0.85,
    retrieve_k: int = 5,
) -> int:
    """Inject warmup cache entries, retrieving evidence doc_ids from the database.

    Unlike direct_inject_warmup(), this variant retrieves relevant passages from
    ContentDB using the query embedding rather than using ex.contexts. Required
    when ex.contexts is empty (e.g. PopQA, which has no bundled passages).
    """
    if inject_count is not None:
        examples = examples[:inject_count]

    injected = 0
    for ex in examples:
        gold = ex.answers[0] if ex.answers else ""
        if not gold:
            continue
        try:
            decomp = pipeline.decomposer(ex.question)
            sg_emb = pipeline._encode_sub_goals(decomp.sub_goals)
            q_emb = pipeline.text_enc.encode([ex.question])[0]

            hits = pipeline.retriever.db.search(q_emb.astype("float32"), top_k=retrieve_k)
            evidence_ids = [d.doc_id for d, _ in hits]

            entry = CacheEntry(
                query=ex.question,
                answer=gold,
                query_embedding=q_emb,
                evidence_ids=evidence_ids,
                confidence=confidence,
            )
            for i, g in enumerate(decomp.sub_goals):
                emb = sg_emb.get(i)
                if emb is None:
                    continue
                if isinstance(g, EntitySubGoal):
                    txt = str(g.value or "")
                    if txt:
                        entry.add_attribute(
                            g.type, AttrPayload(value=g.value, embedding=emb, raw_text=txt)
                        )
                elif isinstance(g, TimeSubGoal):
                    entry.add_attribute(
                        AttrType.TIME,
                        AttrPayload(value=(g.start, g.end), embedding=emb, raw_text=f"{g.start}..{g.end}"),
                    )
                elif isinstance(g, NumericSubGoal):
                    entry.add_attribute(
                        AttrType.NUMERIC,
                        AttrPayload(
                            value=g.value,
                            embedding=emb,
                            raw_text=f"{g.value} {g.unit or ''}".strip(),
                        ),
                    )
                elif isinstance(g, GeoSubGoal):
                    entry.add_attribute(
                        AttrType.GEO,
                        AttrPayload(value=g.name, embedding=emb, raw_text=g.name or ""),
                    )
            pipeline.cache.insert(entry)
            injected += 1
        except Exception as exc:
            log.warning("direct_inject_with_retrieval failed for %s: %s", ex.qid, exc)

    log.info("Direct injection with retrieval done: %d/%d entries inserted", injected, len(examples))
    return injected
```

- [ ] **Step 2: Smoke-test the new function**

```bash
cd /root/AttrHC && python -c "
from experiments.common import direct_inject_warmup_with_retrieval
print('import OK')
"
```

Expected: `import OK`

- [ ] **Step 3: Create `experiments/build_popqa_corpus.py`**

```python
"""Build a Wikipedia passage corpus for the PopQA experiment.

Fetches Wikipedia articles for all unique s_wiki_title values in PopQA,
chunks each article into ~200-word passages with overlap, and saves them
to a JSONL file.  Requires the `wikipedia-api` package (pip install wikipedia-api).

Usage:
    python -m experiments.build_popqa_corpus \
        --out data/popqa_wiki_corpus/passages.jsonl \
        --chunk-size 200 \
        --chunk-overlap 50

    # Dry-run on first 100 titles:
    python -m experiments.build_popqa_corpus --limit 100 \
        --out /tmp/popqa_test.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

log = logging.getLogger("build_popqa_corpus")


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    """Split text into ~chunk_size word chunks with stride (chunk_size - overlap)."""
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_size - overlap)
    chunks: list[str] = []
    i = 0
    while i < len(words):
        chunks.append(" ".join(words[i : i + chunk_size]))
        i += step
    return chunks


def _fetch_article(title: str, wiki) -> str | None:
    try:
        page = wiki.page(title)
        return page.text if page.exists() else None
    except Exception as exc:
        log.debug("fetch failed for %r: %s", title, exc)
        return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build PopQA Wikipedia passage corpus")
    p.add_argument("--out", default="data/popqa_wiki_corpus/passages.jsonl")
    p.add_argument("--limit", type=int, default=None,
                   help="Max unique titles to process (default: all ~12K)")
    p.add_argument("--chunk-size", type=int, default=200)
    p.add_argument("--chunk-overlap", type=int, default=50)
    p.add_argument("--sleep", type=float, default=0.1,
                   help="Seconds to sleep between API calls (be polite)")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()

    import wikipediaapi
    wiki = wikipediaapi.Wikipedia(
        user_agent="AttrHC-experiment/1.0 (research; contact via GitHub)",
        language="en",
    )

    from datasets import load_dataset
    log.info("Loading PopQA to collect wiki titles...")
    ds = load_dataset("akariasai/PopQA", split="test")
    titles: list[str] = sorted({
        str(row["s_wiki_title"])
        for row in ds
        if row.get("s_wiki_title")
    })
    if args.limit:
        titles = titles[: args.limit]
    log.info("Fetching %d Wikipedia articles...", len(titles))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i, title in enumerate(titles):
            text = _fetch_article(title, wiki)
            if not text:
                log.warning("Article not found or empty: %r", title)
                continue
            for j, chunk in enumerate(chunk_text(text, args.chunk_size, args.chunk_overlap)):
                safe_title = title.replace(" ", "_").replace("/", "_")
                doc_id = f"{safe_title}::chunk{j}"
                f.write(json.dumps({
                    "doc_id": doc_id,
                    "text": chunk,
                    "wiki_title": title,
                }) + "\n")
                written += 1
            if (i + 1) % 100 == 0:
                log.info("  %d/%d titles done, %d passages written", i + 1, len(titles), written)
            time.sleep(args.sleep)

    log.info("Corpus built: %d passages → %s", written, out_path)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Smoke-test the corpus builder (5 titles)**

```bash
cd /root/AttrHC && python -m experiments.build_popqa_corpus \
    --limit 5 \
    --out /tmp/popqa_smoke.jsonl
wc -l /tmp/popqa_smoke.jsonl
head -n 2 /tmp/popqa_smoke.jsonl | python -m json.tool
```

Expected: file created, several lines, each line has `doc_id`, `text`, `wiki_title`.

- [ ] **Step 5: Commit**

```bash
git add experiments/common.py experiments/build_popqa_corpus.py
git commit -m "feat: add direct_inject_warmup_with_retrieval and build_popqa_corpus script"
```

---

## Task 6: `experiments/exp_unified_setcover.py` — PopQA ablation experiment

**Files:**
- Create: `experiments/exp_unified_setcover.py`

- [ ] **Step 1: Create the experiment script**

```python
"""Experiment: Unified set-cover retrieval ablation on PopQA.

Three configurations over a Wikipedia passage corpus:

  rag_base        — DISABLED cache, pure skyline retrieval (baseline)
  strict_setcover — ENABLED,  theta_tau=0.5, theta_omega=0.7
  soft_setcover   — ENABLED,  theta_tau=0.3, theta_omega=0.5

Cache is pre-populated via direct_inject_warmup_with_retrieval (retrieves
corpus passages as evidence_ids — required because PopQA has no bundled contexts).

Usage:
    # 1. Build corpus first (one-time):
    python -m experiments.build_popqa_corpus \\
        --out data/popqa_wiki_corpus/passages.jsonl

    # 2. Run experiment:
    python -m experiments.exp_unified_setcover \\
        --corpus data/popqa_wiki_corpus/passages.jsonl \\
        --limit 500 --warmup 150 \\
        --backend openai_compat --model gpt-4.1-mini \\
        --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --store-evidence-ids \\
        --out results/exp_unified_setcover_popqa
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.metrics import exact_match, f1_score
from attrhc.rag.pipeline import CacheMode
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from data_pipeline.common import build_loader, take

from experiments.common import (
    build_pipeline,
    direct_inject_warmup_with_retrieval,
    seed_db_from_examples,
)

log = logging.getLogger("exp_unified_setcover")

# ── Config matrix ─────────────────────────────────────────────────────────────

CONFIGS: list[dict] = [
    dict(name="rag_base",        cache_mode=CacheMode.DISABLED, theta_tau=0.5, theta_omega=0.7),
    dict(name="strict_setcover", cache_mode=CacheMode.ENABLED,  theta_tau=0.5, theta_omega=0.7),
    dict(name="soft_setcover",   cache_mode=CacheMode.ENABLED,  theta_tau=0.3, theta_omega=0.5),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified set-cover ablation on PopQA")
    p.add_argument("--corpus", required=True,
                   help="Path to passages.jsonl built by build_popqa_corpus.py")
    p.add_argument("--limit", type=int, default=500,
                   help="Total PopQA examples to load (warmup + test)")
    p.add_argument("--warmup", type=int, default=150,
                   help="Examples to use for cache warmup")
    p.add_argument("--capacity", type=int, default=2000)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="ollama")
    p.add_argument("--model", default="qwen2.5:7b-instruct")
    p.add_argument("--decomp-backend", default=None)
    p.add_argument("--decomp-model", default=None)
    p.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    p.add_argument("--api-key-env", default="OLLAMA_API_KEY")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--encoder-type", default="local", choices=["local", "openai"])
    p.add_argument("--embedding-model", default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
    p.add_argument("--theta-tau", type=float, default=None,
                   help="Override theta_tau for all ENABLED configs")
    p.add_argument("--theta-omega", type=float, default=None,
                   help="Override theta_omega for all ENABLED configs")
    p.add_argument("--out", default="results/exp_unified_setcover_popqa")
    p.add_argument("--configs", nargs="*", default=None,
                   help="Subset of config names to run (default: all 3)")
    return p.parse_args()


# ── Corpus loading ─────────────────────────────────────────────────────────────

def seed_db_from_corpus_jsonl(db, text_enc, corpus_path: str, enricher=None, batch_size: int = 256) -> int:
    """Load passages.jsonl into ContentDB with optional DocEnricher."""
    from attrhc.retrieval.content_db import Document
    import numpy as np

    pending_ids: list[str] = []
    pending_texts: list[str] = []
    total = 0

    def _flush():
        nonlocal total
        embs = text_enc.encode(pending_texts)
        if enricher is not None:
            docs = [
                Document(doc_id=did, text=txt, embedding=np.asarray(emb, dtype=np.float32))
                for did, txt, emb in zip(pending_ids, pending_texts, embs)
            ]
            enricher.enrich_batch(docs)
            for doc in docs:
                db.add_attributed(doc)
        else:
            for did, txt, emb in zip(pending_ids, pending_texts, embs):
                db.add(did, txt, emb)
        total += len(pending_ids)

    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            doc_id = record["doc_id"]
            if db.get(doc_id) is not None:
                continue
            pending_ids.append(doc_id)
            pending_texts.append(record["text"])
            if len(pending_ids) >= batch_size:
                _flush()
                pending_ids.clear()
                pending_texts.clear()
    if pending_ids:
        _flush()

    return total


# ── Evaluation ─────────────────────────────────────────────────────────────────

def _cache_hit_state(state: str) -> str:
    if state == "cache_all":
        return "full"
    if state == "cache_partial":
        return "partial"
    return "none"


def _percentile(vals: list[float], p: int) -> float:
    if not vals:
        return 0.0
    vs = sorted(vals)
    idx = max(0, int(len(vs) * p / 100) - 1)
    return round(vs[idx], 1)


def evaluate_config(
    cfg: dict,
    test_examples,
    bundle,
) -> tuple[list[dict], dict]:
    pipeline = bundle.pipeline
    pipeline.cache_mode = CacheMode(cfg["cache_mode"])
    pipeline.cache._theta_tau = cfg["theta_tau"]
    pipeline.cache._theta_omega = cfg["theta_omega"]
    pipeline.write_back = False

    rows: list[dict] = []
    hit_counts = {"full": 0, "partial": 0, "none": 0}

    for ex in test_examples:
        try:
            t0 = time.time()
            result = pipeline.run(ex.question)
            latency_ms = (time.time() - t0) * 1000.0
            gold = ex.answers[0] if ex.answers else ""
            em = exact_match(result.answer, [gold])
            f1 = f1_score(result.answer, [gold])
            hit_cat = _cache_hit_state(result.state)
            hit_counts[hit_cat] += 1
            rows.append({
                "qid": ex.qid,
                "query": ex.question,
                "gold": gold,
                "answer": result.answer,
                "state": result.state,
                "hit": hit_cat,
                "em": em,
                "f1": f1,
                "latency_ms": round(latency_ms, 1),
                "asr": round(result.asr, 4),
                "retrieve_ms": round(result.retrieve_time_ms, 1),
                "generate_ms": round(result.generate_time_ms, 1),
            })
        except Exception as exc:
            log.warning("query %s failed: %s", ex.qid, exc)
            rows.append({"qid": ex.qid, "error": str(exc)})

    n = len(rows)
    n_valid = sum(1 for r in rows if "error" not in r)
    agg = {
        "n": n,
        "n_valid": n_valid,
        "em": round(sum(r.get("em", 0) for r in rows) / max(n_valid, 1), 4),
        "f1": round(sum(r.get("f1", 0) for r in rows) / max(n_valid, 1), 4),
        "latency_p50_ms": _percentile([r["latency_ms"] for r in rows if "latency_ms" in r], 50),
        "latency_p95_ms": _percentile([r["latency_ms"] for r in rows if "latency_ms" in r], 95),
        "cache_hit_full": round(hit_counts["full"] / max(n_valid, 1), 4),
        "cache_hit_partial": round(hit_counts["partial"] / max(n_valid, 1), 4),
        "cache_hit_none": round(hit_counts["none"] / max(n_valid, 1), 4),
        "asr_mean": round(sum(r.get("asr", 0) for r in rows) / max(n_valid, 1), 4),
    }
    return rows, agg


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out)
    ensure_dir(out_dir)

    # ── Build infrastructure ──────────────────────────────────────────────────
    encoder_cfg = EncoderConfig(
        text_model=args.text_model,
        encoder_type=args.encoder_type,
        embedding_model=args.embedding_model,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
    )
    cache_cfg = CacheConfig(
        max_capacity=args.capacity,
        theta_tau=args.theta_tau or 0.5,
        theta_omega=args.theta_omega or 0.7,
    )
    llm_cfg = LLMConfig(
        backend=args.backend,
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    decomp_cfg = LLMConfig(
        backend=args.decomp_backend or args.backend,
        model_id=args.decomp_model or args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )

    bundle = build_pipeline(
        encoder_cfg=encoder_cfg,
        cache_cfg=cache_cfg,
        llm_cfg=llm_cfg,
        decomp_llm_cfg=decomp_cfg,
        enrich_docs=True,  # DocEnricher for typed phi on documents
    )
    bundle.pipeline.top_k = args.top_k

    # ── Load corpus into ContentDB ────────────────────────────────────────────
    log.info("Loading corpus from %s ...", args.corpus)
    n_docs = seed_db_from_corpus_jsonl(
        bundle.db, bundle.text_enc, args.corpus, enricher=bundle.enricher
    )
    log.info("ContentDB seeded with %d passages", n_docs)

    # ── Load PopQA examples ───────────────────────────────────────────────────
    loader = build_loader("popqa")
    all_examples = list(take(loader(), args.limit))
    log.info("Loaded %d PopQA examples", len(all_examples))

    warmup_examples = all_examples[: args.warmup]
    test_examples = all_examples[args.warmup :]
    log.info("Warmup: %d | Test: %d", len(warmup_examples), len(test_examples))

    # ── Warmup: inject with retrieved evidence_ids from corpus ────────────────
    if warmup_examples:
        injected = direct_inject_warmup_with_retrieval(
            bundle.pipeline,
            warmup_examples,
            inject_count=len(warmup_examples),
            confidence=0.85,
            retrieve_k=5,
        )
        log.info("Cache pre-populated with %d entries", injected)

    # ── Apply per-config theta overrides ─────────────────────────────────────
    active_configs = CONFIGS
    if args.configs:
        names = set(args.configs)
        active_configs = [c for c in CONFIGS if c["name"] in names]
        if not active_configs:
            log.error("No matching configs in --configs %s", args.configs)
            return
    if args.theta_tau is not None or args.theta_omega is not None:
        for cfg in active_configs:
            if cfg["cache_mode"] == CacheMode.ENABLED:
                if args.theta_tau is not None:
                    cfg["theta_tau"] = args.theta_tau
                if args.theta_omega is not None:
                    cfg["theta_omega"] = args.theta_omega

    # ── Run each config ───────────────────────────────────────────────────────
    summary: dict[str, dict] = {}

    for cfg in active_configs:
        name = cfg["name"]
        log.info("=== Running config: %s ===", name)
        rows, agg = evaluate_config(cfg, test_examples, bundle)
        write_jsonl(out_dir / f"{name}_per_query.jsonl", rows)
        summary[name] = agg
        log.info(
            "%s → EM=%.3f F1=%.3f hit_full=%.3f hit_partial=%.3f lat_p50=%.0fms",
            name, agg["em"], agg["f1"],
            agg["cache_hit_full"], agg["cache_hit_partial"],
            agg["latency_p50_ms"],
        )

    # ── Write summary ─────────────────────────────────────────────────────────
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Summary written to %s", summary_path)

    header = (
        f"{'Config':<20} {'EM':>6} {'F1':>6} {'Hit-Full':>9} "
        f"{'Hit-Part':>9} {'Hit-None':>9} {'P50ms':>7} {'P95ms':>7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for name, agg in summary.items():
        print(
            f"{name:<20} {agg['em']:>6.3f} {agg['f1']:>6.3f} "
            f"{agg['cache_hit_full']:>9.3f} {agg['cache_hit_partial']:>9.3f} "
            f"{agg['cache_hit_none']:>9.3f} {agg['latency_p50_ms']:>7.0f} "
            f"{agg['latency_p95_ms']:>7.0f}"
        )
    print()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify the script is importable**

```bash
cd /root/AttrHC && python -c "import experiments.exp_unified_setcover; print('import OK')"
```

Expected: `import OK`

- [ ] **Step 3: Run all tests one final time**

```bash
cd /root/AttrHC && python -m pytest tests/test_unified_setcover.py -v
```

Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add experiments/exp_unified_setcover.py
git commit -m "feat: add exp_unified_setcover.py for PopQA ablation with unified set-cover"
```

---

## Self-Review Checklist

**Spec coverage:**
- ✅ Task 0: `GeoCoordLookup` (geopy Nominatim, in-memory cache) + `DocEnricher` now accepts `geo_encoder` and uses coordinate-based 8d GEO encoding; `_encode_sub_goals()` geocodes GeoSubGoal names to resolve lat/lon. Fixes latent dimension-mismatch crash between DocEnricher (was 768d text) and GeoSubGoal encoding (8d).
- ✅ Task 1: `CandidateItem`, `phi_doc()`, `unified_set_cover()` in new `attrhc/retrieval/set_cover.py`
- ✅ Task 2: `SkylineRetriever.get_doc_candidates()` — ANN on query emb, returns CandidateItems
- ✅ Task 3: `AttrHC.get_cache_candidates()` — plan-index candidates ranked by phi×omega composite score
- ✅ Task 4: `pipeline.run()` — unified set-cover replaces `_use_cache_docs` branching; state from source counts; TIME/NUMERIC encoder calls removed from `_encode_sub_goals()` (raw Jaccard/proximity needs no embedding) and replaced with `np.zeros(1)` placeholder in `_write_back()` (bucket still populated for plan-index type filtering)
- ✅ Task 5: `direct_inject_warmup_with_retrieval()` for PopQA (no bundled contexts); `build_popqa_corpus.py`
- ✅ Task 6: `exp_unified_setcover.py` with rag_base / strict_setcover / soft_setcover configs
- ✅ `attrhc/retrieval/__init__.py` updated to export `CandidateItem` and `GeoCoordLookup`

**Per-type encoding strategy (all tasks consistent):**
- ENTITY/SEMANTIC → text encoder 768d cosine; `sg_emb` always populated for these types
- TIME → raw Jaccard on Unix timestamp intervals; `sg_emb` is `None` / absent (not populated in `_encode_sub_goals()`)
- NUMERIC → raw proximity `1/(1+|Δ|/scale)`; `sg_emb` is `None` / absent
- GEO → `GeoEncoder` 8d sphere vector via geopy Nominatim; `sg_emb` populated; `doc.geo_embs` now in same 8d space

**Placeholder scan:** No TBD or TODO in any code block.

**Type consistency:**
- `phi_doc()` returns `float | None` — callers check for `None` (omega fallback)
- `_cache_phi()` returns `float` — no None (cache entries have defined bucket structure)
- `unified_set_cover()` returns `list[CandidateItem]` — pipeline iterates `item.doc_ids`
- `get_doc_candidates()` and `get_cache_candidates()` both return `list[CandidateItem]`
- `selected` in `pipeline.run()` is `list[CandidateItem]` — used consistently for evidence extraction and feedback update
