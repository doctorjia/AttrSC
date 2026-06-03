# Simplified Phi: Presence + Attributes + Semantics

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace vector-based typed phi (entity embedding cosine, time Jaccard, numeric proximity) in `SkylineRetriever` with three lightweight scalar signals inspired by RAG-Sketch: Attributes (type coverage), Presence (keyword matching), Semantics (cosine, BLAS).

**Architecture:** `retrieve_for_subgoals()` replaces the phi/coverage-matrix/greedy-set-cover pipeline with a score = ω + α×(φ_attr + φ_pres) ranking. `_richness()` in DocumentSkylineCache switches from total attribute count to type-level binary flags.

**Tech Stack:** numpy (BLAS for ω), Python string `in` operator (φ_pres), scalar array ops (φ_attr).

**Motivation from experiments:** skyline_full typed phi gives EM=0.170 vs cosine_full EM=0.173 while being 580× slower (409ms vs 0.7ms). Simplifying phi is necessary before typed phi can be practical.

---

### Task 1: Update `_richness()` in DocumentSkylineCache

**Files:**
- Modify: `attrhc/retrieval/doc_skyline_cache.py:25-27`

Current (total item count → inflates docs with many entities of one type):
```python
def _richness(doc: Document) -> int:
    return len(doc.entity_embs) + len(doc.time_ranges) + len(doc.numeric_vals) + len(doc.geo_embs)
```

New (type coverage: how many distinct attribute types, 0–4):
```python
def _richness(doc: Document) -> int:
    return (
        int(len(doc.entity_embs) > 0) +
        int(len(doc.time_ranges) > 0) +
        int(len(doc.numeric_vals) > 0) +
        int(len(doc.geo_embs) > 0)
    )
```

- [ ] **Step 1: Make the change**

Edit `attrhc/retrieval/doc_skyline_cache.py` lines 25–27, replace body of `_richness()` as above.

- [ ] **Step 2: Verify no test breaks**

Run: `pytest tests/ -v -x -q 2>&1 | tail -20`
Expected: all pass (richness is internal to FPS; no existing test asserts exact richness values).

- [ ] **Step 3: Commit**

```bash
git add attrhc/retrieval/doc_skyline_cache.py
git commit -m "refactor: richness = type coverage flags (0-4) not total item count"
```

---

### Task 2: Add `_key_terms()`, `_phi_attr_vector()`, `_phi_pres_vector()` to SkylineRetriever

**Files:**
- Modify: `attrhc/retrieval/skyline_retriever.py`

Add three helper functions after the existing `_dense_fill` block (around line 188), before `_compute_phi_for_goal`:

- [ ] **Step 1: Write failing tests first**

Create / append to `tests/test_skyline_retriever_phi.py`:

```python
import numpy as np
import pytest
from attrhc.retrieval.content_db import ContentDB, Document
from attrhc.retrieval.skyline_retriever import (
    SkylineRetriever, _key_terms, _phi_attr_vector, _phi_pres_vector,
)
from attrhc.decompose.schema import EntitySubGoal, TimeSubGoal, NumericSubGoal


def _make_doc(doc_id, text, entity_embs=None, time_ranges=None, numeric_vals=None):
    d = Document(doc_id=doc_id, text=text, embedding=np.zeros(4, dtype=np.float32))
    d.entity_embs = entity_embs or []
    d.time_ranges = time_ranges or []
    d.numeric_vals = numeric_vals or []
    d.geo_embs = []
    return d


def test_key_terms_entity():
    sg = EntitySubGoal(value="Apple Inc")
    terms = _key_terms([sg])
    assert "apple inc" in terms


def test_key_terms_time_extracts_year():
    sg = TimeSubGoal(start="2023-01-01", end="2023-12-31")
    terms = _key_terms([sg])
    assert "2023" in terms
    assert not any(len(t) > 4 for t in terms)  # no month/day noise


def test_key_terms_numeric():
    sg = NumericSubGoal(value=42.0, unit=None)
    terms = _key_terms([sg])
    assert "42" in terms


def test_phi_attr_vector_entity_match():
    sg = EntitySubGoal(value="Apple")
    doc_with = _make_doc("a", "text", entity_embs=[np.zeros(4)])
    doc_without = _make_doc("b", "text")
    result = _phi_attr_vector([doc_with, doc_without], [sg])
    assert result[0] == 1.0
    assert result[1] == 0.0


def test_phi_attr_vector_mixed_types():
    # Two sub-goals: entity + time. Doc has entity only → 0.5.
    sgs = [EntitySubGoal(value="X"), TimeSubGoal(start="2023", end="2023")]
    doc = _make_doc("a", "text", entity_embs=[np.zeros(4)])
    result = _phi_attr_vector([doc], sgs)
    assert result[0] == pytest.approx(0.5)


def test_phi_pres_vector_hit():
    terms = ["apple", "2023"]
    doc_hit = _make_doc("a", "Apple reported record revenue in 2023.")
    doc_miss = _make_doc("b", "Microsoft had a good year.")
    result = _phi_pres_vector([doc_hit, doc_miss], terms)
    assert result[0] == pytest.approx(1.0)
    assert result[1] == pytest.approx(0.0)


def test_phi_pres_vector_partial():
    terms = ["apple", "2023"]
    doc = _make_doc("a", "Apple made announcements.")  # only "apple" matches
    result = _phi_pres_vector([doc], terms)
    assert result[0] == pytest.approx(0.5)


def test_phi_pres_vector_no_terms():
    # SemanticSubGoal has no key terms → default 1.0
    result = _phi_pres_vector([_make_doc("a", "anything")], [])
    assert result[0] == pytest.approx(1.0)
```

Run: `pytest tests/test_skyline_retriever_phi.py -v`
Expected: **FAIL** (functions not yet defined).

- [ ] **Step 2: Implement the three helpers**

Add to `attrhc/retrieval/skyline_retriever.py`, after the `_dense_fill` block:

```python
# ------------------------------------------------------------------
# Simplified scalar phi helpers (Presence + Attributes + Semantics)
# ------------------------------------------------------------------

def _key_terms(sub_goals: list) -> list[str]:
    """Extract lowercase key terms from sub-goals for string matching."""
    from ..decompose.schema import EntitySubGoal, TimeSubGoal, NumericSubGoal, GeoSubGoal
    terms: list[str] = []
    for g in sub_goals:
        if isinstance(g, EntitySubGoal) and g.value:
            terms.append(str(g.value).lower())
        elif isinstance(g, TimeSubGoal) and g.start:
            year = str(g.start)[:4]
            if year.isdigit():
                terms.append(year)
        elif isinstance(g, NumericSubGoal) and g.value is not None:
            v = g.value
            terms.append(str(int(v)) if v == int(v) else str(v))
        elif isinstance(g, GeoSubGoal) and g.name:
            terms.append(g.name.lower())
    return terms


def _phi_attr_vector(docs: list, sub_goals: list) -> "np.ndarray":
    """(N,) array: fraction of sub-goal types that each doc has attribute annotations for."""
    import numpy as np
    from ..decompose.schema import EntitySubGoal, TimeSubGoal, NumericSubGoal, GeoSubGoal
    N = len(docs)
    if not sub_goals:
        return np.ones(N, dtype=np.float32)
    K = len(sub_goals)
    out = np.zeros(N, dtype=np.float32)
    for i, doc in enumerate(docs):
        covered = 0
        for g in sub_goals:
            if isinstance(g, EntitySubGoal) and doc.entity_embs:
                covered += 1
            elif isinstance(g, TimeSubGoal) and doc.time_ranges:
                covered += 1
            elif isinstance(g, NumericSubGoal) and doc.numeric_vals:
                covered += 1
            elif isinstance(g, GeoSubGoal) and doc.geo_embs:
                covered += 1
            else:
                covered += 1  # SemanticSubGoal / unknown: always "covered"
        out[i] = covered / K
    return out


def _phi_pres_vector(docs: list, terms: list[str]) -> "np.ndarray":
    """(N,) array: fraction of key terms that appear in each doc's text."""
    import numpy as np
    N = len(docs)
    if not terms:
        return np.ones(N, dtype=np.float32)
    out = np.zeros(N, dtype=np.float32)
    for i, doc in enumerate(docs):
        text_lower = doc.text.lower()
        out[i] = sum(1 for t in terms if t in text_lower) / len(terms)
    return out
```

- [ ] **Step 3: Run tests — expect pass**

Run: `pytest tests/test_skyline_retriever_phi.py -v`
Expected: all 8 tests pass.

- [ ] **Step 4: Commit**

```bash
git add attrhc/retrieval/skyline_retriever.py tests/test_skyline_retriever_phi.py
git commit -m "feat: add _key_terms, _phi_attr_vector, _phi_pres_vector scalar phi helpers"
```

---

### Task 3: Rewrite `retrieve_for_subgoals()` to use the three-scalar scoring

**Files:**
- Modify: `attrhc/retrieval/skyline_retriever.py`

- [ ] **Step 1: Add `alpha` parameter to `__init__`**

In `SkylineRetriever.__init__`, add `alpha: float = 0.15` after `theta_omega`:

```python
def __init__(
    self,
    db: ContentDB,
    encoder,
    B: int = 10,
    theta_tau: float = 0.5,
    theta_omega: float = 0.7,
    alpha: float = 0.15,   # ← add this
) -> None:
    ...
    self.alpha = alpha
```

`alpha=0.15` means presence/attribute bonuses can shift score by up to 0.30 (two signals × 1.0 × 0.15) — enough to re-rank within the same ω plateau, not enough to override semantics.

- [ ] **Step 2: Replace `retrieve_for_subgoals()` body**

Replace the method body (lines 84–155) with:

```python
def retrieve_for_subgoals(
    self,
    sub_goals: list[SubGoal],
    sg_embeddings: dict[int, np.ndarray],
    query_emb: np.ndarray,
    top_k: int = 8,
) -> list[tuple[Document, float]]:
    """Retrieval via three scalar signals: Semantics (BLAS) + Attributes + Presence.

    score(doc) = ω(doc, q)  +  alpha × [φ_attr(doc) + φ_pres(doc)]
    Documents below theta_omega are excluded. Returns top-k by score.
    """
    if self.db._dirty:
        self.db._rebuild()
    if not self.db._ids or not sub_goals:
        return self._dense_fill(query_emb, top_k, exclude=set())

    docs = [self.db._docs[did] for did in self.db._ids]
    N = len(docs)
    doc_embs = self.db._matrix   # (N, dim) row-normalised

    # ── ω: Semantics — single BLAS call ──────────────────────────────
    q_n = np.asarray(query_emb, dtype=np.float32)
    q_n = q_n / (np.linalg.norm(q_n) + 1e-9)
    doc_dim = doc_embs.shape[1] if doc_embs.ndim == 2 and N > 0 else 0
    if q_n.shape[0] == doc_dim:
        raw_omega = (doc_embs @ q_n + 1.0) / 2.0   # (N,)
    else:
        raw_omega = np.full(N, 0.5, dtype=np.float32)
    omega = np.round(raw_omega * self.B) / self.B   # score plateau

    # ── φ_attr: Attribute type coverage — O(N × K_sg) scalar ─────────
    attr = _phi_attr_vector(docs, sub_goals)   # (N,)

    # ── φ_pres: Keyword presence — O(N × |text| × K_sg) string ops ───
    terms = _key_terms(sub_goals)
    pres = _phi_pres_vector(docs, terms)       # (N,)

    # ── Combined score with semantic gate ────────────────────────────
    score = omega + self.alpha * (attr + pres)
    score[omega < self.theta_omega] = 0.0      # gate: below threshold → excluded

    # ── Sort and return top-k ─────────────────────────────────────────
    order = np.argsort(-score)
    result = []
    for i in order:
        if len(result) >= top_k:
            break
        if score[i] > 0:
            result.append((docs[i], float(score[i])))
    if not result:
        # All docs below semantic threshold — fall back to omega-ranked
        return self._dense_fill(query_emb, top_k, exclude=set())
    return result
```

- [ ] **Step 3: Write failing integration test**

Append to `tests/test_skyline_retriever_phi.py`:

```python
from unittest.mock import MagicMock


def test_retrieve_for_subgoals_presence_boosts_rank():
    """A doc mentioning the entity name should rank above an equally semantic doc without it."""
    dim = 4
    db = ContentDB(dim=dim)

    # Both docs have same embedding (identical semantics)
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    doc_mention = _make_doc("mention", "Apple Inc is headquartered in Cupertino.", entity_embs=[emb])
    doc_silent  = _make_doc("silent",  "A technology company reported strong results.", entity_embs=[emb])

    db.add_attributed(doc_mention)
    db.add_attributed(doc_silent)

    enc = MagicMock()
    enc.encode = MagicMock(return_value=[emb])
    retr = SkylineRetriever(db=db, encoder=enc, theta_omega=0.0, alpha=0.15)

    sg = EntitySubGoal(value="Apple Inc")
    q_emb = emb.copy()
    results = retr.retrieve_for_subgoals([sg], {0: emb}, q_emb, top_k=2)

    ids = [d.doc_id for d, _ in results]
    assert ids[0] == "mention", f"Expected 'mention' first, got {ids}"
```

Run: `pytest tests/test_skyline_retriever_phi.py::test_retrieve_for_subgoals_presence_boosts_rank -v`
Expected: **FAIL** (old implementation, no presence boost).

- [ ] **Step 4: Apply the change**

Replace `retrieve_for_subgoals()` body as above. Run test:

`pytest tests/test_skyline_retriever_phi.py -v`
Expected: all 9 tests pass.

- [ ] **Step 5: Run full test suite**

`pytest tests/ -v -q 2>&1 | tail -30`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add attrhc/retrieval/skyline_retriever.py tests/test_skyline_retriever_phi.py
git commit -m "refactor: replace typed phi + set-cover with Presence+Attributes+Semantics scalar scoring"
```

---

### Task 4: Remove dead code from SkylineRetriever

**Files:**
- Modify: `attrhc/retrieval/skyline_retriever.py`

`_compute_phi_for_goal()` is no longer called by `retrieve_for_subgoals()`. The imports `_jaccard_interval` and `_parse_iso_to_ts` from `typed_skyline` are no longer needed in this file.

- [ ] **Step 1: Remove unused imports**

Delete from the top-of-file imports:
```python
from ..cache.skyline.typed_skyline import _jaccard_interval, _parse_iso_to_ts
```

- [ ] **Step 2: Remove `_compute_phi_for_goal()` method** (lines ~193–290)

Delete the entire method. Keep `_dense_fill`, `retrieve`, `retrieve_with_seed`.

- [ ] **Step 3: Remove `_TEXT_DIM_MIN` constant** (line 45) — only used by the deleted method.

- [ ] **Step 4: Run full test suite to confirm nothing breaks**

`pytest tests/ -v -q 2>&1 | tail -30`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add attrhc/retrieval/skyline_retriever.py
git commit -m "cleanup: remove _compute_phi_for_goal and dead typed_skyline imports"
```

---

### Task 5: Update module docstring and `__init__` signature

**Files:**
- Modify: `attrhc/retrieval/skyline_retriever.py` (docstring at top)
- Modify: `experiments/common.py` — `build_pipeline` passes `theta_tau` to `SkylineRetriever`; after this refactor `theta_tau` is unused, should be removed from `SkylineRetriever.__init__` or silently ignored.

- [ ] **Step 1: Update module docstring**

Replace the module-level docstring (lines 1–26) with:

```python
"""Sub-goal-aware Skyline Retriever — simplified three-signal scoring.

For each query with sub-goals, assigns each document a score:

    score(doc, q) = ω(doc, q)  +  α × [φ_attr(doc) + φ_pres(doc)]

where:
    ω        — Semantics: cosine(doc.embedding, q_emb), score-plateau binned.
                Single BLAS call over all N docs. (RAG-Sketch ω)
    φ_attr   — Attributes: fraction of sub-goal types that doc has annotated
                attribute fields for (entity_embs / time_ranges / numeric_vals /
                geo_embs). O(N × K_sg) scalar checks.
    φ_pres   — Presence: fraction of sub-goal key terms (entity names, years,
                numeric values) that appear in doc.text via string matching.
                O(N × |text| × K_sg). (RAG-Sketch φ, soft version)
    α        — Bonus weight (default 0.15). Presence/attribute signals re-rank
                within the same semantic plateau without overriding semantics.

Documents with ω < theta_omega are excluded. Returns top-k by score.

DocumentSkylineCache building uses φ_attr (type richness 0–4) for FPS seeding.
"""
```

- [ ] **Step 2: Remove `theta_tau` from `__init__` (or keep as ignored no-op)**

Since `theta_tau` is no longer used in scoring, either:

**Option A (clean)**: Remove the parameter entirely — update all callers.

Callers to update:
- `experiments/common.py:85` — `SkylineRetriever(db=db, encoder=text_enc, theta_tau=..., theta_omega=...)`
- `attrhc/retrieval/doc_skyline_cache.py:149` — `SkylineRetriever(db=self._mini_db, ..., theta_tau=...)`

**Option B (safe)**: Keep `theta_tau` as an accepted-but-unused kwarg with a deprecation note. No callers need changing.

→ Use **Option B** to avoid cascading changes:

```python
def __init__(
    self,
    db: ContentDB,
    encoder,
    B: int = 10,
    theta_tau: float = 0.5,    # kept for API compat; no longer used in scoring
    theta_omega: float = 0.7,
    alpha: float = 0.15,
) -> None:
```

- [ ] **Step 3: Run full test suite**

`pytest tests/ -v -q`
Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add attrhc/retrieval/skyline_retriever.py
git commit -m "docs: update SkylineRetriever docstring to reflect simplified phi design"
```

---

## Verification

After all tasks:

```bash
# Unit tests
pytest tests/test_skyline_retriever_phi.py -v

# Full suite
pytest tests/ -v -q

# Quick smoke test with the experiment script (30 queries, no API needed if using local model)
python -m experiments.exp_retrieval_strategies \
    --dataset hotpotqa --limit 30 \
    --configs skyline_full cosine_full \
    --db-cache cache/hotpotqa_enriched.pkl \
    --enrich \
    --backend openai_compat --model gpt-4.1-mini \
    --encoder-type openai --embedding-model text-embedding-3-small \
    --out results/test_simplified_phi
```

Expected: `skyline_full` retr_p50 drops from ~400ms to ~2–5ms; EM should be ≥ cosine_full or close.
