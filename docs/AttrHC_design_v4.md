# AttrHC System Design — v4

> **Version:** 2026-06-01  
> **Status:** Current implementation  
> All descriptions are derived directly from the source code; formulas correspond to the running implementation.

---

## Overview

AttrHC (Attribute-aware Hierarchical Cache) is a typed query cache for LLM-based RAG pipelines. It decomposes user queries into structured sub-goals (entity, time, numeric, geo, semantic), stores cached answers with matching typed attribute buckets, and uses a two-tier lookup that first applies a **hard structural gate** and then a **soft semantic threshold** — avoiding the false-positive failures of pure cosine similarity caches.

```
                    ┌─────────────────────────────────┐
  OFFLINE           │   Content DB + Cache Warmup     │
  ────────────────  │   (enrichment, decomposition,   │
                    │    synthetic QA, gold injection) │
                    └───────────────┬─────────────────┘
                                    │
                    ┌───────────────▼─────────────────┐
  ONLINE            │   Query → Decompose → Lookup    │
  ────────────────  │   HIT: return cached answer      │
                    │   MISS: Skyline RAG → LLM → WB  │
                    └─────────────────────────────────┘
```

---

## Part I — Offline: Preparation

### 1.1 Content Database Construction with Adaptive Attributes

**Implementation:** `attrhc/retrieval/content_db.py` (`Document`, `ContentDB`), `attrhc/retrieval/doc_enricher.py` (`DocEnricher`)

Each retrieved passage is stored as a `Document` with:

| Field | Type | Description |
|-------|------|-------------|
| `doc_id` | `str` | Stable identifier |
| `text` | `str` | Raw passage text |
| `embedding` | `np.ndarray (dim,)` | Dense text embedding (BGE-base 768-dim or OpenAI 1536-dim), L2-normalised |
| `entity_embs` | `list[np.ndarray]` | One 768-dim embedding per NER entity (PERSON/ORG/PRODUCT/NORP/FAC/EVENT/WORK_OF_ART) |
| `geo_embs` | `list[np.ndarray]` | One 768-dim embedding per geo mention (GPE/LOC) |
| `time_ranges` | `list[(float, float)]` | Unix timestamp pairs from date expressions |
| `numeric_vals` | `list[float]` | Raw numeric values from MONEY/QUANTITY/PERCENT/CARDINAL |
| `entity_names` | `list[str]` | Raw entity name strings (for AttributeIndex exact matching) |
| `geo_names` | `list[str]` | Raw geo name strings |

**Enrichment pipeline (`DocEnricher.enrich_batch`):**

1. Run `spaCy en_core_web_sm` on each document text (batched, CPU-efficient).
2. Map NER labels:
   - `PERSON, ORG, PRODUCT, …` → `entity_embs`, `entity_names`
   - `GPE, LOC` → `geo_embs`, `geo_names`
   - `DATE, TIME` → `time_ranges` via `parse_ts_range()`:
     - Pure 4-digit year `"2020"` → `[ts(2020-01-01), ts(2021-01-01))` (non-degenerate interval)
     - All others via `dateutil.parser`, fallback to year-range regex
   - `MONEY, QUANTITY, PERCENT, CARDINAL, ORDINAL` → `numeric_vals`
3. Batch-encode all entity/geo texts in a single `TextEncoder.encode()` call.
4. Store in `ContentDB` via `add_attributed()`.

**AttributeIndex** (`attrhc/retrieval/attr_index.py`):  
Post-enrichment, a keyword lookup table is built from `entity_names` and `geo_names`. Also indexes noun chunks from document text for domain terms (e.g., "photosynthesis", "mortgage rate") that NER misses. Used by `RuleBasedDecomposer` at query time.

```
_entity_map: {normalized_key → (canonical_text, set[doc_id])}
_geo_map:    {normalized_key → (canonical_text, set[doc_id])}
Normalisation: lowercase, strip punctuation, collapse whitespace
```

---

### 1.2 AttrHC Cache Warmup

Two modes are supported. Both produce `CacheEntry` objects in the same format.

#### Mode A — LLM Synthetic QA Generation

**Implementation:** `attrhc/offline/synthetic_qa.py` (`warmup_cache_from_db`)

For each enriched document in `ContentDB`:
1. Prompt LLM: *"Generate N factual question-answer pairs whose answers can be found in this document."* (first 3000 chars)
2. Parse JSON response → `[(question, answer), ...]`
3. Decompose each question via `Decomposer` (or `RuleBasedDecomposer`)
4. Encode and insert a `CacheEntry` with the document's `doc_id` as evidence

This mode builds organic cache coverage from the document collection, no ground-truth labels needed.

#### Mode B — Gold Answer Injection (used in experiments)

**Implementation:** `experiments/common.py` (`direct_inject_warmup`), `experiments/exp_msmarco_balanced.py` (`_inject_warmup_attrhc`)

For each warmup example `(question, gold_answer)`:
1. Decompose query with `RuleBasedDecomposer` (no LLM, <50ms)
2. Encode `query_embedding = TextEncoder.encode([question])`
3. Build `CacheEntry` with typed buckets:
   - `EntitySubGoal` → `AttrPayload(value=name, embedding=TextEncoder.encode([name]), raw_text=name)` in `AttrType.ENTITY` bucket
   - `TimeSubGoal` → `AttrPayload(value=(ts0, ts1), embedding=zeros(1), raw_text="start..end")` in `AttrType.TIME` bucket
   - `NumericSubGoal` → `AttrPayload(value=v, embedding=zeros(1))` in `AttrType.NUMERIC` bucket
   - `GeoSubGoal` → `AttrPayload(value=name, embedding=TextEncoder.encode([name]), raw_text=name)` in `AttrType.GEO` bucket
4. `cache.insert(entry)` — entry has `answer = gold_answer`, `confidence = 0.9`

**Decoupling property:** Gold injection ensures that on a correct cache hit, the returned answer is the exact gold string, giving EM = 1 / F1 ≈ 1.0. On a false-positive hit (wrong entity returned), EM = 0 / F1 < 0.5. This cleanly separates accuracy signal from LLM generation variance.

---

### 1.3 Cache Dropout (Capacity-Bounded Eviction at Insert Time)

**Implementation:** `attrhc/cache/attrhc.py` (`AttrHC._dropout()`), `attrhc/cache/skyline/maintainer.py` (`SkylineMaintainer.maybe_dropout()`)

When `len(entries) > max_capacity` after an insert, the **HV-guided Pareto dropout** runs:

1. Build static three-signal matrix **Φ ∈ ℝ^{N×3}** for all current entries (no live query needed):

   | Signal | Definition | Purpose |
   |--------|-----------|---------|
   | `ω_static` | `cosine(e.query_emb, centroid)` → plateau-binned | Semantic centrality |
   | `φ_attr_static` | `(non-empty typed buckets) / 4` | Attribute richness |
   | `φ_pres_static` | `(unique content tokens in query) / 8`, capped at 1 | Query vocabulary richness |

   `centroid` = running mean of all cached query embeddings.

2. Compute the **Pareto skyline** of Φ (strict dominance: entry i dominates j iff ∀k: Φ[i,k] ≥ Φ[j,k] with at least one strict).

3. **Always retain skyline entries.** If `|skyline| ≥ max_capacity`, run greedy HV-maximisation dropout within the skyline to select exactly `max_capacity` entries (maximises hypervolume of retained set relative to reference point `ref`).

4. **Fill remaining quota** from non-skyline entries by marginal HV gain: add the non-skyline entry with the largest incremental hypervolume contribution.

This ensures the retained cache maximises **diversity** in the three-signal space — high-ω, attribute-rich, and vocabulary-rich entries are protected from eviction.

---

## Part II — Online: Caching & RAG

### 2.1 Query Decomposition

**Implementation:** `attrhc/decompose/rule_based.py` (`RuleBasedDecomposer`)  
**Latency:** < 50ms (no API calls)

A query `q` is mapped to a `Decomposition` = list of typed `SubGoal` objects:

```
SubGoal = EntitySubGoal | GeoSubGoal | TimeSubGoal | NumericSubGoal | SemanticSubGoal
```

The extraction pipeline runs in order:

#### Step 1: spaCy NER (primary)

`spaCy en_core_web_sm` processes the query. Each named entity is mapped by label:

| spaCy labels | Sub-goal type | Fields populated |
|---|---|---|
| `PERSON, ORG, PRODUCT, EVENT, WORK_OF_ART, NORP, FAC` | `EntitySubGoal` | `value=text`, `relation=ROOT_verb_lemma`, `tail=wh_word` |
| `GPE, LOC` | `GeoSubGoal` | `name=text` |
| `DATE, TIME` | `TimeSubGoal` | `start, end` (ISO 8601) via `parse_ts_range()` |
| `MONEY, QUANTITY, PERCENT, CARDINAL, ORDINAL` | `NumericSubGoal` | `value=float(first_number)` |

The `relation` and `tail` fields of `EntitySubGoal` encode the head-relation-tail (HRT) triple:
- `relation` = lemma of the ROOT verb (dep parse), e.g. `"found"` for "founded"
- `tail` = first WH-word (`what/when/where/who/which/how/why`)

#### Step 2: Regex Fallback (time only)

If no `TimeSubGoal` was found via NER, applies two regex patterns:

```python
_YEAR_RANGE_RE = r"\b(\d{4})\s*(?:[-–]|to|and)\s*(\d{4})\b"  # "2015-2020" or "2015 to 2020"
_YEAR_RE       = r"\b(1[0-9]{3}|2[0-9]{3})\b"                 # standalone 4-digit year
```

Year range → `TimeSubGoal(start=min(y1,y2), end=max(y1,y2), confidence=0.75)`  
Single year → `TimeSubGoal(start=y, end=y, confidence=0.70)`

#### Step 3: AttributeIndex Domain Keyword Matching

If an `AttributeIndex` is attached, it performs longest-match substring lookup against all stored entity/geo keys. Catches domain terms that NER misses (e.g., "photosynthesis", "GDPR", "mortgage rate").

#### Step 4: Semantic Catch-All

Always appended: `SemanticSubGoal(description=query, confidence=1.0)`  
This ensures every query has at least one sub-goal and falls back to pure cosine similarity when no typed attributes are extracted.

---

### 2.2 Cache Lookup

Three lookup strategies are implemented. They share the same `CacheEntry` index and differ only in their scoring and gating logic.

#### Data Structure: CacheEntry

```python
CacheEntry:
  query:            str              # original question text
  answer:           str              # cached LLM response
  query_embedding:  np.ndarray(dim,) # dense query vector (BGE or OpenAI)
  buckets:          dict[AttrType → AttributeBucket]
                    # each bucket: list[AttrPayload(value, embedding, raw_text)]
  evidence_ids:     list[str]        # doc_ids from ContentDB used to generate answer
  confidence:       float ∈ [0,1]   # EWMA-updated hit quality signal
  hit_count:        int              # total times served
  last_hit_at:      float            # Unix timestamp of last hit
  # Adaptive sigmoid state (AttrHC-adaptive only)
  sigmoid_obs:      list[(ω, c)]    # (cosine_score, correctness) observations
  sigmoid_t:        float = 0.70    # MLE-learned threshold
  sigmoid_gamma:    float = 5.0     # MLE-learned steepness
```

---

#### Strategy A — Three-Signal Pareto Lookup (`lookup_three_signal`)

**Used for:** Default pipeline mode (`lookup_mode = "three_signal"`)

For each candidate entry, compute three live signals given query `q`:

| Signal | Formula | Notes |
|--------|---------|-------|
| **ω** (Semantics) | `round(((cos(e.query_emb, q_emb) + 1) / 2) × B) / B` | Plateau-binned cosine, `B = 10` bins; prevents near-ties from separating identical entries |
| **φ_attr** (Coverage) | `covered_typed_goals / total_goals` | Fraction of sub-goal types that entry has non-empty buckets for |
| **φ_pres** (Presence) | `matching_key_terms / total_key_terms` | Fraction of entity names / years / numeric values appearing in `entry.query` text |

Key terms for φ_pres are extracted from sub-goals (entity values, time years, numeric values).

**Pareto filter:** Keep only entries `E_i` not strictly dominated:

```
E_i ∈ Skyline  iff  ∄ E_j : ω_j ≥ ω_i ∧ φ_attr_j ≥ φ_attr_i ∧ φ_pres_j ≥ φ_pres_i
                                    with at least one strict inequality
```

Within the Pareto set, the entry with highest ω is selected. A **HIT** is declared if:

```
ω_best ≥ ω_threshold   (default: 0.70)
```

---

#### Strategy B — Two-Tier Lookup, Static Threshold (`lookup_two_tier` = AttrHC-static)

**Used for:** `lookup_mode = "two_tier"` or `use_two_tier_lookup = True`

**Tier 1 — Attribute Hard Gate** (`_passes_hard_gate`):

For each candidate entry, all typed sub-goals are checked deterministically:

| Sub-goal type | Gate condition | Implementation |
|---|---|---|
| `SemanticSubGoal` | Always passes | No structural constraint |
| `EntitySubGoal` | `entry.ENTITY_bucket` exists **AND** `rapidfuzz.WRatio(query_entity, entry_raw_text) ≥ 90` | Case-insensitive fuzzy match; handles articles ("A corporation" vs "corporation") and capitalisation |
| `GeoSubGoal` | Same as entity, on `GEO_bucket` | |
| `TimeSubGoal` | Jaccard interval overlap ≥ 0.5: `inter(q_interval, e_interval) / union ≥ 0.5` | Point goal: containment check |
| `NumericSubGoal` | Proximity ≥ 0.5: `1 / (1 + |q_val - e_val| / scale) ≥ 0.5` → `|Δ| ≤ scale` | Default `scale = 1.0` |

If any typed constraint fails → entry is **rejected**. Entity queries that require a match cannot be served by entries without entity information (prevents generic-entry false-positives).

**Tier 2 — Cosine Soft Match:**

Among Tier-1 survivors, compute plateau-binned ω for each. Select the entry with maximum ω. Declare HIT if:

```
ω_best ≥ ω_threshold   (default: 0.70)
```

**Key property:** Tier 1 is entirely independent of the cosine threshold. Lowering/raising `ω_threshold` changes recall, never precision on entity-typed queries.

---

#### Strategy C — Attribute-Gated Adaptive Threshold (`lookup_adaptive` = AttrHC-adaptive)

**Used for:** `lookup_mode = "adaptive"`

**Tier 1:** Identical hard gate as Strategy B.

**Tier 2 — phi_attr-Modulated Threshold:**

For each Tier-1 survivor, compute a **continuous phi_attr score** φ ∈ [0, 1]:

| Sub-goal type | Continuous score |
|---|---|
| `EntitySubGoal` | `max(rapidfuzz.WRatio(query_entity, e_raw_text_k) for k) / 100` |
| `GeoSubGoal` | Same on GEO payloads |
| `TimeSubGoal` | `max(Jaccard(q_interval, e_interval_k) for k)` |
| `NumericSubGoal` | `max(1 / (1 + |q_val - e_val_k| / scale) for k)` |

Aggregate: `φ_attr_score = min(scores over typed sub-goals)` (bottleneck). Returns 0.5 (neutral) when no typed sub-goals present.

**Effective threshold selection:**

Pre-compute: `has_typed_goals = any(g is not SemanticSubGoal for g in sub_goals)`

```
Case 1  φ_attr ≥ φ_easy (0.85)                          →  effective_t = t_low (0.60)
Case 2  φ_attr <  φ_easy, |obs| ≥ 5                     →  effective_t = entry.sigmoid_t  (MLE-learned)
Case 3  φ_attr <  φ_easy, |obs| < 5, ¬has_typed_goals   →  effective_t = fallback_threshold
Case 4  φ_attr <  φ_easy, |obs| < 5,  has_typed_goals   →  effective_t = fallback + (t_low − fallback) × φ_attr / φ_easy
                                                             (linear interpolation: φ_attr=0 → fallback, φ_attr=φ_easy → t_low)
```

Default parameters: `φ_easy = 0.85`, `t_low = 0.60`, `fallback_threshold = 0.70`.  
In experiments, `fallback_threshold` is set to the GPTCache baseline threshold (0.85) via `--gptcache-threshold`.

**Critical correctness property (Case 3):** `_compute_phi_attr_score` returns 0.5 (a neutral sentinel) when the query has *no* typed sub-goals. Without the `has_typed_goals` guard, phi_attr=0.5 would be fed into the Case 4 interpolation, reducing effective_t from 0.85 down to ≈ 0.70, and causing false positives on hard-negative queries that share structure but differ in entity. Case 3 prevents this: pure-semantic queries (SemanticSubGoal only) receive no threshold relaxation, regardless of phi_attr.

**Online sigmoid learning** via `record_obs(entry_id, ω, c)`:

When external feedback is available (e.g., gold answer comparison in experiment), call:

```python
cache.record_obs(entry_id, omega, c)  # c = f1_score(returned_answer, gold)
```

The per-entry sigmoid `L(ω; t, γ) = 1 / (1 + exp(−γ(ω − t)))` is refitted via **unregularised logistic regression** (sklearn `C=∞`) once at least 5 observations are accumulated, then every 5 new observations:

```
(t*, γ*) = argmax Σ_i  c_i log L(ω_i; t, γ) + (1 − c_i) log(1 − L(ω_i; t, γ))
```

Observation buffer is capped at 50 entries (sliding window). Parameters are clamped: `t ∈ [0.40, 0.95]`, `γ ∈ [0.1, 50.0]`.

**Semantic interpretation:** When entity matching is exact (φ_attr ≈ 1.0), a lower cosine threshold suffices — a paraphrase of the same entity query can be served at ω ≈ 0.60 with no risk of entity mismatch. When entity matching is uncertain (φ_attr ≈ 0.5 and there *are* typed goals), the threshold is interpolated toward the fallback. When there are *no* typed goals at all (pure-semantic query), phi_attr carries no structural signal and the full fallback threshold is used unconditionally to prevent cross-topic false positives. The per-entry sigmoid learning refines the threshold further once ≥ 5 observations accumulate, but at typical benchmark scales (2–3 paraphrases per question) this branch rarely activates — sigmoid refit requires repeated hits on the same cache entry.

---

### 2.3 Cache Miss Path: Skyline RAG Retrieval

**Implementation:** `attrhc/retrieval/skyline_retriever.py` (`SkylineRetriever.retrieve_for_subgoals`)

On cache miss, retrieve top-k documents using the same three-signal Pareto scoring as the cache lookup, but applied to the document corpus:

For each document `d` in `ContentDB`, compute:

| Signal | Formula |
|--------|---------|
| **ω** | `round(((d.embedding · q_emb + 1) / 2) × B) / B` — single BLAS matmul over all N docs |
| **φ_attr** | Fraction of sub-goal types with non-empty attribute fields in `d` (entity_embs / time_ranges / numeric_vals / geo_embs) |
| **φ_pres** | Fraction of key terms (entity names, years, numeric values) that appear in `d.text` via substring search |

Pareto skyline selection: documents not dominated in all three dimensions. Ranked within the skyline by ω. Returns top-k skyline documents.

**Fallback:** If the Pareto skyline is empty (degenerate case), falls back to pure dense top-k by cosine.

The retrieved passages are concatenated as evidence and passed to the LLM for generation.

---

### 2.4 Write-Back

After LLM generation, if `write_back = True` and the answer quality exceeds `write_back_threshold` (default 0.7, evaluated via `Evaluator`), a new `CacheEntry` is constructed and inserted into the cache. This enables progressive cache population during deployment.

---

## Part III — Cache Management

### 3.1 Cache Eviction (At Write-Back / Insert Time)

**Implementation:** `attrhc/cache/eviction.py`, `attrhc/cache/attrhc.py` (`_dropout`)

When cache capacity is exceeded (`len(entries) > max_capacity`), the **confidence-weighted LRU** eviction policy ranks all entries:

```
eviction_priority(E) = −age + α × confidence × Λ
```

Where:
- `age = now − E.last_hit_at` (seconds since last access)
- `α = 0.3` (confidence boost weight)  
- `Λ = 3600` (1-hour equivalent boost per unit confidence)
- `confidence ∈ [0, 1]` — EWMA-updated from evaluator feedback: `c_new = (1−β)·c_old + β·signal`

Entries with **lower priority** (old + low-confidence) are evicted first. A high-confidence entry that hasn't been accessed recently still receives a meaningful boost (`+0.3 × Λ × 1.0 = 1080` seconds equivalent), preventing eviction of verified-correct but temporarily under-utilised entries.

### 3.2 Skyline-Guided Capacity Management (Dropout)

The eviction above handles individual inserts. For bulk capacity management (e.g., after model reloads or major cache growth), **Pareto HV-guided dropout** (`SkylineMaintainer.maybe_dropout`) is applied using static three-signal proxies:

- **ω_static** = cosine(entry.query_emb, running_centroid) — Pareto-protects semantically central entries
- **φ_attr_static** = non-empty typed buckets / 4 — protects attribute-rich entries
- **φ_pres_static** = unique content tokens / 8 — protects vocabulary-rich entries

The retained set maximises the **hypervolume** of the three-signal cube — guaranteeing the cache covers the full semantic/attribute/vocabulary space rather than collapsing to a narrow cluster of similar entries.

---

## Summary Table: Lookup Strategy Comparison

| Strategy | Decomposer | Tier 1 Gate | Tier 2 Threshold | FP protection |
|---|---|---|---|---|
| **Three-signal** (`lookup_three_signal`) | LLM or Rule | None | ω ≥ 0.70 static, Pareto filter | Weak (Pareto reduces but doesn't eliminate) |
| **AttrHC-static** (`lookup_two_tier`) | Rule-based | Entity/Time/Numeric hard gate (WRatio ≥ 90) | ω ≥ 0.70 static | Strong on entity-typed queries |
| **AttrHC-adaptive** (`lookup_adaptive`) | Rule-based | Same hard gate | φ_attr-modulated: t_low (0.60) → fallback; pure-semantic queries always use fallback; refined via per-entry sigmoid MLE (requires ≥ 5 obs) | Strong; higher recall on entity paraphrases, no FP regression on pure-semantic queries |

**Observed behaviour on MS MARCO Balanced test set (500 warmup + 500 test):**

| Query type | GPTCache / vCache | AttrHC-static | AttrHC-adaptive |
|---|---|---|---|
| Paraphrase (should HIT) | High hit rate | High hit rate | High hit rate (same at current scale; t_low benefit requires ≥ 5 paraphrases/question to activate sigmoid) |
| Hard negative (same template, different entity) | Moderate–high FP | Near-zero FP (hard gate) | Near-zero FP (same hard gate + has_typed_goals guard) |
| Novel (unrelated) | Low FP | Low FP | Low FP |
| Pure-semantic (no NER entities) | Low FP | Low FP | Low FP (Case 3 guard prevents threshold reduction) |

**Note:** At MS MARCO Balanced scale, AttrHC-adaptive and AttrHC-static produce nearly identical F1 and hit rates, because the per-entry sigmoid (Case 2) requires ≥ 5 observations per entry — the benchmark provides only 2–3 paraphrases per question. The adaptive advantage is expected to emerge on larger, more repetitive query workloads.

---

## Key File Index

| Component | File |
|---|---|
| CacheEntry, AttributeBucket, AttrPayload | `attrhc/cache/entry.py` |
| AttrHC (lookup, insert, eviction) | `attrhc/cache/attrhc.py` |
| Three-signal matrix, φ/ω definitions | `attrhc/cache/three_signal.py` |
| Per-type φ_τ, ω (typed skyline) | `attrhc/cache/skyline/typed_skyline.py` |
| Pareto HV dropout | `attrhc/cache/skyline/maintainer.py`, `greedy_hv.py` |
| Eviction policy | `attrhc/cache/eviction.py` |
| Sub-goal schema | `attrhc/decompose/schema.py` |
| RuleBasedDecomposer | `attrhc/decompose/rule_based.py` |
| Document enrichment | `attrhc/retrieval/doc_enricher.py` |
| ContentDB (document store) | `attrhc/retrieval/content_db.py` |
| SkylineRetriever (RAG) | `attrhc/retrieval/skyline_retriever.py` |
| AttributeIndex (keyword table) | `attrhc/retrieval/attr_index.py` |
| Pipeline orchestration | `attrhc/rag/pipeline.py` |
| Synthetic QA warmup | `attrhc/offline/synthetic_qa.py` |
| Balanced benchmark experiment | `experiments/exp_msmarco_balanced.py` |
