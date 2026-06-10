# AttrHC System Design — v5

> **Version:** 2026-06-10  
> **Previous version:** v4-revised (2026-06-05)  
> **Status:** Current implementation. `attrhc_adaptive_v5` is added alongside the
> existing `attrhc_adaptive` (which retains the `PerEntryOnlineLearner` path).
> Diff vs. v4-revised is concentrated in §2.2 Strategy B (new `adaptive_v5`
> mode with closed-form τ(e, q) formula) and the changelog at the end of this file.

---

## Overview

AttrHC (Attribute-aware Hierarchical Cache) is a typed query cache for LLM-based
RAG pipelines. It decomposes user queries into structured sub-goals (entity,
time, numeric, geo, semantic), stores cached answers with matching typed
attribute buckets, and uses a two-tier lookup that first applies a **hard
structural gate** and then a **soft semantic threshold** — avoiding the
false-positive failures of pure cosine similarity caches.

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

The production lookup is **strictly two-tier**. There is no third "Pareto
filter" lookup mode — earlier `lookup_three_signal` was a Pareto-filtered
cosine path that has been removed. Only `lookup_two_tier` (static threshold)
and the adaptive path (`lookup_tier2_adaptive`, fed by the per-entry online
learner) remain.

---

## Part I — Offline: Preparation

### 1.1 Content Database Construction with Adaptive Attributes

**Implementation:** `attrhc/retrieval/content_db.py` (`Document`, `ContentDB`),
`attrhc/retrieval/doc_enricher.py` (`DocEnricher`).

Each retrieved passage is stored as a `Document` with:

| Field | Type | Description |
|-------|------|-------------|
| `doc_id` | `str` | Stable identifier |
| `text` | `str` | Raw passage text |
| `embedding` | `np.ndarray (dim,)` | Dense text embedding (BGE-base 768-dim or OpenAI 1536-dim), L2-normalised |
| `entity_embs` | `list[np.ndarray]` | One 768-dim embedding per NER entity (PERSON/ORG/PRODUCT/NORP/FAC/EVENT/WORK_OF_ART) |
| `entity_names` | `list[str]` | Raw entity name strings (for AttributeIndex exact matching) |
| `geo_embs` | `list[np.ndarray]` | One 768-dim embedding per geo mention (GPE/LOC) |
| `geo_names` | `list[str]` | Raw geo name strings |
| `time_ranges` | `list[(float, float)]` | Unix timestamp pairs from date expressions |
| `numeric_vals` | `list[float]` | Raw numeric values from MONEY/QUANTITY/PERCENT/CARDINAL |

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
Post-enrichment, a keyword lookup table is built from `entity_names` and
`geo_names`. Also indexes noun chunks from document text for domain terms
(e.g., "photosynthesis", "mortgage rate") that NER misses. Used by
`RuleBasedDecomposer` at query time.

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
1. Prompt LLM: *"Generate N factual question-answer pairs whose answers can
   be found in this document."* (first 3000 chars)
2. Parse JSON response → `[(question, answer), ...]`
3. Decompose each question via `Decomposer` (or `RuleBasedDecomposer`)
4. Encode and insert a `CacheEntry` with the document's `doc_id` as evidence

This mode builds organic cache coverage from the document collection, no
ground-truth labels needed.

#### Mode B — Gold Answer Injection (used in experiments)

**Implementation:** `experiments/common.py` (`direct_inject_warmup`),
`experiments/exp_msmarco_balanced.py` (`_inject_warmup_attrhc`).

For each warmup example `(question, gold_answer)`:
1. Decompose query with `RuleBasedDecomposer` (no LLM, <50ms)
2. Encode `query_embedding = TextEncoder.encode([question])`
3. Build `CacheEntry` with typed buckets:
   - `EntitySubGoal` → `AttrPayload(value=name, embedding=TextEncoder.encode([name]), raw_text=name)` in `AttrType.ENTITY` bucket
   - `TimeSubGoal` → `AttrPayload(value=(ts0, ts1), embedding=zeros(1), raw_text="start..end")` in `AttrType.TIME` bucket
   - `NumericSubGoal` → `AttrPayload(value=v, embedding=zeros(1))` in `AttrType.NUMERIC` bucket
   - `GeoSubGoal` → `AttrPayload(value=name, embedding=TextEncoder.encode([name]), raw_text=name)` in `AttrType.GEO` bucket
4. `cache.insert(entry)` — entry has `answer = gold_answer`, `confidence = 0.9`

**Decoupling property:** Gold injection ensures that on a correct cache hit,
the returned answer is the exact gold string, giving EM = 1 / F1 ≈ 1.0. On
a false-positive hit (wrong entity returned), EM = 0 / F1 < 0.5. This
cleanly separates accuracy signal from LLM generation variance.

---

### 1.3 Cache Dropout (Capacity-Bounded Eviction at Insert Time)

**Implementation:** `attrhc/cache/attrhc.py` (`AttrHC._dropout()`),
`attrhc/cache/skyline/maintainer.py` (`SkylineMaintainer.maybe_dropout()`).

When `len(entries) > max_capacity` after an insert, the **HV-guided Pareto
dropout** runs:

1. Build static three-signal matrix **Φ ∈ ℝ^{N×3}** for all current entries
   (no live query needed):

   | Signal | Definition | Purpose |
   |--------|-----------|---------|
   | `ω_static` | `cosine(e.query_emb, centroid)` → plateau-binned | Semantic centrality |
   | `φ_attr_static` | `(non-empty typed buckets) / 4` | Attribute richness |
   | `φ_pres_static` | `(unique content tokens in query) / 8`, capped at 1 | Query vocabulary richness |

   `centroid` = running mean of all cached query embeddings.

2. Compute the **Pareto skyline** of Φ (strict dominance: entry i dominates j
   iff ∀k: Φ[i,k] ≥ Φ[j,k] with at least one strict).

3. **Always retain skyline entries.** If `|skyline| ≥ max_capacity`, run
   greedy HV-maximisation dropout within the skyline to select exactly
   `max_capacity` entries (maximises hypervolume of retained set relative to
   reference point `ref`).

4. **Fill remaining quota** from non-skyline entries by marginal HV gain:
   add the non-skyline entry with the largest incremental hypervolume
   contribution.

This ensures the retained cache maximises **diversity** in the three-signal
space — high-ω, attribute-rich, and vocabulary-rich entries are protected
from eviction.

---

## Part II — Online: Caching & RAG

### 2.1 Query Decomposition

**Implementation:** `attrhc/decompose/rule_based.py` (`RuleBasedDecomposer`)  
**Latency:** < 50ms (no API calls)

A query `q` is mapped to a `Decomposition` = list of typed `SubGoal` objects:

```
SubGoal = EntitySubGoal | TimeSubGoal | NumericSubGoal
        | GeoSubGoal     | SemanticSubGoal | RawSubGoal
```

`RawSubGoal` is a free-form description fallback used when typed extraction
fails. It carries no bucket and is matched via Tier 2 cosine only.

The extraction pipeline runs in order:

#### Step 1: spaCy NER (primary)

`spaCy en_core_web_sm` processes the query. Each named entity is mapped by
label:

| spaCy labels | Sub-goal type | Fields populated |
|---|---|---|
| `PERSON, ORG, PRODUCT, EVENT, WORK_OF_ART, NORP, FAC` | `EntitySubGoal` | `value=text`, `relation=ROOT_verb_lemma`, `tail=wh_word` |
| `GPE, LOC` | `GeoSubGoal` | `name=text` |
| `DATE, TIME` | `TimeSubGoal` | `start, end` (ISO 8601) via `parse_ts_range()` |
| `MONEY, QUANTITY, PERCENT, CARDINAL, ORDINAL` | `NumericSubGoal` | `value=float(first_number)` |

The `relation` and `tail` fields of `EntitySubGoal` encode the
head-relation-tail (HRT) triple:
- `relation` = lemma of the ROOT verb (dep parse), e.g. `"found"` for "founded"
- `tail` = first WH-word (`what/when/where/who/which/how/why`)

**Case-sensitivity caveat:** spaCy NER is case-sensitive. Lowercase warmup
text produces empty entity buckets, which historically caused hard-gate
false-rejects. Current gate semantics (see §2.2) treat empty buckets as
"not applicable" rather than "rejection trigger", so this is no longer a
correctness bug but it does reduce the structural signal available for
paraphrase matching. The gold-warmup experiments avoid this by storing
gold answers with their original-case questions, but production warmup
should keep the original case in cache text.

#### Step 2: Regex Fallback (time only)

If no `TimeSubGoal` was found via NER, applies two regex patterns:

```python
_YEAR_RANGE_RE = r"\b(\d{4})\s*(?:[-–]|to|and)\s*(\d{4})\b"  # "2015-2020" or "2015 to 2020"
_YEAR_RE       = r"\b(1[0-9]{3}|2[0-9]{3})\b"                 # standalone 4-digit year
```

Year range → `TimeSubGoal(start=min(y1,y2), end=max(y1,y2), confidence=0.75)`  
Single year → `TimeSubGoal(start=y, end=y, confidence=0.70)`

#### Step 3: AttributeIndex Domain Keyword Matching

If an `AttributeIndex` is attached, it performs longest-match substring
lookup against all stored entity/geo keys. Catches domain terms that NER
misses (e.g., "photosynthesis", "GDPR", "mortgage rate").

#### Step 4: Semantic Catch-All

Always appended: `SemanticSubGoal(description=query, confidence=1.0)`  
This ensures every query has at least one sub-goal and falls back to pure
cosine similarity when no typed attributes are extracted.

---

### 2.2 Cache Lookup (Two-Tier)

There are exactly **two** cache-lookup strategies. Both share Tier 1 (the
hard gate) and differ only in the Tier 2 threshold source.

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
```

The lookup pipeline:

```
Query q
  │
  ▼ Tier 1: _passes_hard_gate(entry, sub_goals)
  │   Hard structural checks: entity / geo / time / numeric
  │   "Skip if no bucket" rule (see below) prevents over-rejection
  │
  ▼ Tier 2: ω = cosine(entry.query_emb, q_emb)
      Strategy A: HIT iff ω ≥ cosine_threshold (default 0.85)
      Strategy B: HIT iff ω ≥ τ(φ_attr, φ_pres; per-entry 3-D logistic)
```

#### Tier 1 — Attribute Hard Gate (`_passes_hard_gate`)

The hard gate is a **structural compatibility filter**: an entry is rejected
only if it carries a typed constraint that **conflicts with** the test
query's constraint of the same type. The gate never rejects an entry merely
because the entry lacks a bucket for a type the query carries — missing
buckets are treated as "no opinion, defer to Tier 2 cosine".

| Sub-goal type | Gate condition | Skip behaviour |
|---|---|---|
| `SemanticSubGoal` | Always passes | n/a |
| `EntitySubGoal` | `entry.ENTITY_bucket` exists **AND** `rapidfuzz.WRatio(query_entity, entry_raw_text) ≥ 90` for at least one entry payload | If entry has no entity/category bucket → **skip** (defer to Tier 2) |
| `GeoSubGoal` | Same as entity, on `GEO_bucket` | If entry has no geo bucket → **skip** |
| `TimeSubGoal` | For at least one entry payload: Jaccard interval overlap ≥ 0.5 with goal range, **OR** year-granularity containment (see below) | If entry has no time bucket → **skip** |
| `NumericSubGoal` | Proximity ≥ 0.5: `1 / (1 + |q_val - e_val| / scale) ≥ 0.5` → `|Δ| ≤ scale` (default `scale = 1.0`) | If entry has no numeric bucket → **skip** |

**Rationale for "skip if no bucket":** the warmup query may not have carried
a time/numeric/geo mention (e.g., "what does TCBI stand for?" has no
time). Forcing the gate to reject such entries whenever the test query adds
a time/numeric constraint would create a large class of false rejects. By
contrast, for entity/geo the "skip if no bucket" rule is the *only* way to
avoid the lowercase-warmup bug (see §2.1 caveat): the gate simply has no
structural signal to compare.

**Year-granularity containment fallback** (in `_match_time`): when the
cached payload is a year-point (e.g., warmup stored `"2023"` as
`[2023-01-01, 2023-01-01]`) and the goal is a wider year-range (e.g., test
stored `[2023-01-01, 2024-01-01]`), the strict Jaccard is 0 (the cached
interval is a point), so an additional containment check is applied:
`goal_lo ≤ cached_point ≤ goal_hi` AND `goal_range_width > 1 day`. This
recovers paraphrase matches that differ only in date-string granularity.

#### Strategy A — Two-Tier Lookup, Static Threshold (`lookup_two_tier`)

**Used for:** `lookup_mode = "two_tier"`.

Tier 2 selects the entry with the highest raw cosine among Tier-1 survivors
and declares HIT if:

```
ω_best ≥ cosine_threshold   (default 0.85)
```

**Key property:** Tier 1 is entirely independent of the cosine threshold.
Lowering/raising `cosine_threshold` changes recall, never precision on
entity-typed queries.

#### Strategy B — Two-Tier Lookup, Attribute-Theoretic Threshold (`lookup_tier2_v5`)

**Used for:** `lookup_mode = "adaptive_v5"`.

This strategy replaces the online-learned per-entry threshold with a
**closed-form, theoretically-grounded τ(e, q)** derived from the explicit/
implicit subgoal taxonomy. The key insight is that cosine similarity alone
is insufficient when two queries are semantically close but differ in
**temporal or domain-sensitivity** — i.e., one asks about a fact that
changes frequently while the other does not. τ(e, q) raises the cosine bar
precisely when entry `e`'s domain is volatile and query `q` lacks explicit
anchoring.

**Implementation:** `attrhc/cache/tau_v5.py` (`compute_tau_v5`),
`attrhc/cache/tier2_lookup_v5.py` (`lookup_tier2_v5`).

##### 2.2.1 Explicit / Implicit Subgoal Taxonomy (complete binary partition)

Every subgoal is classified into exactly one class — this partition is
**complete** (no subgoal falls outside either class):

| Class | Definition | AttrHC SubGoal types |
|-------|-----------|----------------------|
| **Explicit** | Attribute is directly verifiable from query surface form | `TimeSubGoal` (absolute date), `EntitySubGoal`, `NumericSubGoal` (with concrete value), `GeoSubGoal` |
| **Implicit** | Attribute stability depends on domain knowledge, not surface form | `TimeSubGoal` (relative/deictic), `NumericSubGoal` (no concrete value), `SemanticSubGoal`, `RawSubGoal` |

This classification is grounded in the NLP temporal expression literature
(TempEval-3 / ISO-TimeML): explicit expressions are calendar-anchored;
implicit (deictic) expressions require resolving against a reference time.

##### 2.2.2 τ(e, q) Formula

```
τ(e, q) = τ_base + α · Ψ_exp(e, q) + β · V(e) · (1 − A_exp(q))
```

clipped to `[τ_min, τ_max] = [0.75, 0.97]`, with defaults
`τ_base = 0.85`, `α = β = 0.07`.

**Ψ_exp(e, q) — explicit conflict score** ∈ [0, 1]:

```
Ψ_exp(e, q) = (1 / |T_exp|) · Σ_{t ∈ T_exp}  𝟙[conflict_t(q, e)]
```

where `T_exp = {Time_abs, Entity, Numeric_val, Geo}` and
`conflict_t(q, e) = 1` iff both `q` and `e` carry a subgoal of type `t`
and their attribute values are incompatible (different absolute year,
different entity name, different geo name, numeric value mismatch > 10%).
This signal is 0 when no typed conflict exists; the cosine alone decides.

**V(e) — domain volatility** of entry `e` ∈ [0, 1]:

Computed as `max over entry's subgoals` of a per-type volatility score:

| Subgoal type (entry) | v(s) | Rationale |
|---|---|---|
| `NumericSubGoal` in financial/market domain | 0.8 | Stock price, market cap — daily updates |
| `TimeSubGoal` (deictic / relative) | 0.6 | "Latest", "current" — answer tracks time |
| `EntitySubGoal` (person/role) | 0.5 | CEO, official roles — change over months |
| `EntitySubGoal` (org/product) | 0.3 | Organizations change slowly |
| `GeoSubGoal` | 0.1 | Geographic facts are near-permanent |
| `SemanticSubGoal` / encyclopedic | 0.1 | Definitions and stable facts |
| `RawSubGoal` | 0.2 | Unknown domain, conservative default |

Domain detection for `NumericSubGoal`: the entry's query text is checked for
financial keywords (see `_FINANCIAL_KEYWORDS` in `tau_v5.py`).

**A_exp(q) — explicit anchoring of query q** ∈ [0, 1]:

```
A_exp(q) = |{t ∈ T_exp : bucket_t(q) ≠ ∅}| / |T_exp|
```

Measures the fraction of explicit subgoal types that query `q` carries.
High A_exp means the query has explicit date/entity/numeric/geo constraints
that self-anchor the answer (e.g., "What was Apple's stock price on Jan 3,
2023?" has A_exp ≈ 0.75). Low A_exp means the query is implicitly
time-sensitive (e.g., "What is Apple's current stock price?" has A_exp ≈ 0).

##### 2.2.3 Interpretation and Behaviour

| Query pattern | τ effect |
|---|---|
| Paraphrase (same entities, no date conflict) | `Ψ_exp ≈ 0`, `V(e) low` for encyclopedic entries → `τ ≈ 0.85`; no regression |
| Implicit time-sensitive ("current stock price") | `A_exp(q) ≈ 0`, `V(e) = 0.8` (financial Numeric) → `τ ≈ 0.91`; FP blocked |
| Explicit anchor ("Apple stock Jan 3 2023") vs cached "Jan 5 2023" | `Ψ_exp = 0.25` (Time conflict) → `τ ≈ 0.87`; raises bar |
| Explicit anchor, no conflict | `Ψ_exp ≈ 0`, `A_exp(q) = 0.5` → implicit term halved → `τ ≈ 0.86`; near-static |

This design addresses the 84/104 high-cos HN false positives in the CRAG
benchmark that lack explicit time keywords but are implicitly time-sensitive
(financial domain, no explicit date → A_exp ≈ 0, V(e) ≈ 0.8 → τ ≈ 0.91).

##### 2.2.4 AEJ — Attribute-Enhanced Judge (zero-LLM oracle)

`AttributeEnhancedJudge` (`attrhc/cache/aej.py`) is a **zero-LLM**
correctness oracle that replaces LLM-as-judge (used in vCache) to generate
training labels without extra API costs.

**Inputs:** `(cached_answer, retrieved_docs, sub_goals)`  
**Output:** `(correct: bool, grounding_score: float)`

**Grounding score formula:**

```
grounding = 0.45 × entity_score
          + 0.30 × keyword_score
          + 0.25 × attribute_score

correct = (grounding >= 0.50)
```

| Component | Method | Checks |
|-----------|--------|--------|
| **entity_score** | spaCy NER on cached_answer; rapidfuzz WRatio ≥ 85 against doc entities | Are key named entities in the answer supported by retrieved docs? |
| **keyword_score** | spaCy noun chunks; partial_ratio ≥ 80 against doc keywords | Are key noun phrases grounded in docs? |
| **attribute_score** | For each sub_goal, check typed value (year / number / entity name) appears in both answer and doc_text | Are structured attribute values consistent? |

vs. vCache LLM-as-Judge: vCache calls an LLM to verify each cache hit
during online learning, incurring token cost on every observation. AEJ
uses spaCy + rapidfuzz locally, orders of magnitude faster with no API
dependency.

---

### 2.3 Cache Miss Path: Skyline RAG Retrieval

**Implementation:** `attrhc/retrieval/skyline_retriever.py`
(`SkylineRetriever.retrieve_for_subgoals`).

On cache miss, retrieve top-k documents using the same three-signal Pareto
scoring as the cache lookup, but applied to the document corpus. The 3-D
phi design (see `docs/skyline-retrieval.md` for the full design memo)
optimises away the per-doc Python loops over `entity_embs / time_ranges /
numeric_vals / geo_embs` that previously dominated retrieval latency.

For each document `d` in `ContentDB`, compute three scalars:

| Signal | Formula | Complexity |
|--------|---------|------------|
| **ω** | `((d.embedding · q_emb + 1) / 2)` — raw cosine in [0,1] for ranking; **plateau-binned `B = 10`** version used for Pareto (so ties don't block dominance) | O(N·d), single BLAS matmul |
| **φ_attr** | `mean_k match(d, g_k)` over typed sub-goals (Entity/Time/Numeric/Geo). Per-type match: `max_e cos(g_emb, e)` for Entity/Geo; `overlap(g.range, d.time_ranges)` for Time; `1.0` if any `d.numeric_vals` within 5% of `g.value` for Numeric. Falls back to substring on `entity_names` / `geo_names` if embeddings missing. SemanticSubGoal → 1.0 (neutral, let ω rank). | O(N · K_sg) similarity checks |
| **φ_pres** | `mean_k I(key_term(g_k) ∈ d.text, lower)` for typed sub-goals + **soft cosine contribution** `(cos(g_emb, d.embedding) + 1)/2` for each `SemanticSubGoal` (averaged over the same `K_sg` denominator) | O(N · K_sg) substring + cosine |

**Pareto skyline selection:** documents not dominated in all three
dimensions (using the plateau-binned ω so ties don't block dominance;
strict `>` in at least one dim is required for a doc to dominate).
Ranked within the skyline by **raw** ω as tie-breaker.

**Backfill (LLM context padding):** a non-empty skyline is not
guaranteed to be ≥ top_k — the dominant cluster may have < top_k members.
After skyline selection we backfill with the next-highest-raw-ω
non-skyline docs (still inside the pre-filter) until the LLM gets a full
top_k context. This trades Pareto purity for completeness: the LLM
always sees top_k candidates, and the order is "skyline first, dense
backfill second."

**Semantic pre-filter:** φ_attr and φ_pres are computed on the top
`N_pre = max(top_k·4, 40)` docs by **raw** ω (not the plateau-binned
version — that would collapse intra-bin ordering). This is what makes
Pareto tractable on a 10k-doc corpus: O(N²) → O(N_pre²) ≈ 50000× faster.

**Fallback:** if the Pareto skyline is empty (degenerate case, e.g.,
all candidates tied in all 3 dims), falls back to pure dense top-k by
cosine.

The retrieved passages are concatenated as evidence and passed to the LLM
for generation.

> Implementation detail: `key_term(g)` for a `TimeSubGoal` extracts only
> the 4-digit year from `g.start` to avoid month/day format mismatches; for
> a `NumericSubGoal` the value is integer-formatted when integral (so `"7"`
> matches `"after 7"` correctly). The `overlap(g.range, d.time_ranges)`
> formula in φ_attr parses ISO dates via `_parse_iso_to_ts` and returns
> `min(1, ov_secs / sg_span_secs)`. See `docs/skyline-retrieval.md` for
> the benchmark showing the 581× → ~5ms speedup (N=3000 docs).

---

### 2.4 Write-Back

After LLM generation, if `write_back = True` and the answer quality
exceeds `write_back_threshold` (default 0.7, evaluated via `Evaluator`),
a new `CacheEntry` is constructed and inserted into the cache. This
enables progressive cache population during deployment.

---

## Part III — Cache Management

### 3.1 Cache Eviction (At Write-Back / Insert Time)

**Implementation:** `attrhc/cache/eviction.py`, `attrhc/cache/attrhc.py`
(`_dropout`).

When cache capacity is exceeded (`len(entries) > max_capacity`), the
**confidence-weighted LRU** eviction policy ranks all entries:

```
eviction_priority(E) = −age + α × confidence × Λ
```

Where:
- `age = now − E.last_hit_at` (seconds since last access)
- `α = 0.3` (confidence boost weight)  
- `Λ = 3600` (1-hour equivalent boost per unit confidence)
- `confidence ∈ [0, 1]` — EWMA-updated from evaluator feedback: `c_new = (1−β)·c_old + β·signal`

Entries with **lower priority** (old + low-confidence) are evicted first.
A high-confidence entry that hasn't been accessed recently still receives
a meaningful boost (`+0.3 × Λ × 1.0 = 1080` seconds equivalent),
preventing eviction of verified-correct but temporarily under-utilised
entries.

### 3.2 Skyline-Guided Capacity Management (Dropout)

The eviction above handles individual inserts. For bulk capacity
management (e.g., after model reloads or major cache growth), **Pareto
HV-guided dropout** (`SkylineMaintainer.maybe_dropout`) is applied using
static three-signal proxies:

- **ω_static** = cosine(entry.query_emb, running_centroid) — Pareto-protects semantically central entries
- **φ_attr_static** = non-empty typed buckets / 4 — protects attribute-rich entries
- **φ_pres_static** = unique content tokens / 8 — protects vocabulary-rich entries

The retained set maximises the **hypervolume** of the three-signal cube
— guaranteeing the cache covers the full semantic/attribute/vocabulary
space rather than collapsing to a narrow cluster of similar entries.

---

## Summary Table: Lookup Strategy Comparison

| Strategy | API | Tier 1 Gate | Tier 2 Threshold | FP protection |
|---|---|---|---|---|
| **AttrHC-static** | `lookup_two_tier(sub_goals, q_emb)` | Entity/Geo/Time/Numeric hard gate; "skip if no bucket" + year-granularity containment | ω ≥ `cosine_threshold` (default 0.85) | Strong on entity-typed queries |
| **AttrHC-adaptive-v5** | `lookup_tier2_v5(cache, sub_goals, q_emb)` | Same hard gate | Closed-form `τ(e, q) = 0.85 + 0.07·Ψ_exp(e,q) + 0.07·V(e)·(1−A_exp(q))`, clipped to [0.75, 0.97]; no online learning | Strong on implicit time-sensitive FPs (financial/current-state queries); no data sparsity issue; requires no warmup calibration |

**Removed modes:** the earlier `lookup_three_signal` (Pareto-filtered cosine
with `omega_threshold = 0.70` and no structural gate) and its corresponding
`lookup_mode = "three_signal"` are gone. Tier 1 is always enforced in the
current pipeline; the only degree of freedom is whether the threshold is
static or learned.

**Observed behaviour on CRAG balanced test set (200 warmup + 700 test, gold
warmup):**

| Query type | gptcache_on (cosine only) | AttrHC-static | AttrHC-adaptive |
|---|---|---|---|
| Paraphrase (should HIT) | High hit rate, but FP-prone on entity swaps | High hit rate, near-zero FP on hard negs | Same as static at current scale (sigmoid refit requires ≥ 5 paraphrases/entry — CRAG provides only 2–3) |
| Hard negative (same template, different entity) | Moderate–high FP | Near-zero FP (hard gate) | Near-zero FP |
| Novel (unrelated) | Low FP | Low FP | Low FP |
| Pure-semantic (no NER entities) | Low FP | Low FP | Low FP (fallback threshold applies; no relaxation) |

---

## Cross-references

- **Adaptive threshold model details** (refit triggers, CI margin, AEJ
  pseudo-positive/negative rules, fallback hierarchy) — see
  `docs/AdaptiveThreshold.md`.
- **Skyline retrieval design memo** (3-D phi derivation from
  RAG-Sketch, complexity analysis, benchmark numbers) — see
  `docs/skyline-retrieval.md`.
- **Motivation, claim structure, and FP attribution on HotpotQA / PopQA** —
  see `docs/motivation.md`.

---

## Changelog (v4-revised → v5)

| Section | Change | Rationale |
|---|---|---|
| §2.2 Strategy B | Added `adaptive_v5` mode: closed-form `τ(e,q) = τ_base + α·Ψ_exp + β·V(e)·(1−A_exp(q))` (no online learning). `adaptive` mode with `PerEntryOnlineLearner` is retained for comparison. | Online learning infeasible at CRAG data density (median 3.8 queries/entry); population threshold frozen at τ_pop=0.925 (8.5pp above static), causing 161 paraphrase regressions |
| §2.2 Strategy B | Added Explicit/Implicit subgoal taxonomy (§2.2.1) | Provides theoretically complete, literature-grounded partition of subgoal types by surface-form verifiability |
| §2.2.2 | τ(e,q) formula with three components: τ_base, Ψ_exp (explicit conflict), V(e)·(1−A_exp(q)) (implicit volatility) | Targets the 84/104 static FPs that lack explicit time keywords but are implicitly time-sensitive; encyclopedic paraphrases unaffected |
| Key file index | Added `attrhc/cache/tau_v5.py`, `attrhc/cache/tier2_lookup_v5.py` | New implementation files |

## Changelog (v4 → v4-revised)

| Section | Change | Rationale |
|---|---|---|
| §2.2 Tier 1 | "skip if no bucket" for Entity/Geo/Time/Numeric; year-granularity containment fallback in `_match_time` | v4 documented pre-`492e268` semantics; gate was over-rejecting on paraphrases. Hard gate was fixed in commit 492e268. |
| §2.2 Strategies | Removed Strategy A (Three-Signal Pareto lookup); only Two-Tier static and adaptive remain | The `lookup_three_signal` API path is removed from the pipeline default. Lookup is now strictly two-tier. |
| §2.2 Strategy C → B | Adaptive model is 3-D logistic `σ(γ₁·ω + γ₂·φ_attr + γ₃·φ_pres + β)`, not 1-D sigmoid `L(ω; t, γ)` | v4 described a 1-D sigmoid that the code never implemented; the actual `PerEntryOnlineLearner` has 4 parameters and three features. |
| §2.2.3 | Added explicit fallback hierarchy (per-entry → population → hard fallback 0.85) | Was implicit in v4; the population level (≥ 20 total obs) is now documented. |
| §2.2.5 | AEJ is **zero-LLM** (spaCy + rapidfuzz) | v4 did not describe AEJ at all; docstring + AdaptiveThreshold.md both say "zero-LLM oracle". |
| §2.1 | Added `RawSubGoal` to the sub-goal list | v4 listed only 5 types; the schema has 6. |
| §2.1 | Added spaCy case-sensitivity caveat and its interaction with the new "skip if no bucket" rule | The lowercase-warmup bug that motivated `492e268` is now explicitly described. |
| §2.3 | Adopted 3-D phi from `docs/skyline-retrieval.md` (BLAS ω + scalar φ_attr + string φ_pres) | v4 described typed-phi with per-doc Python loops; the skyline retrieval memo redesigned this to a 581× speedup. |
| Summary table | Two strategies only; added cross-reference to `docs/AdaptiveThreshold.md` | Reflects the API surface after the three-signal removal. |

---

## Key File Index

| Component | File |
|---|---|
| CacheEntry, AttributeBucket, AttrPayload | `attrhc/cache/entry.py` |
| AttrHC (lookup, insert, eviction) | `attrhc/cache/attrhc.py` |
| Three-signal helpers (φ_attr, φ_pres, omega — used by Tier 2 adaptive and dropout) | `attrhc/cache/three_signal.py` |
| Per-entry 3-D logistic learner | `attrhc/cache/online_learner.py` |
| AEJ (zero-LLM correctness oracle) | `attrhc/cache/aej.py` |
| WarmupCalibrator (population-level model) | `attrhc/cache/warmup_calibrator.py` |
| PlanIndex (per-stratum plan lookup) | `attrhc/cache/plan_index.py` |
| Tier-2 adaptive lookup (uses learner) | `attrhc/cache/tier2_lookup.py` |
| Tier-2 v5 lookup (τ(e,q) formula, no learner) | `attrhc/cache/tier2_lookup_v5.py` |
| τ(e,q) computation (explicit conflict + volatility) | `attrhc/cache/tau_v5.py` |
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
| CRAG balanced experiment | `experiments/exp_crag_main.py` |
| MS MARCO balanced experiment | `experiments/exp_msmarco_balanced.py` |

**Removed (no longer in code):** `AttrHC.lookup_three_signal()` method, the
Pareto-only path it implemented, and the `lookup_mode = "three_signal"`
option in `attrhc/rag/pipeline.py`. Tests that referenced these
(`tests/test_attrhc_three_signal.py`, the `three_signal`-specific cases
in `tests/test_three_signal.py`, and the `lookup_three_signal` mocks in
`tests/test_doc_index_cache.py`) have been deleted in the same change.
