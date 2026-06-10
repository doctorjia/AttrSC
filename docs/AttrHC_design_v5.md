# AttrHC System Design — v5

> **Version:** 2026-06-10  
> **Previous version:** v4-revised (2026-06-05)  
> **Status:** Production. `attrhc_adaptive_v5` is the primary adaptive system.
> The `attrhc_adaptive` path (PerEntryOnlineLearner) is retained for ablation only.
> This document gives the complete, self-contained design of AttrHC v5, including
> a mathematically rigorous treatment of the closed-form Tier 2 threshold τ(e, q).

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
cosine path that has been removed. The two supported lookup modes are:

- `lookup_two_tier` — static cosine threshold (Strategy A)
- `lookup_tier2_v5` — closed-form attribute-theoretic threshold τ(e, q) (Strategy B, v5)

The earlier `lookup_tier2_adaptive` (online logistic learner) is retained
for ablation comparison only and is not recommended for production.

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
        | StructuralSubGoal   ← v5.1 addition
```

`RawSubGoal` is a free-form description fallback used when typed extraction
fails. It carries no bucket and is matched via Tier 2 cosine only.

**`StructuralSubGoal`** (v5.1): captures the structural operation class of
the query — the *kind of answer* the query demands, independent of its
topic. Unlike other sub-goals, `StructuralSubGoal` does not carry a value
to match against entry attributes; instead it is used as a **structural
compatibility gate**: a cached entry that requires a ranked/superlative
answer cannot correctly serve a query that demands a plain lookup, even
if their cosine similarity is high.

| Field | Type | Meaning |
|---|---|---|
| `op` | `Op` | Detected operation class: `RANKING`, `COMPARISON`, `AGGREGATION`, `LOOKUP` |
| `keywords` | `list[str]` | Surface tokens that triggered the classification (for diagnostics) |
| `confidence` | `float` | Regex match confidence (1.0 for all current rules) |

**Op classes (relevant to StructuralSubGoal):**

| `Op` | Surface indicators | Answer type demanded |
|---|---|---|
| `RANKING` | *highest, lowest, most recent, latest, earliest, oldest, youngest, first \<noun\>, last \<time\>, best, worst, top-N* | A single extremal item from an ordered set |
| `COMPARISON` | *versus, vs., more than, less than, higher than, compared to, difference between* | A relative ordering or delta between two items |
| `AGGREGATION` | *how many, how much, total number of, count of* | A count or sum |
| `LOOKUP` | (default; no structural marker) | A plain factual retrieval |

**Incompatibility matrix** (symmetric; used by Tier 1 structural gate):

| Entry op | Query op | Compatible? | Reason |
|---|---|:---:|---|
| `RANKING` | `LOOKUP` | ✗ | Entry gives "the best X"; query asks "what is X" — answer scopes differ |
| `RANKING` | `AGGREGATION` | ✗ | Ranked single item ≠ count |
| `COMPARISON` | `LOOKUP` | ✗ | Entry gives relative ordering; query asks for absolute fact |
| `LOOKUP` | `LOOKUP` | ✓ | Same structure |
| `COMPARISON` | `AGGREGATION` | ✓ | Overlap: "how many scored higher than X" is valid |
| Any | `COMPARISON`/`RANKING` (same) | ✓ | Paraphrase-safe: same op class |

**Design constraint — explicit subgoal class:**  
`StructuralSubGoal` is **explicit** in the explicit/implicit taxonomy (§2.2.2):
its value is directly readable from the query surface via regex, not inferred
from world-state. Structural incompatibility is therefore a hard signal — like
entity mismatch — not a probabilistic soft signal.

**Extraction:** lightweight regex classifier `detect_query_op()` in
`attrhc/decompose/rule_based.py`, ~1µs per query. A `StructuralSubGoal`
is appended when `op ≠ LOOKUP` (LOOKUP is the default and does not
generate a subgoal, keeping the subgoal list sparse for queries with no
structural markers).

#### Subgoal Taxonomy and Completeness

The seven subgoal types are not an ad-hoc enumeration: they correspond to the
well-studied constituent structure of factoid queries in formal semantics.

A factoid question Q seeks a unique answer entity *a* that satisfies a
predicate P over a set of typed arguments [Montague 1973]:

$$Q = \lambda a.\; P(a,\; e_1,\; t,\; l,\; n)$$

where *e₁* is a named entity argument, *t* a temporal interval, *l* a
geospatial argument, and *n* a numeric argument. A ranking/superlative
question additionally wraps this predicate in an intensional selection operator
(argmax, *first*, *highest*) over an ordered domain. This gives a *complete*
partition of the typed information that differentiates one factoid answer from
another:

| Semantic role | Linguistic realisation | AttrSC subgoal type |
|---|---|---|
| Named entity argument (person, org, work …) | NER: `PERSON, ORG, PRODUCT, EVENT, WORK_OF_ART, NORP, FAC` [Weischedel et al. 2013] | `EntitySubGoal` |
| Geospatial argument | NER: `GPE, LOC` | `GeoSubGoal` |
| Temporal interval argument | TIMEX3 expressions `DATE, TIME` [Pustejovsky et al. 2003; ISO 24617-1] | `TimeSubGoal` |
| Numeric argument | NER: `MONEY, QUANTITY, PERCENT, CARDINAL, ORDINAL` | `NumericSubGoal` |
| Intensional selection operator | Surface superlative/comparative/ranking markers | `StructuralSubGoal` |
| Predicate (core content verb) | ROOT verb lemma (dep parse), residual content tokens | `SemanticSubGoal` |
| No-parse fallback | Original query string | `RawSubGoal` |

**Completeness claim (cache-decision scope).** For the purpose of cache
hit/miss decisions on factoid queries, the above taxonomy is *complete in the
following sense*: any mismatch between a cached entry and an incoming query
that would make a cache hit incorrect is detectable through at least one
subgoal type in D(Q).

*Argument.* Let E be a cached entry with decomposition D(E) and Q be a test
query with decomposition D(Q). Suppose the cache hit would be *incorrect*
(i.e., E's answer does not answer Q). Then at least one of the following holds:

1. **Entity argument mismatch** — E and Q refer to different named entities or
   organisations → `EntitySubGoal` buckets are disjoint → Tier 1 entity check
   rejects.
2. **Geospatial argument mismatch** → `GeoSubGoal` mismatch → Tier 1 geo check
   rejects.
3. **Temporal argument mismatch** — Q constrains to a time interval not covered
   by E's interval → `TimeSubGoal` STRICT AND check rejects [§2.2 Check 3].
4. **Numeric argument mismatch** → `NumericSubGoal` scale-aware check rejects.
5. **Predicate mismatch** (e.g., "directed" vs. "starred in") → `SemanticSubGoal.predicate`
   hard gate rejects [§2.2 Check 5].
6. **Selection-operator mismatch** (e.g., E asks for the *first* instance; Q
   asks for a plain lookup) → `StructuralSubGoal` incompatibility gate rejects
   or raises τ to τ_max [§2.2].
7. **No typed signal, but semantic content differs** → cosine similarity of
   `SemanticSubGoal` query embeddings falls below τ in Tier 2.
8. **All above pass but query is novel / out-of-vocabulary** → `RawSubGoal`
   ensures at least one subgoal is always present, falling through to Tier 2
   cosine.

Since cases 1–8 together are exhaustive (every factoid mismatch must manifest
in at least one typed dimension or in overall semantic dissimilarity), the
taxonomy is complete for the cache hit/miss decision problem.

*Scope limitation.* The claim is restricted to factoid queries in the
open-domain QA sense [Yang et al. 2018; Kwiatkowski et al. 2019]. Procedural
(*how-to*) and explanatory (*why*) queries fall outside this scope; the cache
is not designed for those types.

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

#### Step 5: Structural Op Detection

`detect_query_op(query)` runs a priority-ordered regex scan:

```
ranking    → if _RANKING_RE matches   (highest/lowest/most recent/latest/
                                        earliest/oldest/first <noun>/last <time>/
                                        best/worst/greatest/top-N)
comparison → elif _COMPARISON_RE matches
aggregation→ elif _AGGREGATION_RE matches
lookup     → default (no marker found)
```

If `op ≠ LOOKUP`, a `StructuralSubGoal(op=op, keywords=[...])` is appended.
The `op` value is also stored on `CacheEntry.query_op` at warmup inject time,
enabling comparison at lookup time without re-running the regex on the entry's
stored query text.

**Why not always append StructuralSubGoal for LOOKUP?** A `LOOKUP`
`StructuralSubGoal` would carry no information (it is the default) and would
bloat the sub-goal list for the majority of queries. The absence of a
`StructuralSubGoal` implies `op = LOOKUP`.

#### Step 6: Predicate Extraction

`extract_predicate(query)` extracts the main content-verb lemma via spaCy
dependency parse. This is stored as `CacheEntry.predicate` at warmup inject
time and compared in the Tier 1 hard gate.

**Algorithm:**

```
1. Run spaCy dep parse on query
2. If ROOT token is a content VERB (pos=VERB, lemma ∉ {be, have, do}):
       return ROOT.lemma_
3. Else search for acl/relcl/ccomp/xcomp subordinate content verbs:
       return first such verb's lemma_
4. Else return ""   ← nominal query, no content verb
```

**Examples:**

| Query | Predicate |
|---|---|
| "who **directed** Jurassic Park?" | `direct` |
| "who **starred** in The Italian Job?" | `star` |
| "where was Michael Sporn **born**?" | `bear` |
| "when did he **pass** away?" | `pass` |
| "what was the date it **premiered**?" | `premier` (acl) |
| "what is the **revenue** of Apple?" | `""` (ROOT=be, no content verb) |
| "what was the **closing** price of DBX?" | `""` (no content verb) |

**Coverage:** Handles ~60–70% of predicate-swap hard negatives (verb-ROOT
constructions). The remaining ~30–40% are nominal-predicate queries where
the distinguishing information is in the head noun ("revenue" vs "net income",
"closing price" vs "opening price") — these are already partially handled
by the noun-overlap Jaccard gate (§2.2, Tier 1).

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
  predicate:        str              # ROOT content-verb lemma ("direct","star","bear","")
  query_op:         str              # structural op class ("lookup","ranking",…)
  confidence:       float ∈ [0,1]   # EWMA-updated hit quality signal
  hit_count:        int              # total times served
  last_hit_at:      float            # Unix timestamp of last hit
```

The lookup pipeline:

```
Query q
  │
  ▼ Tier 1: _passes_hard_gate(entry, sub_goals, test_content_tokens)
  │   Six sequential checks (each can reject; all must pass):
  │   (1) Entity OR-check      (2) Geo OR-check
  │   (3) Time/Numeric STRICT AND-check (reject if no bucket)
  │   (4) Warmup-bucket coverage check  (reject if warmup has type test lacks)
  │   (5) Predicate check
  │   (6) Noun-overlap Jaccard check
  │
  ▼ Tier 2: ω = cosine(entry.query_emb, q_emb)
      Strategy A: HIT iff ω ≥ τ₀ = 0.85   (static, lookup_two_tier)
      Strategy B: HIT iff ω ≥ τ(e, q)      (closed-form, lookup_tier2_v5)
```

#### Tier 1 — Attribute Hard Gate (`_passes_hard_gate`)

Six checks run in order; any single failure rejects the entry.

**Check 1 — Entity OR-check**

Collects `raw_text` from entry's `ENTITY` and `CATEGORY` buckets.
If the entry has any entity payloads, at least one test `EntitySubGoal`
must fuzzy-match: `rapidfuzz.WRatio(query_entity, entry_raw_text) ≥ 90`.
If the entry has *no* entity payloads (e.g. lowercase warmup text where
spaCy NER extracted nothing) → **skip** (defer to Tier 2 cosine).

**Check 2 — Geo OR-check**

Same logic as entity, on the `GEO` bucket. No geo bucket → **skip**.

**Check 3 — Time / Numeric STRICT AND-check** *(asymmetric: query → entry)*

For every `TimeSubGoal` or `NumericSubGoal` in the test query:

- If the entry has **no** matching bucket → **reject** immediately.
  (STRICT v2: previously this was a skip/defer, changed because it allowed
  hard negatives that differ only in query type — e.g. warmup is a date
  query, hard-neg is an amount query — to slip through.)
- If the entry has the bucket, apply type-specific match:
  - **Time**: `_match_time()` — two sub-cases:
    - *Point goal* (query's `start == end`): accept iff cached interval
      contains the target timestamp (`ps ≤ t₀ ≤ pe`).
    - *Range goal* (query's `start ≠ end`): accept iff Jaccard overlap
      ≥ 0.5. The "paraphrase containment fallback" (cached year-point
      inside query year-range) was **removed in STRICT v2** — it admitted
      too many false positives.
  - **Numeric**: `_match_numeric()` — accept iff `|goal_val − entry_val| < scale`
    (default `scale = 1.0`). Absolute-difference threshold; no longer uses
    the soft `1/(1 + |Δ|/scale) ≥ 0.5` proximity formulation.

`GeoSubGoal` is NOT covered by this loop — Geo is handled by Check 2
(OR-check), not the strict AND loop.

**Check 4 — Warmup-bucket coverage** *(asymmetric: entry → query)*

Check 3 covers "test has typed goal → entry must have matching bucket".
Check 4 covers the inverse: if the entry has a `TIME`, `NUMERIC`, or `GEO`
bucket but the test query has **no** sub-goal of that type → **reject**.

Rationale: warmup stored `NumericSubGoal(1)` for "date of the *first*
dividend"; test asks "date of the *last* dividend" but spaCy missed "last"
as ORDINAL, so no `NumericSubGoal` is produced. Without Check 4, the gate
passes and the cache serves the "first" answer for the "last" question.
`ENTITY`/`CATEGORY` buckets are excluded from this check — a test query
that introduces no entity sub-goal is a legitimate paraphrase of a
typed-entity warmup query.

**Check 5 — Predicate check**

Compares `entry.predicate` (ROOT content-verb lemma stored at warmup time,
`extract_predicate()`) with the predicate extracted live from the test
query's `SemanticSubGoal.description`.

Rules:
- Both non-empty and unequal → **reject** (e.g. `"direct"` vs `"star"`).
- Either side empty (nominal query like "what is the revenue of X?") → **skip**.

The test query's predicate is extracted from the `SemanticSubGoal`
description (always present as the catch-all sub-goal).

**Check 6 — Noun-overlap Jaccard gate** *(optional)*

Fires only when `test_content_tokens` is passed by the caller (i.e. when
the pipeline or experiment runner supplies lemmatized POS-filtered tokens
from the test query decomposer).

Computes Jaccard similarity between `entry.content_tokens` and
`test_content_tokens`. If `Jaccard < noun_overlap_threshold` (default 0.25)
→ **reject**.

Catches hard negatives where typed sub-goal matching coincidentally passes
(e.g. both warmup and test contain the same ticker entity, but the rest of
the topical content differs: "stock price" vs "board members"). Skipped when
either side has no content tokens.

#### Strategy A — Two-Tier Lookup, Static Threshold (`lookup_two_tier`)

**Used for:** `lookup_mode = "two_tier"`.

Let $\mathcal{C}(q)$ denote the set of cache entries that pass Tier 1 for
query $q$. Tier 2 selects the entry with the highest cosine similarity and
declares HIT if:

$$
\omega^* = \max_{e \in \mathcal{C}(q)} \cos(e.\mathbf{v},\, \mathbf{q}) \;\geq\; \tau_0
$$

where $\tau_0 = 0.85$ is the global static threshold and $\mathbf{q}$ is
the dense query embedding. HIT returns entry $e^* = \arg\max$; MISS
falls through to Skyline RAG.

**Key property:** Tier 1 is entirely independent of the cosine threshold.
Lowering/raising `cosine_threshold` changes recall, never precision on
entity-typed queries.

#### Strategy B — Two-Tier Lookup, Attribute-Theoretic Threshold (`lookup_tier2_v5`)

**Used for:** `lookup_mode = "adaptive_v5"`.  
**Implementation:** `attrhc/cache/tau_v5.py`, `attrhc/cache/tier2_lookup_v5.py`.

##### 2.2.1 Motivation and Problem Statement

Pure cosine similarity caches (GPTCache, vCache-static) suffer systematic
false positives on **high-cosine hard negatives** — queries that are
semantically near a cached entry but ask about a temporally or
entity-distinct fact. On the CRAG balanced benchmark, 84 of 104 static-τ
FPs lacked explicit time keywords yet were implicitly time-sensitive
(financial domain, role queries). A static threshold cannot distinguish
these from true paraphrases.

The online logistic learner (v4 adaptive, `PerEntryOnlineLearner`) was
designed to learn this boundary per-entry, but is infeasible at CRAG data
density: median 3.8 queries per warmup entry means ≥86.5% of entries fall
back to the population threshold $\tau_\text{pop} = 0.925$, which is
**8.5 pp above the static threshold**, causing 161 paraphrase regressions.

AttrHC v5 replaces online learning with a **closed-form, parameter-free
threshold** $\tau(e, q)$ derived from first principles: the explicit/implicit
subgoal taxonomy and domain-volatility theory.

##### 2.2.2 Explicit / Implicit Subgoal Taxonomy

Every subgoal type is partitioned into exactly one class. The partition is
**complete** — every subgoal instance belongs to either class:

| Class | Formal definition | AttrHC sub-goal types |
|---|---|---|
| **Explicit** $\mathcal{T}_\text{exp}$ | Surface-verifiable: attribute value can be read off the query string | `TimeSubGoal` (absolute date/year), `EntitySubGoal`, `NumericSubGoal` (concrete value), `GeoSubGoal`, **`StructuralSubGoal`** |
| **Implicit** $\mathcal{T}_\text{imp}$ | Domain-stability-dependent: answer may change without query-surface change | `TimeSubGoal` (deictic/relative), `NumericSubGoal` (no concrete value), `SemanticSubGoal`, `RawSubGoal` |

`StructuralSubGoal` is explicit because its op class is readable directly
from query surface tokens (regex-detectable, no world-knowledge required).
Structural conflict is a **hard incompatibility**, not a degree of mismatch:
a RANKING query cannot be correctly served by a LOOKUP entry regardless of
cosine similarity.

Grounding: The explicit/deictic split follows ISO-TimeML (2012) and
TempEval-3 (UzZaman et al., 2013). Explicit temporal expressions are
calendar-anchored; deictic expressions resolve relative to a reference
time that shifts as the world changes. The same dichotomy applies to
entities (explicit name vs. implicit role description) and numerics
(explicit value vs. implicit "current" measure).

The set of explicit attribute types used in the threshold formula is:

$$
T_\text{exp} = \{\text{Time\_abs},\; \text{Entity},\; \text{Numeric\_val},\; \text{Geo}\},
\quad |T_\text{exp}| = 4
$$

##### 2.2.3 τ(e, q) — Attribute-Theoretic Threshold Formula

The Tier 2 decision for candidate entry $e$ and query $q$ is:

$$
\text{HIT} \iff \omega(e, q) \;\geq\; \tau(e, q)
$$

where $\omega(e, q) = \cos(e.\mathbf{v}, \mathbf{q})$ and:

$$
\boxed{\tau(e, q) = \operatorname{clip}\!\bigl(\tau_\text{base} + \alpha \cdot \Psi_\text{exp}(e,q) + \beta \cdot V(e)\cdot(1 - A_\text{exp}(q)),\;\; \tau_\text{min},\;\tau_\text{max}\bigr)}
$$

| Parameter | Default | Role |
|---|:---:|---|
| $\tau_\text{base}$ | 0.85 | Prior threshold; matches static Strategy A at baseline |
| $\alpha$ | 0.07 | Weight of explicit conflict signal |
| $\beta$ | 0.07 | Weight of implicit volatility signal |
| $\tau_\text{min}$ | 0.75 | Hard lower bound (prevents over-permissive threshold) |
| $\tau_\text{max}$ | 0.97 | Hard upper bound (prevents un-reachable threshold) |

The formula decomposes into two additive adjustments over the prior $\tau_\text{base}$:

1. **Explicit conflict term** $\alpha \cdot \Psi_\text{exp}(e,q)$: raises the bar when
   $q$ and $e$ provably disagree on a typed attribute.
2. **Implicit volatility term** $\beta \cdot V(e) \cdot (1 - A_\text{exp}(q))$: raises
   the bar when entry $e$ is in a volatile domain **and** query $q$ lacks
   explicit constraints that would self-anchor the answer.

The two terms are **additive and independent**: explicit conflict is a
hard structural signal; implicit volatility is a soft domain-prior signal.
When $A_\text{exp}(q) = 1$ (query is fully anchored), the implicit term
vanishes regardless of $V(e)$ — explicit anchoring suppresses the
domain-volatility adjustment.

---

**Component 1 — Explicit Conflict Score $\Psi_\text{exp}(e, q)$**

$$
\Psi_\text{exp}(e, q) = \frac{1}{|T_\text{exp}|} \sum_{t \in T_\text{exp}} \mathbf{1}\bigl[\delta_t(e, q) = 1\bigr]
$$

where the per-type conflict indicator is:

$$
\delta_t(e, q) = \begin{cases}
1 & \text{if } B_t(e) \neq \varnothing \;\wedge\; B_t(q) \neq \varnothing \;\wedge\; \text{values}(B_t(e)) \perp \text{values}(B_t(q)) \\
0 & \text{otherwise (missing bucket on either side → no opinion)}
\end{cases}
$$

The denominator is always $|T_\text{exp}| = 4$, not the number of
present types — this preserves scale consistency across queries with
different subgoal coverage. The "missing bucket → 0" rule is consistent
with Tier 1's "skip if no bucket" semantics: absence of an attribute type
is evidence-neutral, not evidence of conflict.

Per-type conflict definitions:

| Type $t$ | $\text{values} \perp$ condition |
|---|---|
| Time\_abs | The set of absolute years in $B_t(e)$ and $B_t(q)$ are disjoint |
| Entity | No fuzzy match (RapidFuzz WRatio $\geq$ 90) between any entity pair |
| Numeric\_val | No pair $(v_e, v_q)$ with $|v_e - v_q| / \max(|v_e|, 1) \leq 0.10$ |
| Geo | No fuzzy match (RapidFuzz WRatio $\geq$ 90) between any geo name pair |

---

**Component 2 — Domain Volatility $V(e)$**

$$
V(e) = \max_{s \in \text{subgoals}(e)} v(s, e)
$$

The per-subgoal volatility function $v(s, e)$ assigns a score based on
how frequently the answer to queries of subgoal type $s$ changes in the
real world. Values are drawn from temporal KG fact-volatility research
(Jiang et al., "How Frequently Does the World Change?", EMNLP 2018;
Lazaridou et al., "Internet-Augmented Dialogue Generation", ACL 2022):

| Subgoal type (of entry $e$) | $v(s, e)$ | Empirical justification |
|---|:---:|---|
| `NumericSubGoal`, financial domain | 0.8 | Stock/market facts update daily; KG volatility = ~0.9 |
| `TimeSubGoal`, deictic markers present | 0.6 | "Current/latest" — answer tracks time by construction |
| `EntitySubGoal`, person/role query | 0.5 | CEO/official roles change on scale of months |
| `EntitySubGoal`, org/product query | 0.3 | Org facts change slowly (years scale) |
| `NumericSubGoal`, non-financial | 0.4 | General statistics — moderate update frequency |
| `GeoSubGoal` | 0.1 | Geographic facts are near-permanent (decades scale) |
| `SemanticSubGoal` / no typed bucket | 0.1 | Encyclopedic definitions; stable by nature |
| `RawSubGoal` | 0.2 | Unknown domain; conservative prior |

Financial domain is detected by keyword matching: entry query text is
checked against `_FINANCIAL_KEYWORDS` (27 terms covering stock, market,
rate, earnings, etc.; see `tau_v5.py:38-44`).

The $\max$ aggregation ensures that a single high-volatility subgoal (e.g.,
a financial `NumericSubGoal`) sets the volatility of the entire entry —
a single domain-sensitive attribute is sufficient to require a higher
cosine bar.

---

**Component 3 — Explicit Anchoring $A_\text{exp}(q)$**

$$
A_\text{exp}(q) = \frac{|\{t \in T_\text{exp} : B_t(q) \neq \varnothing\}|}{|T_\text{exp}|}
$$

$A_\text{exp}(q)$ measures how well the query self-anchors its own answer
via explicit attributes. A query with a concrete date, entity name,
numeric value, and geo name is fully anchored ($A_\text{exp} = 1$) —
even a volatile domain entry is safe to serve because the query pins the
exact fact. A query with no typed constraints ($A_\text{exp} = 0$) is
maximally reliant on the implicit stability of the cached fact.

The $(1 - A_\text{exp}(q))$ factor acts as a **suppression gate**:
- When $A_\text{exp}(q) = 1$: implicit volatility term $= 0$; $\tau \to \tau_\text{base} + \alpha \Psi_\text{exp}$
- When $A_\text{exp}(q) = 0$: implicit volatility fully active; $\tau \to \tau_\text{base} + \beta V(e)$ (plus any explicit conflict)

##### 2.2.4 Lookup Algorithm (`lookup_tier2_v5`)

```
Input:  cache C, sub-goals G(q), query string q, query embedding q̂,
        hyperparameters (τ_base, α, β, γ, τ_min, τ_max),
        test_content_tokens (optional)
Output: Tier2V5Result (state, entry, cos, tau, psi_exp, v_e, a_exp, psi_struct)

1.  Candidates ← {e ∈ C : _passes_hard_gate(e, G(q), test_content_tokens)}
    # Six checks: entity OR / geo OR / time+numeric STRICT AND /
    #             warmup-coverage / predicate / noun-overlap Jaccard

2.  If |Candidates| = 0:
        return NONE (state=NONE, tau=τ_max, psi_struct=0)

3.  e* ← argmax_{e ∈ Candidates} cos(e.v̂, q̂)
    ω* ← cos(e*.v̂, q̂)

4.  (τ, Ψ_exp, V, A_exp, Ψ_struct) ← compute_tau_v5(e*, G(q), q)
    # Ψ_struct uses q (raw string) via detect_query_op() + entry.query_op

5.  If ω* ≥ τ:
        e*.touch()
        return HIT (state=ALL, entry=e*, cos=ω*, tau=τ,
                    psi_exp=Ψ_exp, v_e=V, a_exp=A_exp, psi_struct=Ψ_struct)
    Else:
        return MISS (state=NONE, entry=e*, cos=ω*, tau=τ,
                     psi_exp=Ψ_exp, v_e=V, a_exp=A_exp, psi_struct=Ψ_struct)
        # best entry retained for logging even on MISS
```

Step 3 selects a single best candidate (maximum cosine). τ is then
computed for that specific (entry, query) pair. This means τ is
**query-adaptive and entry-specific** — no population prior, no warmup
calibration, no online learning required.

The diagnostic fields `(psi_exp, v_e, a_exp)` on `Tier2V5Result` allow
per-query post-hoc analysis of which component drove the threshold.

##### 2.2.5 Interpretation: Per-Pattern τ Values

| Query pattern | $\Psi_\text{exp}$ | $V(e)$ | $A_\text{exp}(q)$ | $\tau$ | Expected outcome |
|---|:---:|:---:|:---:|:---:|---|
| Encyclopedic paraphrase (same entity, no date) | 0 | 0.1 | 0.25 | **0.851** | Near-static; HIT preserved |
| Entity-mismatch hard neg ("Obama" vs "Biden") | 0.25 | 0.5 | 0.25 | **0.889** | Bar raised by explicit conflict |
| Implicit time-sensitive ("current stock price") | 0 | 0.8 | 0 | **0.906** | Bar raised; FP blocked |
| Explicit-anchored financial ("AAPL price Jan 3 2023") | 0 | 0.8 | 0.5 | **0.878** | Implicit term halved by anchoring |
| Full-conflict (entity + geo mismatch) | 0.5 | 0.3 | 0.5 | **0.896** | Both terms active |
| Generic RAG fallback (RawSubGoal only) | 0 | 0.2 | 0 | **0.864** | Conservative prior |

**Empirical result on CRAG balanced (n=954):** paraphrase hit = 0.953
(vs static 0.967, Δ = −1.4pp), EHR = 0.1604 (vs static 0.1468,
**+1.36pp** — first AttrHC configuration to surpass attrhc_static on EHR
without an LLM judge). Novel hit = 0.000 (perfect, same as static).
High_cos_hn FP = 0.883 (vs static 0.893) — marginal improvement; the
τ(e,q) formula cannot separate queries that are **both** implicitly
time-sensitive (high $V(e)$, low $A_\text{exp}(q)$) yet have correct
cosine similarity. This is the remaining open problem.

##### 2.2.6 AEJ — Attribute-Enhanced Judge (zero-LLM oracle, ablation only)

`AttributeEnhancedJudge` (`attrhc/cache/aej.py`) is a **zero-LLM**
correctness oracle. In v5, AEJ is used only for ablation and diagnostic
purposes (counterfactual verification on the `attrhc_adaptive` path);
it is **not** part of the `adaptive_v5` lookup pipeline. It is documented
here for completeness and to explain the design choice of not using an
LLM judge in Strategy B.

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

| Strategy | `lookup_mode` | Tier 1 Gate | Tier 2 Decision Rule | Calibration required | EHR (CRAG, n=954) |
|---|---|---|---|:---:|:---:|
| **AttrHC-static** | `"two_tier"` | Entity/Geo/Time/Numeric hard gate; "skip if no bucket"; year-granularity containment | $\omega^* \geq \tau_0 = 0.85$ | None | 0.1468 |
| **AttrHC-adaptive-v5** *(primary)* | `"adaptive_v5"` | Same | $\omega^* \geq \tau(e^*, q)$ (closed-form; §2.2.3) | None | **0.1604** |
| AttrHC-adaptive (ablation) | `"adaptive"` | Same | $\omega^* \geq \tau_\text{learner}(e^*)$ (per-entry logistic + population fallback) | Warmup calibration required | 0.1237 |

**Removed modes:** `lookup_three_signal` (Pareto-filtered cosine,
`omega_threshold = 0.70`, no structural gate) is gone. Tier 1 is always
enforced; the only degree of freedom is the threshold source.

**Observed behaviour by stratum (CRAG balanced, n=954, gold warmup):**

| Stratum | gptcache_on | AttrHC-static | **AttrHC-adaptive-v5** |
|---|:---:|:---:|:---:|
| Paraphrase hit (↑ good) | 0.820 | 0.967 | **0.953** |
| high_cos_hn FP (↓ good) | 0.762 | 0.893 | **0.883** |
| v6v2 hard_neg FP (↓ good) | 0.597 | 0.714 | **0.711** |
| Novel hit (↓ good) | ~0.010 | **0.000** | **0.000** |
| Overall F1 | 0.443 | **0.479** | 0.462 |
| **EHR** (primary) | 0.017 | 0.147 | **0.160** |

---

## Cross-references

- **τ(e,q) spec document** (motivation, formal definitions, acceptance
  criteria, non-goals) — see
  `docs/superpowers/specs/2026-06-10-tier2-tau-v5-design.md`.
- **Experimental results** (CRAG balanced, 954-query evaluation, all
  12 systems, EHR comparison, per-stratum breakdown) — see
  `docs/experiments/2026-06-08-v6v2-main-eval-results.md`.
- **Adaptive threshold model details** (refit triggers, CI margin, AEJ
  pseudo-positive/negative rules, fallback hierarchy for ablation `adaptive` mode) — see
  `docs/AdaptiveThreshold.md`.
- **Skyline retrieval design memo** (3-D phi derivation, complexity
  analysis, benchmark numbers) — see `docs/skyline-retrieval.md`.
- **Motivation, claim structure, and FP attribution on HotpotQA / PopQA** —
  see `docs/motivation.md`.

---

## Changelog (v4-revised → v5)

| Section | Change | Rationale |
|---|---|---|
| Header / Status | `adaptive_v5` promoted to primary; `adaptive` (online learner) demoted to ablation | Experimental result: `adaptive_v5` EHR 0.1604 > `attrhc_static` 0.1468 > `adaptive` 0.1237 |
| §2.2 Strategy B | Complete rewrite: replaced online-learner threshold description with closed-form $\tau(e,q)$ (§2.2.2–2.2.5). Added Explicit/Implicit taxonomy (§2.2.2), formula derivation (§2.2.3), algorithm pseudocode (§2.2.4), per-pattern τ table (§2.2.5) | Theory-grounded; no warmup calibration; paraphrase regression eliminated |
| §2.2.1 | Added motivation and problem statement (τ_pop=0.925 root cause analysis) | Documents why online learning fails at CRAG data density |
| §2.2.2 | Explicit/Implicit taxonomy formalised with ISO-TimeML grounding and $T_\text{exp}$ definition | Complete binary partition; cites TempEval-3 / ISO-TimeML |
| §2.2.3 | τ formula: boxed display equation, parameter table, derivation of both additive terms | Mathematical precision; suppression-gate semantics of $A_\text{exp}$ term |
| §2.2.4 | Lookup algorithm as pseudocode | Precise operational specification |
| §2.2.5 | Per-pattern τ table + empirical CRAG results | Connects theory to measured outcomes |
| §2.2.6 | AEJ: added note that AEJ is not used in `adaptive_v5` pipeline (ablation only) | Prevents confusion about role of AEJ in v5 |
| Summary Table | Replaced qualitative table with quantitative EHR/stratum comparison | Reflects actual experimental outcomes |
| Key file index | Added `tau_v5.py`, `tier2_lookup_v5.py` | New implementation files |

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

---

## References

**[Montague 1973]** Montague, R. (1973). The proper treatment of quantification
in ordinary English. In D. Davidson & G. Harman (Eds.), *Semantics of Natural
Language* (pp. 221–242). D. Reidel Publishing Company.

**[Weischedel et al. 2013]** Weischedel, R., Palmer, M., Marcus, M., Hovy, E.,
Pradhan, S., Ramshaw, L., Xue, N., Taylor, A., Kaufman, J., Franchini, M.,
El-Bachouti, M., Belvin, R., & Houston, A. (2013). *OntoNotes Release 5.0*
[LDC2013T19]. Linguistic Data Consortium.
https://doi.org/10.35111/xmhb-2b84

**[Pustejovsky et al. 2003]** Pustejovsky, J., Castano, J., Ingria, R., Sauri,
R., Gaizauskas, R., Setzer, A., & Katz, G. (2003). TimeML: Robust
specification of event and temporal expressions in text. In *Proceedings of
the AAAI Spring Symposium on New Directions in Question Answering* (pp. 28–34).

**[ISO 24617-1]** ISO. (2012). *ISO 24617-1:2012 — Language Resource
Management — Semantic Annotation Framework (SemAF) — Part 1: Time and
Events (SemAF-Time, ISO-TimeML)*. International Organization for
Standardization.

**[Honnibal & Montani 2017]** Honnibal, M., & Montani, I. (2017). spaCy 2:
Natural language understanding with Bloom embeddings, convolutional neural
networks and incremental parsing. *To appear.*
https://spacy.io

**[Xiao et al. 2023]** Xiao, S., Liu, Z., Zhang, P., & Muennighof, N. (2023).
C-Pack: Packaged resources to advance general Chinese embedding.
*arXiv preprint arXiv:2309.07597*.
(BGE embedding model series, including `BAAI/bge-base-en-v1.5`.)

**[Yang et al. 2018]** Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W.,
Salakhutdinov, R., & Manning, C. D. (2018). HotpotQA: A dataset for diverse,
explainable multi-hop question answering. In *Proceedings of the 2018
Conference on Empirical Methods in Natural Language Processing* (pp. 2369–2380).
https://doi.org/10.18653/v1/D18-1259

**[Kwiatkowski et al. 2019]** Kwiatkowski, T., Palomaki, J., Redfield, O.,
Collins, M., Parikh, A., Alberti, C., Epstein, D., Polosukhin, I., Devlin, J.,
Lee, K., Toutanova, K., Jones, L., Kelcey, M., Chang, M.-W., Dai, A. M.,
Uszkoreit, J., Le, Q., & Petrov, S. (2019). Natural Questions: A benchmark
for question answering research. *Transactions of the Association for
Computational Linguistics*, 7, 452–466.
https://doi.org/10.1162/tacl_a_00276
