# Unified Set-Cover Retrieval Design

**Date:** 2026-05-26  
**Status:** Draft

---

## Motivation

After the doc-index cache refactor, the cache (AttrHC) and the content store (ContentDB) both
ultimately serve document IDs. The cache stores `(query sub-goals → retrieved doc IDs)` pairs;
ContentDB stores the documents themselves. Yet retrieval from each uses a fundamentally different
algorithm:

| Component | Algorithm | Decision type |
|---|---|---|
| ContentDB → SkylineRetriever | Pareto skyline / dense ANN | multi-objective dominance |
| AttrHC cache → lookup() | threshold θ_tau + greedy set-cover | binary coverage |

This asymmetry is a historical artefact, not a principled design choice. Since both components
now serve doc IDs and both can express typed attribute information (Entity / Time / Numeric / Geo /
Semantic), they should use the **same coverage function and the same optimization criterion**.

---

## Goal

Replace the dual retrieval logic with a single **greedy set-cover** over a unified candidate pool
drawn from both ContentDB documents and AttrHC cache entries, using the same typed φ scoring
function for both.

---

## Architecture

### 1. Uniform item representation

Every candidate item exposes the same interface for the coverage function:

```
item = {
    source:     "doc" | "cache",
    doc_ids:    list[str],          # doc for "doc", entry.evidence_ids for "cache"
    entity_embs: list[ndarray],     # from DocEnricher or CacheEntry bucket
    geo_embs:    list[ndarray],
    time_ranges: list[(float,float)],
    numeric_vals: list[float],
    embedding:   ndarray,           # text embedding of full content
}
```

- **"doc" items**: populated by DocEnricher at index time (spaCy NER, no LLM).
- **"cache" items**: populated by `_write_back()` from decomposed sub-goals (already implemented).

Both use the **same typed attribute fields** that `compute_phi()` in `typed_skyline.py` already
knows how to score.

### 2. Unified coverage function

For item `i` and sub-goal `g_j` (type τ):

```
φ(i, g_j) = compute_phi(item_attributes_of_type_τ, g_j)
```

where `compute_phi` applies:

| sub-goal type | metric |
|---|---|
| ENTITY / SEMANTIC | cosine(entity_emb or text_emb, sg_emb) |
| TIME | max Jaccard(item.time_ranges, [g.start, g.end]) |
| NUMERIC | max 1/(1 + |Δ| / scale) over item.numeric_vals |
| GEO | cosine(geo_emb, sg_emb) |

Coverage decision: `covers(i, g_j) = 1 if φ(i, g_j) ≥ θ`.

This is the **same formula for documents and cache entries**. The only difference is where typed
attributes come from — DocEnricher for documents, `_write_back()` for cache entries.

### 3. Greedy set-cover

**Input:** sub-goals G = {g_1, …, g_k}; candidate items C (docs ∪ cache entries).

**Algorithm (greedy, standard ln(k) approximation):**

```
uncovered = G
selected  = []
while uncovered and candidates:
    best = argmax_{i in C} |{g in uncovered : covers(i, g)}|
    selected.append(best)
    uncovered -= {g : covers(best, g)}
    C.remove(best)
```

**Output:** doc IDs = union of `item.doc_ids` for all selected items, truncated to `top_k`.

Note: this is already partially implemented as `greedy_batch_merge()` in `lookup_batch` — that
function needs to be extended to accept document items alongside cache entries.

### 4. New `run()` flow

```
decomp     = decomposer(query)
sg_emb     = encode(decomp.sub_goals)
query_emb  = text_enc.encode(query)

# --- candidate generation ---
doc_cands   = retriever.get_candidates(sub_goals, sg_emb, top_k=20)   # ANN per sub-goal
cache_cands = cache.get_candidates(query_emb, top_k=20)               # ANN on query emb

# --- unified set-cover ---
all_cands   = doc_cands + cache_cands
cov_matrix  = build_coverage_matrix(all_cands, sub_goals)             # [items × sub-goals]
selected    = greedy_set_cover(all_cands, cov_matrix)

# --- extract docs, generate ---
doc_ids  = deduplicate([id for item in selected for id in item.doc_ids])[:top_k]
evidence = [db.get(id) for id in doc_ids if db.get(id)]
answer   = llm.generate(query, evidence)
```

The cache-hit / cache-miss branching in `run()` disappears entirely. Cache entries compete and
cooperate with fresh documents inside the same optimization.

### 5. State reporting

The per-result `state` field becomes:

| outcome | state |
|---|---|
| All selected items are from cache | `"cache_all"` |
| Mix of cache and doc items selected | `"cache_partial"` |
| No cache items selected | `"cache_none"` |

---

## Changes required

| File | Change |
|---|---|
| `attrhc/retrieval/content_db.py` | `Document` already has typed fields; no change needed |
| `attrhc/retrieval/doc_enricher.py` | Already implemented (spaCy); wire into `seed_db_from_examples` |
| `attrhc/retrieval/skyline.py` | Add `get_candidates(sub_goals, sg_emb, top_k)` returning uniform item dicts |
| `attrhc/cache/attrhc.py` | Add `get_candidates(query_emb, top_k)` returning uniform item dicts |
| `attrhc/cache/set_cover.py` | New module: `build_coverage_matrix`, `greedy_set_cover` (extract from `greedy_batch_merge`) |
| `attrhc/rag/pipeline.py` | Replace `_use_cache_docs` branching with unified set-cover call |
| `experiments/common.py` | `seed_db_from_examples` → run DocEnricher on every document |
| `experiments/exp_unified_setcover.py` | New experiment script |

---

## Benchmark suitability analysis

### PopQA ✅ Suitable

**Dataset:** `akariasai/PopQA`, 14,267 single-hop entity questions.  
**Structure:** Each question asks one fact about one entity (director, author, birthplace, …).  
Sub-goals after decomposition will be primarily **EntitySubGoal** (the subject entity) + one
**SemanticSubGoal** (the property being asked).

**Cache reuse potential:**
- 12,244 unique subject entities; 1,492 entities appear in >1 question (3,515 examples, ~25%)
- Same entity → same Wikipedia article → same doc IDs → high probability of full cache hit
- 16 property types: director, author, genre, country, capital, birthplace, etc.

**Corpus:** PopQA has no bundled passages. **Standard corpus is Wikipedia (Dec 2018 dump).**
The metadata field `s_wiki_title` gives the exact Wikipedia article title for each subject entity.

Corpus building strategy (fast path):
1. Collect all unique `s_wiki_title` values (~12K titles)
2. Fetch Wikipedia article text via `wikipedia` Python library or MediaWiki API
3. Chunk into ~200-word passages (sentence-boundary aware)
4. Run DocEnricher on every passage (spaCy, no LLM, ~1ms/passage)
5. Index into ContentDB

Estimated corpus size: ~12K articles × ~10 passages/article = **~120K passages**.

**DocEnricher quality on PopQA:** spaCy entity extraction works well for person/org/place names,
which are exactly the entities PopQA asks about. TIME and NUMERIC attributes will be sparse (most
PopQA questions don't ask about dates or numbers directly), but that is expected given the property
distribution (director, author, genre dominate).

**Verdict:** PopQA is the primary benchmark for validating cache hit rate and quality with the
unified set-cover architecture. The entity-level reuse (~25% of questions share a subject entity)
gives a meaningful signal without being artificially inflated.

---

### Loong ❌ Not suitable (for this experiment)

**Dataset:** Long-context academic paper QA. Requires local `.md` files (not distributed via
HuggingFace). Loader returns `contexts=[]` because the markdown documents cannot be loaded.

**Structural mismatch:** Questions are paper titles; answers are related paper citation titles. This
is a citation recommendation / retrieval task, not a fact-answering RAG task. The decomposer will
not produce meaningful typed sub-goals from a paper title.

**Verdict:** Loong requires a separate corpus-building effort (download and parse GitHub repo) and
is structurally misaligned with entity/time/numeric sub-goal matching. Defer to a separate
experiment focused on long-document retrieval.

---

## Experiment protocol (PopQA)

### Phase 1: Corpus construction

```bash
python -m experiments.build_popqa_corpus \
    --out data/popqa_wiki_corpus \
    --chunk-size 200 \
    --chunk-overlap 50
```

Outputs: `data/popqa_wiki_corpus/passages.jsonl` (doc_id, text, wiki_title).

### Phase 2: Ablation experiment

Three configs (same as exp_cache_modes):

| config | cache_mode | soft_top_k | doc_enricher |
|---|---|---|---|
| `rag_base` | DISABLED | 0 | ✅ |
| `strict_setcover` | ENABLED | 0 | ✅ |
| `soft_setcover` | ENABLED | 3 | ✅ |

```bash
python -m experiments.exp_unified_setcover \
    --dataset popqa \
    --corpus data/popqa_wiki_corpus \
    --limit 500 --warmup 150 \
    --backend openai_compat --model gpt-4.1-mini \
    --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \
    --store-evidence-ids \
    --out results/exp_unified_setcover_popqa
```

**Expected outputs per config:**
- `{config}_per_query.jsonl`: per-question EM, F1, state, latency
- `summary.json`: aggregate EM, F1, hit rates, latency percentiles

**Key metrics to compare:**
1. **EM / F1** — does unified set-cover maintain quality vs. rag_base?
2. **cache_hit_full rate** — is it meaningfully above 0% (target: >10% with warmup=150)?
3. **latency** — does cache hit actually reduce retrieve_ms?
4. **state distribution** — how often are cache and doc items mixed (cache_partial)?

---

## Open questions / future work

1. **θ threshold tuning:** The unified φ threshold θ now controls both doc and cache inclusion.
   Separate thresholds (θ_doc, θ_cache) may be needed if document attributes (extracted by spaCy)
   have different noise levels than cache attributes (extracted from structured sub-goals).

2. **Candidate pool size:** Currently `top_k=20` per source. The coverage matrix is
   `[40 × k_subgoals]` — cheap to compute. If k_subgoals is large (>10), a pre-filter may help.

3. **DocEnricher quality for TIME/NUMERIC:** spaCy date extraction is approximate. For datasets
   with temporal queries (HotpotQA, TimeQA), the LLM-based enrichment path may be needed.

4. **Eviction feedback fix:** Cache entries whose documents are evicted from ContentDB should not
   receive negative feedback (tracked debt from doc-index refactor).
