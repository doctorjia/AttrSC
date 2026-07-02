# AttrSC — Attribute-aware Semantic Cache for RAG

This is the official implementation of the paper *AttrSC: An Attribute-Aware
Semantic Cache for Efficient Retrieval-Augmented Generation*. The codebase
itself is called **AttrSC** (Attribute-aware Semantic Cache) — the paper
title "AttrSC" is the ICDE submission title.

AttrSC is a two-tier semantic cache for RAG:

1. **Tier 1** — a typed hard gate (entity / time / numeric / geo / semantic)
   rejects structurally-incompatible entries before cosine is even computed.
2. **Tier 2** — a soft semantic threshold refines the surviving candidates.
   The production threshold is the closed-form τ(e, q) from v5
   (`attrhc.cache.tau_v5.compute_tau_v5`); a per-entry online logistic
   learner is retained for ablation only.

## Source-of-truth design docs (`docs/`)

These four documents are the canonical spec. Everything else in
`deprecated/docs/` is historical and superseded.

| File | Topic |
|---|---|
| `docs/AttrSC_design_v5.md` | **Main spec.** v5 design, including the closed-form τ(e, q) Tier 2 threshold and the 12-system comparison. |
| `docs/cache_eviction_theory.md` | Lookup-aligned eviction: σ(e) = utility · recency + γ · rarity + δ · priority. Production per-insert path. |
| `docs/retrieval_theory.md` | Typed AND-filter retrieval: BLAS pre-filter → typed AND-filter → cosine re-rank with backfill. Production RAG. |
| `docs/tier1-completeness-and-tier2-derivation.md` | Theoretical supplement (2026-06-11): Tier 1 completeness proof + Tier 2 τ derivation + suggested τ-formula corrections. |

For every code change, update the relevant doc. The version tracker is at
the top of `AttrSC_design_v5.md`; the changelog is at the bottom.

- **Current Version:** 5 (2026-06-10)
- **Previous:** v4-revised (2026-06-05; `lookup_three_signal` removed),
  v4 (Pareto-only lookup), v2 (Skyline cache), P0 (initial)

## Production code (in `attrhc/`)

| Module | Role |
|---|---|
| `attrhc.cache.AttrSC` | Top-level cache. Methods: `insert`, `lookup_two_tier`, `soft_lookup`, `evict`. |
| `attrhc.cache.tau_v5` | Closed-form τ(e, q) — explicit conflict + domain volatility. Production Tier 2 source. |
| `attrhc.cache.tier2_lookup_v5` | `lookup_tier2_v5(cache, sub_goals, query_emb, query, *, tau_base=0.85, alpha=0.07, beta=0.07, gamma=0.0, tau_min=0.75, tau_max=0.97) → Tier2V5Result`. |
| `attrhc.cache.eviction` | `eviction_score(...)` — lookup-aligned per-insert eviction. |
| `attrhc.cache.entry` | `CacheEntry`, `AttributeBucket`, `AttrPayload` schema. |
| `attrhc.retrieval.attr_retriever` | `AttrRetriever` — typed AND-filter + cosine re-rank + backfill. |
| `attrhc.retrieval.attr_index`, `content_db`, `doc_enricher`, `geo_lookup`, `retriever` | Supporting retrieval. |
| `attrhc.decompose.{schema,rule_based,decomposer,prompts}` | Sub-goal decomposition. |
| `attrhc.encoders.*`, `attrhc.llm.*`, `attrhc.metrics.*`, `attrhc.utils.*` | Encoders, LLM clients, metrics, helpers. |
| `attrhc.rag.{pipeline,prompts}` | RAG pipeline orchestration. |
| `attrhc.offline.synthetic_qa` | Synthetic QA warmup data. |
| `attrhc.config` | `CacheConfig`, `EncoderConfig`, `LLMConfig`. |

## Sub-goal schema (`attrhc/decompose/schema.py`)

Six SubGoal dataclasses: `EntitySubGoal` / `TimeSubGoal` / `NumericSubGoal` /
`GeoSubGoal` / `SemanticSubGoal` / `RawSubGoal`. Extracted by
`RuleBasedDecomposer` (`attrhc/decompose/rule_based.py`) via spaCy NER + regex.

**spaCy is case-sensitive** — lowercase warmup text produces empty entity
buckets (root cause of the original hard-gate bug). Keep warmup text in
original casing.

## Datasets

- **CRAG Repeat v2** (`cache/crag_repeat_v2/`): **620-warmup VLDB dataset —
  BUILT 2026-06-15/16** — 5-domain balanced (124 qids × 5 domains, music
  caps). Same 5-file schema, **8,533 total entries** (5,390 calibration_paras
  / 941 calibration_hn / 1,066 test_paraphrase / 936 test_hn / 200
  test_novel). ContentDB from Task 3 archive (50 pages/qid × 620 qids =
  **29,689 unique docs, 1.91 GB pkl**). Yields: paras 86%, hn 75.5%, novel
  100%. LLM: gpt-4.1-mini, ~$0.84 total. Validation:
  `cache/crag_repeat_v2/validation_report.md`. Plan:
  `docs/VLDB_dataset_construction.md`. Build report:
  `docs/experiments/2026-06-15-vldb-data-gen-full-results.md`.

The previous CRAG datasets (200-warmup `crag_balanced/`, 200-warmup v6v2
pilot `crag_balanced_v2/`, MS MARCO balanced, HotpotQA) and their
build / generation scripts were moved to `deprecated/cache/` and
`deprecated/experiments/` on 2026-07-02. Do not use them for new runs.

- **CRAG v7 main hn** (generated on-the-fly from `crag_repeat_v2` warmup
  via `gen_v7_hn.py` + `filter_v7_hn.py`): high-cos hn set (BGE cos > 0.85
  with warmup). Isolates the hard-gate contribution.

## Experiment harness

- `experiments/exp_v7_main.py` — **production entry**. Runs the 12-system
  comparison on the VLDB CRAG Repeat v2 dataset under the v5 AttrRetriever.
  Wired into `scripts/run_vldb_main.sh`.
- `experiments/exp_vldb_*.py` (4 files: `attrsc_ablation`,
  `budget_calibration`, `hard_gate_sweep`, `scale_lookup`) — VLDB-specific
  scripts.
- `experiments/exp_crag_main.py`, `experiments/exp_msmarco_balanced.py`,
  `experiments/exp_crag_ablations.py`, `experiments/common.py`,
  `experiments/gptcache_wrapper.py` — **kept in place** because
  `exp_v7_main.py` (and the A12/A13/A14 ablations) import runner classes /
  helpers from them. `exp_crag_main.py` and `exp_msmarco_balanced.py`
  are no longer standalone entry points; they are utility / runner modules
  for `exp_v7_main.py`.
- `experiments/analyze/` — result-analysis utilities.
- Key flags: `--threshold 0.85`, `--crag-dir`, `--db-cache`, `--out`,
  `--capacity`.
- Runner classes (12 systems): `gptcache_off`, `gptcache_on`, `vcache_static`,
  `vcache_verified`, `attrsc_off`, `attrsc_static`, `attrsc_adaptive`,
  `gencache`, `category_cache`, `context_cache`, `cortex`, `krites`. Most
  live in `experiments/exp_msmarco_balanced.py`; re-imported by
  `exp_v7_main.py`.
- Baseline wrappers (still in `experiments/`): `gptcache_wrapper.py`.
  Graph-RAG adapters (`graphrag_adapter.py`, `hipporag_adapter.py`,
  `lightrag_adapter.py`, `raptor_adapter.py`, `residual_retriever.py`)
  were moved to `deprecated/experiments/` on 2026-07-02; they were only
  used by deprecated experiments.

## API surface

**Production lookup** (closed-form τ, no learner):
- `AttrSC.lookup_two_tier(sub_goals, query_emb, *, cosine_threshold=0.85, test_content_tokens=None, noun_overlap_threshold=0.25, enabled_checks=None) → LookupResult`
- `lookup_tier2_v5(cache, sub_goals, query_emb, query="", *, tau_base=0.85, alpha=0.07, beta=0.07, gamma=0.0, tau_min=0.75, tau_max=0.97, ...) → Tier2V5Result`
- `compute_tau_v5(entry, sub_goals, query, *, tau_base, alpha, beta, gamma, tau_min, tau_max) → (tau, psi_exp, v_e, a_exp, psi_struct)` — the closed-form formula.

**Diagnostic / debug**:
- `AttrSC.soft_lookup(decomp, query_emb, *, top_k=3, min_score=0.15, exclude_ids=None) → list[(CacheEntry, float)]` — soft retrieval for memory-context injection.

**Ablation paths (banner-deprecated, retained for A8/A9/A10)**:
- `lookup_tier2_adaptive(cache, sub_goals, query_emb, learner) → Tier2Result` — per-entry logistic learner. Used when comparing to v5 in `exp_v7_main.py` Path 1 / Path 2 ablations.
- `PerEntryOnlineLearner` / `PerEntryOnlineLearnerV8` — the v4 and v8 learners.
- `WarmupCalibrator` — pre-populates learners from a held-out calibration set.
- `AttributeEnhancedJudge` (in `attrhc.cache.aej` and re-exported by `attrhc.verifier.aej`) — zero-LLM correctness oracle. Used by the v8 path for verification labels.

All deprecated modules emit `DeprecationWarning` on import. The full list is
in `deprecated/DEPRECATED.md` (which also lists the 3 v5-replacement modules
for each).

**Removed (do not reintroduce)**:
- `AttrSC.lookup()` and `AttrSC.lookup_batch()` — deleted in 4d74fe5.
- `AttrSC.lookup_three_signal()` and the `lookup_mode="three_signal"` option — removed in the v4-revised refactor. Tests for these were also deleted.
- `attrhc.retrieval.SkylineRetriever` is still importable (for historical
  experiment scripts under `deprecated/experiments/`) but emits a
  `DeprecationWarning` on import.

## Background experiment pattern

The single source of truth for VLDB reproduction is `scripts/run_vldb_main.sh`.
Override `OUT_DIR`, `CAPACITY`, `TOP_K`, etc. via env vars; see the script
header for the full list.

```bash
# Launch the VLDB CRAG Repeat v2 main run (production numbers)
bash scripts/run_vldb_main.sh

# Launch only the attrsc_adaptive standalone run on VLDB CRAG Repeat v2
nohup python -m experiments.exp_v7_main \
    --warmup-file cache/crag_repeat_v2/warmup_620.jsonl \
    --warmup-paraphrase-file cache/crag_repeat_v2/warmup/calibration_paras.jsonl \
    --warmup-hn-file cache/crag_repeat_v2/warmup/calibration_hn.jsonl \
    --test-paraphrase cache/crag_repeat_v2/test/test_paraphrase.jsonl \
    --test-hn cache/crag_repeat_v2/test/test_hn.jsonl \
    --test-novel cache/crag_repeat_v2/test/test_novel.jsonl \
    --crag-dir cache/crag_repeat_v2 \
    --db-cache cache/crag_repeat_v2/content_db.pkl \
    --warmup-state cache/attrsc_warmup_v5_cap620.pkl \
    --capacity 620 \
    --threshold 0.85 \
    --backend openai_compat --model gpt-4.1-mini \
    --out results/vldb_main \
    --systems attrsc_adaptive \
    > logs/vldb_main_attrsc_adaptive.log 2>&1 &
```

- Check progress: `tail -30 logs/<name>.log` + `ps -p <pid>`.
- Each config writes a `<config>_per_query.jsonl` plus a `summary.json`.
- Per-query rows carry `qid`, `original_qid`, `type`, `hit`, `hit_score`,
  `em`, `f1`, `latency_ms`, `llm_called`, plus token accounting.
- `_CRAG_STRATA` summary in `summary.json` under `by_type` per config.
- Active live reports live in `docs/experiments/` (6 files) and
  `docs/experiments/ablation_reports/` (16 files). Historical reports
  are in `deprecated/docs/experiments/`.

## Deprecation / archival conventions

- Historical design docs, experiment reports, experiment scripts, and
  results are in `deprecated/` (see `deprecated/DEPRECATED.md` for the
  index). Do not add new work to `deprecated/`.
- Code modules that are still imported by historical scripts in
  `deprecated/experiments/` are *not* moved — they stay at their original
  path under `attrhc/` with a `DEPRECATED —` banner docstring and a
  `warnings.warn(DeprecationWarning, stacklevel=2)` call. Each banner
  points to the v5-replacement module.
- The 3-signal Pareto helpers in `attrhc.cache.three_signal` and the
  Pareto-HV skyline in `attrhc.cache.skyline.*` are kept for **bulk
  capacity management only** (v5 §3.2). They are NOT the per-insert path
  (use `attrhc.cache.eviction`) and NOT the per-lookup path (use
  `attrhc.cache.tau_v5` + `attrhc.cache.tier2_lookup_v5`).
