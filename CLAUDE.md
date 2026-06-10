# AttrSC — Attribute-aware Semantic Cache for RAG

This is the official implementation of paper: AttrSC — Attribute-aware Semantic Cache. AttrSC is a two-tier cache that gates dense retrieval with typed sub-goal attributes, then refines with semantic cosine similarity cache lookup. 

## AttrSC Core design (in `attrhc/`)
- Refer to the v4 design doc `/root/AttrHC/docs/AttrHC_design_v4.md` (in `attrhc/docs`) for specified information for each part.
- While update in methods has been confirmed by user, the design doc should be updated correspondingly. A tracker for versions can be set here. Every time the codebase has been updated, the design doc needs to be updated accordingly.
- Current Version: 4 (revised 2026-06-05; lookup_three_signal removed)

## Sub-goal schema (`attrhc/decompose/schema.py`)

`EntitySubGoal` / `TimeSubGoal` / `NumericSubGoal` / `GeoSubGoal` /
`SemanticSubGoal` / `RawSubGoal`. Extracted by `RuleBasedDecomposer`
(`attrhc/decompose/rule_based.py:88`) via spaCy NER + regex. spaCy is
**case-sensitive** — lowercase warmup text produces empty entity buckets
(root cause of the original hard-gate bug).

## Datasets

- **CRAG balanced** (`cache/crag_balanced/`): 200 warmup + 700 test.
  - 3 strata (`_CRAG_STRATA` in `experiments/exp_crag_main.py:88`):
    paraphrase=400 / typed_hard_neg=150 / novel=150.
  - paraphrases have `original_qid` linking back to a warmup qid.
  - hard_negs include `condition_swap` / `comparison_neg` / `false_premise`.
- **MS MARCO balanced**: separate, in `experiments/exp_msmarco_balanced.py`.
  - Same schema: paraphrase / typed_hard_neg / novel

## Experiment harness

- `experiments/exp_crag_main.py` — main entry, 12 configs in one run.
- Key flags: `--warmup-mode [llm|gold]`, `--threshold 0.85`, `--crag-dir`,
  `--db-cache`, `--out`, `--configs`.
- `experiments/exp_msmarco_balanced.py` — MS MARCO variant.
- Runner wrappers: each config (gptcache_on, attrhc_static,
  attrhc_adaptive, …) has a `*Runner` class in `experiments/common.py`.


## API surface

- `AttrHC.lookup_two_tier(sub_goals, query_emb, *, cosine_threshold=0.85) → LookupResult` (production)
- `lookup_tier2_adaptive(cache, sub_goals, query_emb, learner) → Tier2Result` (adaptive path, used when `lookup_mode="adaptive"`)
- `AttrHC.soft_lookup(...)` (tier-2 only, for debugging)
- **Removed**: `lookup()`, `lookup_batch()`, and `lookup_three_signal()` — `lookup()`/`lookup_batch()` deleted in 4d74fe5; `lookup_three_signal` removed in the v4-revised refactor (the pipeline is now strictly two-tier — no Pareto-only path). Tests that referenced these were also deleted; do not reintroduce.

## Background experiment pattern

- Launch: `nohup python -m experiments.exp_crag_main --out results/<name> \
  ... > logs/<name>.log 2>&1 &`
- Check progress: `tail -30 logs/<name>.log` + `ps -p <pid>`.
- Each config writes a `<config>_per_query.jsonl` plus a `summary.json`.
- Per-query rows carry `qid`, `original_qid`, `type`, `hit`, `hit_score`,
  `em`, `f1`, `latency_ms`, `llm_called`, plus token accounting.
- `_CRAG_STRATA` summary in summary.json under `by_type` per config.
