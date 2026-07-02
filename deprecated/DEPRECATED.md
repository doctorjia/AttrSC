# Deprecated AttrSC assets

This directory collects every AttrSC design, code, and result artefact that
is **not** part of the current canonical design. It exists so that:

1. A new reader can find the *single source of truth* by ignoring
   `deprecated/` and reading only `docs/`.
2. Historical experiments and pre-v5 designs remain accessible (with
   `git log --follow` history preserved) for reproducibility and
   comparison.

## Source of truth (kept in `docs/` and `attrhc/`)

These four markdown documents define the current AttrHC design. Everything
in `deprecated/` is an alternative design or earlier iteration that has
been superseded.

| File | Role |
|---|---|
| `docs/AttrHC_design_v5.md` | Canonical design spec (v5). Two-tier lookup with closed-form τ(e, q). |
| `docs/cache_eviction_theory.md` | Lookup-aligned eviction: σ(e) = utility·recency + γ·rarity + δ·priority. |
| `docs/retrieval_theory.md` | Typed AND-filter retrieval: BLAS pre-filter → typed AND-filter → cosine re-rank with backfill. |
| `docs/tier1-completeness-and-tier2-derivation.md` | Theoretical supplement (2026-06-11): tier-1 completeness proof and tier-2 τ derivation. |

Canonical production code lives in `attrhc/`:

- `attrhc/cache/attrhc.py` — `AttrHC` orchestrator
- `attrhc/cache/entry.py` — `CacheEntry` schema
- `attrhc/cache/tau_v5.py` — closed-form τ(e, q) threshold
- `attrhc/cache/tier2_lookup_v5.py` — `lookup_tier2_v5` (production lookup)
- `attrhc/cache/eviction.py` — lookup-aligned eviction
- `attrhc/retrieval/attr_retriever.py` — typed AND-filter retriever
- `attrhc/retrieval/attr_index.py`, `attrhc/retrieval/content_db.py` — typed index + content DB
- `attrhc/retrieval/retriever.py`, `attrhc/retrieval/doc_enricher.py`, `attrhc/retrieval/geo_lookup.py` — supporting retrievers
- `attrhc/decompose/{schema,rule_based,decomposer,prompts}.py` — sub-goal decomposition
- `attrhc/encoders/*.py`, `attrhc/llm/*.py`, `attrhc/metrics/*.py`, `attrhc/utils/*.py` — encoders, LLM clients, metrics
- `attrhc/rag/pipeline.py`, `attrhc/rag/prompts.py` — RAG pipeline
- `attrhc/offline/synthetic_qa.py`, `attrhc/config.py` — offline data generation + config

## What `deprecated/` contains

```
deprecated/
├── __init__.py
├── DEPRECATED.md                 ← this file
├── docs/                         design markdown (all pre-v5 / alternative)
│   ├── AttrHC_design_v4.md
│   ├── AdaptiveThreshold.md
│   ├── skyline-retrieval.md
│   ├── motivation.md
│   ├── problem-definition-evolution.md
│   ├── hard_negative_badcase_checklist.md
│   ├── experiments/              historical experiment reports
│   │   ├── 2026-05-30-msmarco-repeat-experiment.md
│   │   ├── 2026-06-01-msmarco-balanced-design.md
│   │   ├── 2026-06-03-crag-main-results.md
│   │   ├── 2026-06-06-ablation-progress.md
│   │   ├── 2026-06-07-baseline-crag-sweep.md
│   │   ├── 2026-06-07-exp-n1-plan.md
│   │   ├── 2026-06-07-exp-n4-plan.md
│   │   ├── 2026-06-07-exp-n5-plan.md
│   │   ├── 2026-06-07-exp-n6-plan.md
│   │   ├── 2026-06-07-p0-review-ablation.md
│   │   ├── 2026-06-07-v7-main-plan.md
│   │   ├── 2026-06-08-v6-main-redesign-plan.md
│   │   ├── 2026-06-08-v7-main-results.md
│   │   ├── 2026-06-09-future-directions.md
│   │   ├── experiment-plan-crag.md
│   │   └── experiment-plan.md
│   └── superpowers/
│       ├── specs/                historical / ablation specs
│       │   ├── 2026-05-13-attrhc-p0-design.md
│       │   ├── 2026-05-18-attrhc-v2-skyline-cache-design.md
│       │   ├── 2026-05-26-unified-setcover-retrieval-design.md
│       │   ├── 2026-06-02-tier2-aej-online-learning.md
│       │   ├── 2026-06-08-v6v2-prompt-injection-design.md
│       │   └── 2026-06-09-v8-stacking-verified-design.md
│       └── plans/                historical plans
│           ├── 2026-05-17-skyline-redesign.md
│           ├── 2026-05-18-attrhc-v2-implementation.md
│           ├── 2026-05-24-cara-unified-constraint.md
│           ├── 2026-05-26-doc-index-cache-refactor.md
│           ├── 2026-05-26-unified-setcover-popqa.md
│           ├── 2026-05-27-motivation-semantic-cache-experiments.md
│           ├── 2026-05-28-simplified-phi-presence-semantics.md
│           ├── 2026-05-29-msmarco-repeat-experiment.md
│           ├── 2026-05-29-two-tier-attribute-cache-lookup.md
│           ├── 2026-05-31-three-signal-pareto-unification.md
│           ├── 2026-06-09-selective-llm-escalation.md
│           ├── 2026-06-09-v8-stacking-verified.md
│           └── 2026-06-10-path2-high-cos-llm.md
├── experiments/                  historical experiment scripts (20)
│   ├── __init__.py
│   ├── exp1_e2e.py
│   ├── exp1_rag_baselines.py
│   ├── exp2_cache.py
│   ├── exp_ablation_skyline.py
│   ├── exp_batch.py
│   ├── exp_cache_modes.py
│   ├── exp_cachecraft.py
│   ├── exp_crag_adaptive_demo.py
│   ├── exp_graph_comparison.py
│   ├── exp_motivation.py
│   ├── exp_motive_fp.py
│   ├── exp_msmarco_cache_comparison.py
│   ├── exp_msmarco_repeat.py
│   ├── exp_raptor_comparison.py
│   ├── exp_residual_retrieval.py
│   ├── exp_retrieval_coverage.py
│   ├── exp_retrieval_strategies.py
│   ├── exp_typed_submodular.py
│   └── exp_unified_setcover.py
├── results/                      historical result dirs (~165 items)
│   └── ... (see filesystem)
├── scripts/                      deprecated run entry points
├── tests/                        tests for deprecated ablation-only paths
└── legacy_root/                  top-level historical files
    ├── AttrHC.pdf
    ├── AttrHC_Progress_Report_20260517.pptx
    ├── PLAN.md
    ├── PROGRESS_REPORT.md
    ├── RAG_BASELINES_DESIGN.md
    ├── README.md
    ├── Skyline.pdf
    ├── build_ppt.py
    ├── design_review.md
    ├── paper_analysis_report.md
    ├── run_attrhc_off.sh
    ├── run_exp1_all.sh
    ├── run_hotpotqa_compare.sh
    ├── run_msmarco_compare.sh
    ├── run_nq_compare.sh
    ├── run_optimization_test.sh
    ├── run_remote.sh
    ├── run_test.sh
    └── run_triviaqa_compare.sh
```

## 2026-06-22 AttrSC adaptive naming cleanup

`attrsc_adaptive` now means the v5 closed-form tau(e, q) method. The old
online-learner path is `attrsc_adaptive_v0`, and the old Path 2 LLM path is
`attrsc_adaptive_LLM`. See `deprecated/ATTRSC_ADAPTIVE_V5_CLEANUP.md` for
the file-by-file inventory.

## Code modules deprecated with a banner (kept in place)

These modules live under `attrhc/` because historical experiment scripts
(in `deprecated/experiments/`) and the v7 main ablation paths
(in `experiments/exp_v7_main.py`) still import them. They emit a
`DeprecationWarning` on import and their top-of-file docstring is a
`DEPRECATED —` banner. **Do not use in new code.**

| Module | Status | Replacement |
|---|---|---|
| `attrhc.retrieval.skyline_retriever` | DEPRECATED — 3-D phi Pareto RAG | `attrhc.retrieval.attr_retriever` (per `retrieval_theory.md`) |
| `attrhc.retrieval.typed_submodular` | DEPRECATED — pre-v5 retriever | `attrhc.retrieval.attr_retriever` |
| `attrhc.retrieval.doc_skyline_cache` | DEPRECATED — pre-v5 offline doc FPS | not in v5 |
| `attrhc.cache.online_learner` | DEPRECATED — `PerEntryOnlineLearner` is ablation-only | `attrhc.cache.tau_v5` (production τ source) |
| `attrhc.cache.tier2_lookup` | DEPRECATED — `lookup_tier2_adaptive` is ablation-only | `attrhc.cache.tier2_lookup_v5` |
| `attrhc.cache.online_learner_v8` | DEPRECATED — v8 stacking is not in v5 | n/a (ablation) |
| `attrhc.cache.tier2_lookup_v8` | DEPRECATED — v8 lookup wrapper | n/a (ablation) |
| `attrhc.cache.aej` | DEPRECATED — AEJ is ablation-only (v5 §2.2.6) | used by `exp_v7_main.py` ablation path |
| `attrhc.verifier.aej` | DEPRECATED — re-export of `cache.aej` | n/a |
| `attrhc.cache.warmup_calibrator` | DEPRECATED — population calibrator is ablation-only | n/a (ablation) |
| `attrhc.cache.answer_signature` | DEPRECATED — used by AEJ escalation / FPR-decouple ablation | n/a (ablation) |
| `attrhc.cache.plan_index` | DEPRECATED — pre-v5 candidate-generation index | not in v5 |
| `attrhc.cache.three_signal` | PARTIALLY DEPRECATED — v5 §3.2 keeps for **bulk capacity only** (NOT the per-insert path) | `attrhc.cache.eviction` for per-insert |
| `attrhc.cache.skyline.dominance` | PARTIALLY DEPRECATED — bulk capacity only | n/a (kept for v5 §3.2) |
| `attrhc.cache.skyline.greedy_hv` | PARTIALLY DEPRECATED — bulk capacity only | n/a (kept for v5 §3.2) |
| `attrhc.cache.skyline.hssp` | PARTIALLY DEPRECATED — bulk capacity only (and small-n oracle) | n/a (kept for v5 §3.2) |
| `attrhc.cache.skyline.linear` | PARTIALLY DEPRECATED — `LinearSkylineMaintainer` is bulk-only | n/a (kept for v5 §3.2) |
| `attrhc.cache.skyline.lru_fifo` | PARTIALLY DEPRECATED — A10 ablation baselines | n/a (kept for v5 §3.2) |
| `attrhc.cache.skyline.maintainer` | PARTIALLY DEPRECATED — bulk capacity only | n/a (kept for v5 §3.2) |
| `attrhc.cache.skyline.typed_skyline` | PARTIALLY DEPRECATED — bulk capacity only | n/a (kept for v5 §3.2) |

> "Bulk capacity only" means v5 §3.2 retains these modules for
> *batch* capacity management of the cache. They are NOT used by the
> production per-insert path (`attrhc.cache.eviction`) or the
> production per-lookup path (`attrhc.cache.tau_v5` /
> `attrhc.cache.tier2_lookup_v5`).

## How to invoke a deprecated experiment

Historical scripts under `deprecated/experiments/` were rewritten at
move-time so that their `from experiments.X` absolute imports point to
`from deprecated.experiments.X`. They can be invoked as:

```bash
python -m deprecated.experiments.exp_motivation \
    --crag-dir cache/crag_balanced \
    --out results/deprecated_runs/exp_motivation_repro
```

The historical scripts are not run as part of the current CI. They are
preserved for reproducibility and historical reference.

## What was kept in `docs/`

```
docs/
├── AttrHC_design_v5.md                        ← canonical
├── cache_eviction_theory.md                   ← canonical
├── retrieval_theory.md                        ← canonical
├── tier1-completeness-and-tier2-derivation.md ← canonical (theoretical supplement)
├── experiments/                               ← v6v2 + v7 main live reports only
│   ├── 2026-06-03-crag-offline-pipeline.md
│   ├── 2026-06-08-v6v2-data-gen-pilot.md
│   ├── 2026-06-08-v6v2-data-gen-results.md
│   ├── 2026-06-08-v6v2-main-eval-results.md
│   ├── 2026-06-09-ablation-index.md
│   ├── 2026-06-11-attrhc-v6v2-main-results.md
│   └── ablation_reports/                      ← current ablation reports
└── superpowers/                               ← (kept for project conventions)
```

The historical reports under `deprecated/docs/experiments/` and the
historical specs / plans under `deprecated/docs/superpowers/` are
**superseded** by the v6v2 + v7 main reports that remain in
`docs/experiments/`.

## What was kept in `results/`

The current 21 result directories correspond to the v5 / v6v2 / v7 main
runs and the active ablations:

```
results/
├── v6_v2_main/                 ← v6v2 main
├── v6_v2_pilot/                ← v6v2 pilot
├── v6v2_attrhc_only/           ← v6v2 AttrHC-only slices
├── v6v2_baselines/             ← v6v2 baseline comparisons
├── v7_main_v5/                 ← v7 main (v5 τ) — production numbers
├── v7_main_v5_pred/            ← v7 main prediction
├── v7_main_v5_pred2/           ← v7 main prediction v2
├── v7_main_v5_deictic/         ← v7 main deictic ablations
├── v7_main_v5_gate_abcd/       ← v7 main gate ablations
├── v7_main_v5_struct/          ← v7 main structural ablations
├── exp_msmarco_balanced_v1/    ← MS MARCO balanced v1
├── exp_msmarco_balanced_v2/    ← MS MARCO balanced v2
├── exp_msmarco_balanced_v3/    ← MS MARCO balanced v3
├── ablation_A12_{adaptive_v5,legacy,static}/    ← A12 ablation
├── ablation_A13_{full,no_alpha,no_beta,no_both}/← A13 ablation
└── ablation_A14_full/          ← A14 ablation
```

Everything else in `results/` (≈165 items) was moved to
`deprecated/results/`. If you need to re-run a historical result, the
log + jsonl files are still on disk in `deprecated/results/<dir>/`; you
can re-derive the numbers from the (moved) script in
`deprecated/experiments/<script>.py`.

## Versioning note

This `deprecated/` folder is a one-time consolidation performed on
2026-06-12 to mark the v5 design as the source of truth. **Do not add
new code, docs, or results to `deprecated/`.** All new work goes into
`attrhc/`, `docs/`, `experiments/`, and `results/` (top-level).

## 2026-07-02 VLDB CRAG Repeat v2 + AttrSC v5 cleanup

Second one-time consolidation. The repository now has a single source of
truth — the **VLDB CRAG Repeat v2 dataset** (`cache/crag_repeat_v2/`) and
the **AttrSC v5 production code** (`attrhc/` + `docs/AttrSC_design_v5.md`).
Every file not on the VLDB CRAG Repeat v2 / AttrSC v5 path was moved here.

### What moved (this round)

**`experiments/` (22 files moved)**
- `exp_completeness_synth.py`, `exp_dropout_latency.py`, `exp_n_no_bucket.py`,
  `exp_n_scale.py`, `exp_n1_multi_embed.py`, `exp_struct_coverage.py`
  — old EXP-N experiments, pre-VLDB.
- `build_crag_db.py`, `build_entity_swap_stratum.py`, `build_popqa_corpus.py`,
  `build_typed_negatives.py`, `gen_crag_hardneg_v2.py`, `gen_crag_paraphrase.py`,
  `gen_crag_warmup.py`, `gen_msmarco_balanced.py`, `gen_msmarco_repeat.py`,
  `train_typed_encoder.py`, `rebuild_db_local.py`
  — old dataset-build / model-train scripts, pre-VLDB.
- `graphrag_adapter.py`, `hipporag_adapter.py`, `lightrag_adapter.py`,
  `raptor_adapter.py`, `residual_retriever.py`
  — graph-RAG adapters only used by deprecated experiments.

**`scripts/` (12 files moved)**
- `build_v6v2_attrs.py`, `build_v6v2_content_db.py`, `gen_v6v2_data.py`,
  `run_v6v2_main.sh`, `run_v6v2_pipeline.sh`
  — v6v2 200-warmup pilot (the predecessor of VLDB Repeat v2; replaced by
  the 620-warmup VLDB dataset).
- `attr_verify.py`, `download_datasets.py`, `eval_nollm.py`,
  `run_exp1_all.sh`, `run_exp2_all.sh`, `run_exp_n3_seeds.sh`
  — old utility scripts.

**`tests/` (6 files moved)**
- `test_v6v2_attr_verify.py`, `test_v6v2_attrs_pipeline.py`,
  `test_v6v2_content_db_pipeline.py`, `test_v6v2_warmup_state.py`
  — tests for the v6v2 pilot scripts.
- `test_gptcache_wrapper.py`, `test_vcache_wrapper.py`
  — tests for baseline wrappers; replaced by the end-to-end v7 main
  evaluation.

**`docs/` (11 files moved)**
- `docs/experiments/2026-06-03-crag-offline-pipeline.md` and the five
  `2026-06-08-…` / `2026-06-09-…` / `2026-06-11-…` v6v2 reports.
- `docs/superpowers/specs/2026-06-08-v6v2-*.md` (3 v6v2 specs) and
  `docs/superpowers/plans/2026-06-08-v6v2-*.md` (2 v6v2 plans).

**`results/` (8 dirs moved)**
- `v6_v2_main/`, `v6_v2_pilot/`, `v6v2_attrhc_only/`, `v6v2_baselines/`
  — v6v2 pilot results.
- `exp_msmarco_balanced_v1/`, `exp_msmarco_balanced_v2/`,
  `exp_msmarco_balanced_v3/` — MS MARCO results.
- `ablation_A12_legacy/` — the pre-v5 `attrsc_adaptive_v0` legacy path.

**`reports/` (entire dir removed; 5 files moved)**
- `ablations_summary.md`, `build_ablations_xlsx.py`, `build_v6_xlsx.py`,
  `exp_crag_ablations_summary.xlsx`, `exp_crag_goldwarmup_v6_summary.xlsx`
  — pre-v5 xlsx report builders.

### What stays at top level (not deprecated)

| Path | Role |
|---|---|
| `attrhc/` | AttrSC v5 production code (full tree, including the banner-deprecated ablation modules) |
| `baselines/` | 12-system baseline wrappers used by `exp_v7_main` |
| `experiments/exp_v7_main.py` | VLDB CRAG Repeat v2 main entry (12-system comparison) |
| `experiments/exp_vldb_*.py` (4 files) | VLDB-specific calibration / ablation / scale scripts |
| `experiments/exp_crag_main.py`, `experiments/exp_msmarco_balanced.py`, `experiments/exp_crag_ablations.py`, `experiments/common.py`, `experiments/gptcache_wrapper.py` | Kept in place — `exp_v7_main.py` and the A12/A13/A14 ablations import runner classes / helpers from them |
| `experiments/analyze/` | Result-analysis utilities |
| `scripts/run_vldb_*.sh`, `scripts/build_*.py`, `scripts/cache_vldb_*.py`, `scripts/validate_vldb_data.py`, `scripts/materialize_vldb_domain_shift.py`, `scripts/audit_vldb_queue_status.py`, `scripts/generate_vldb_llm_warmup_answers.py`, `scripts/filter_v7_hn.py`, `scripts/gen_v7_hn.py`, `scripts/run_ablations_v5.py`, `scripts/run_v5_adaptive.sh`, `scripts/run_v7_main_v5_gate_abcd.sh`, `scripts/run_a12_a13_a14_p11_p12*.sh` | VLDB / v5 / v7 main / A12-A14 / P11-P12 entry points |
| `tests/` (13 files remaining) | v5 unit tests |
| `docs/AttrSC_design_v5.md`, `docs/cache_eviction_theory.md`, `docs/retrieval_theory.md`, `docs/tier1-completeness-and-tier2-derivation.md`, `docs/VLDB_dataset_construction.md`, `docs/vldb_experiment_results_index.md` | v5 + VLDB source-of-truth docs |
| `docs/experiments/2026-06-15-vldb-data-gen-full-results.md`, `docs/experiments/ablation_reports/` | VLDB data-gen and ablation reports |
| `docs/superpowers/specs/2026-06-10-tier2-tau-v5-design.md`, `docs/superpowers/specs/2026-06-11-lookup-aligned-eviction-design.md`, `docs/superpowers/plans/2026-06-11-attrhc-skyline-removal.md` | v5 design specs / plans |
| `results/v7_main_v5*`, `results/vldb_*`, `results/ablation_A12_{adaptive_v5,static}/`, `results/ablation_A13_*/`, `results/ablation_A14_full/` | VLDB production + active ablation results |
| `cache/crag_repeat_v2/`, `cache/attrsc_warmup_v5*.pkl`, `cache/crag_enriched_*.pkl`, `cache/crag_task3_raw/`, `cache/vldb_scale_states/` | VLDB dataset + warmup state + content DB source |

### Verification

After the move, the production path was re-verified:

```text
attrhc: all production imports OK
experiments: all production imports OK
scripts: all production imports OK
pytest tests/ → 151 passed, 1 deselected (pre-existing
  test_rule_based_decomposer.py::test_pipeline_with_rule_based_decomposer
  failure on `use_skyline_retrieval` kwarg; pre-dates this cleanup on
  commit 1ccd907).
```
