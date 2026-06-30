# VLDB Experiment Results Index

**Date:** 2026-06-30

This index maps each VLDB main, P0, P1, and P2 experiment to its result files.
`summary.json` contains aggregate metrics. `*_per_query.jsonl` contains
per-query records when the experiment produced them.

## Latency p50 / p95 Fields

The VLDB latency p50 and p95 values live in each experiment's `summary.json`;
there are no standalone `p50` or `p95` result files.

| Scope | Summary file path | JSON metric path |
|---|---|---|
| Main experiments | `results/vldb_main/summary.json` | `<system>.latency_p50_ms`, `<system>.latency_p95_ms` |
| Main AttrSC adaptive standalone run | `results/vldb_main_attrsc_adaptive/summary.json` | `attrsc_adaptive.latency_p50_ms`, `attrsc_adaptive.latency_p95_ms` |
| Baselines without AttrSC | `results/vldb_baselines_no_attrsc/summary.json` | `<system>.latency_p50_ms`, `<system>.latency_p95_ms` |
| P0 ablations | `results/vldb_ablation/p0_full_gpt/<experiment>/summary.json` | `attrsc_adaptive.latency_p50_ms`, `attrsc_adaptive.latency_p95_ms` |
| P1 ablations | `results/vldb_ablation/p1_full_gpt/<experiment>/summary.json` | `attrsc_adaptive.latency_p50_ms`, `attrsc_adaptive.latency_p95_ms` |
| P2 order robustness | `results/vldb_ablation/p2_order_full_gpt/<experiment>/summary.json` | `attrsc_adaptive.latency_p50_ms`, `attrsc_adaptive.latency_p95_ms` |
| P2 baseline sanity | `results/vldb_ablation/p2_baseline_sanity/<experiment>/summary.json` | `<system>.latency_p50_ms`, `<system>.latency_p95_ms` |

Notes:

- Per-type breakdowns under `<system>.by_type.<query_type>.latency_p50_ms`
  currently include p50 only; the top-level experiment object is the source for
  p95.
- `_report_table` and `report` duplicate p50 as `p50(ms)` for display, but do
  not carry p95. Use `latency_p50_ms` / `latency_p95_ms` as canonical fields.
- GitHub upload status for the result data: as of the local check on
  2026-06-30, `main` and `origin/main` both point at commit `edf146a`, and the
  listed result files are tracked and present in `origin/main`. This
  documentation update itself is local until committed and pushed.
- `results/vldb_ablation/p2_diagnostics/summary.json` and
  `results/vldb_ablation/stageA_lookup_replay/summary.json` are diagnostics /
  lookup replay reports; they do not contain `latency_p50_ms` or
  `latency_p95_ms`.

## VLDB Main Experiments

| Experiment | Summary | Per-query |
|---|---|---|
| `gptcache_off` | `results/vldb_main/summary.json` | `results/vldb_main/gptcache_off_per_query.jsonl` |
| `gptcache_on` | `results/vldb_main/summary.json` | `results/vldb_main/gptcache_on_per_query.jsonl` |
| `vcache_static` | `results/vldb_main/summary.json` | `results/vldb_main/vcache_static_per_query.jsonl` |
| `vcache_verified` | `results/vldb_main/summary.json` | `results/vldb_main/vcache_verified_per_query.jsonl` |
| `attrsc_off` | `results/vldb_main/summary.json` | `results/vldb_main/attrsc_off_per_query.jsonl` |
| `attrsc_static` | `results/vldb_main/summary.json` | `results/vldb_main/attrsc_static_per_query.jsonl` |
| `attrsc_adaptive` | `results/vldb_main/summary.json` | `results/vldb_main/attrsc_adaptive_per_query.jsonl` |
| `gencache` | `results/vldb_main/summary.json` | `results/vldb_main/gencache_per_query.jsonl` |
| `category_cache` | `results/vldb_main/summary.json` | `results/vldb_main/category_cache_per_query.jsonl` |
| `context_cache` | `results/vldb_main/summary.json` | `results/vldb_main/context_cache_per_query.jsonl` |
| `cortex` | `results/vldb_main/summary.json` | `results/vldb_main/cortex_per_query.jsonl` |
| `krites` | `results/vldb_main/summary.json` | `results/vldb_main/krites_per_query.jsonl` |

## Additional VLDB Main Result Sets

| Experiment set | Summary | Per-query |
|---|---|---|
| `attrsc_adaptive_standalone` | `results/vldb_main_attrsc_adaptive/summary.json` | `results/vldb_main_attrsc_adaptive/attrsc_adaptive_per_query.jsonl` |
| `baselines_no_attrsc` | `results/vldb_baselines_no_attrsc/summary.json` | `results/vldb_baselines_no_attrsc/*_per_query.jsonl` |

## P0 Ablations

| Experiment | Summary | Per-query |
|---|---|---|
| `G1_strict_all` | `results/vldb_ablation/p0_full_gpt/G1_strict_all/summary.json` | `results/vldb_ablation/p0_full_gpt/G1_strict_all/attrsc_adaptive_per_query.jsonl` |
| `G1_without_C1_3_time_numeric_content` | `results/vldb_ablation/p0_full_gpt/G1_without_C1_3_time_numeric_content/summary.json` | `results/vldb_ablation/p0_full_gpt/G1_without_C1_3_time_numeric_content/attrsc_adaptive_per_query.jsonl` |
| `G1_without_C1_4_type_coverage` | `results/vldb_ablation/p0_full_gpt/G1_without_C1_4_type_coverage/summary.json` | `results/vldb_ablation/p0_full_gpt/G1_without_C1_4_type_coverage/attrsc_adaptive_per_query.jsonl` |
| `G1_without_C1_6_struct` | `results/vldb_ablation/p0_full_gpt/G1_without_C1_6_struct/summary.json` | `results/vldb_ablation/p0_full_gpt/G1_without_C1_6_struct/attrsc_adaptive_per_query.jsonl` |
| `P0_T1_tau_base_0.82_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_T1_tau_base_0.82_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_T1_tau_base_0.82_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_T1_tau_base_0.84_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_T1_tau_base_0.84_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_T1_tau_base_0.84_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_T1_tau_base_0.85_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_T1_tau_base_0.85_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_T1_tau_base_0.85_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_T1_tau_base_0.86_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_T1_tau_base_0.86_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_T1_tau_base_0.86_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_T2_alpha_0_00_beta_0_07_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_T2_alpha_0_00_beta_0_07_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_T2_alpha_0_00_beta_0_07_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_T2_alpha_0_07_beta_0.00_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_T2_alpha_0_07_beta_0.00_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_T2_alpha_0_07_beta_0.00_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_T2_alpha_0_07_beta_0.05_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_T2_alpha_0_07_beta_0.05_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_T2_alpha_0_07_beta_0.05_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_T2_alpha_0_07_beta_0.10_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_T2_alpha_0_07_beta_0.10_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_T2_alpha_0_07_beta_0.10_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_T2_alpha_0_07_beta_0.14_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_T2_alpha_0_07_beta_0.14_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_T2_alpha_0_07_beta_0.14_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_T2_alpha_0_14_beta_0_07_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_T2_alpha_0_14_beta_0_07_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_T2_alpha_0_14_beta_0_07_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_T3_tau_max_0.90_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_T3_tau_max_0.90_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_T3_tau_max_0.90_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_T3_tau_max_0.93_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_T3_tau_max_0.93_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_T3_tau_max_0.93_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_T3_tau_max_0.95_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_T3_tau_max_0.95_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_T3_tau_max_0.95_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_WB_all_fifo_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_WB_all_fifo_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_WB_all_fifo_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_WB_all_lfu_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_WB_all_lfu_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_WB_all_lfu_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_WB_all_lookup_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_WB_all_lookup_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_WB_all_lookup_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_WB_all_lru_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_WB_all_lru_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_WB_all_lru_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_WB_asr_0.50_lookup_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_WB_asr_0.50_lookup_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_WB_asr_0.50_lookup_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_WB_asr_0.60_lookup_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_WB_asr_0.60_lookup_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_WB_asr_0.60_lookup_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_WB_asr_0.80_lookup_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_WB_asr_0.80_lookup_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_WB_asr_0.80_lookup_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_WB_asr_0_70_fifo_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_WB_asr_0_70_fifo_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_WB_asr_0_70_fifo_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_WB_asr_0_70_lfu_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_WB_asr_0_70_lfu_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_WB_asr_0_70_lfu_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_WB_asr_0_70_lru_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_WB_asr_0_70_lru_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_WB_asr_0_70_lru_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P0_WB_off_no_C15` | `results/vldb_ablation/p0_full_gpt/P0_WB_off_no_C15/summary.json` | `results/vldb_ablation/p0_full_gpt/P0_WB_off_no_C15/attrsc_adaptive_per_query.jsonl` |

## P1 Ablations

| Experiment | Summary | Per-query |
|---|---|---|
| `G1_without_C1_1_entity` | `results/vldb_ablation/p1_full_gpt/G1_without_C1_1_entity/summary.json` | `results/vldb_ablation/p1_full_gpt/G1_without_C1_1_entity/attrsc_adaptive_per_query.jsonl` |
| `G1_without_C1_2_geo` | `results/vldb_ablation/p1_full_gpt/G1_without_C1_2_geo/summary.json` | `results/vldb_ablation/p1_full_gpt/G1_without_C1_2_geo/attrsc_adaptive_per_query.jsonl` |
| `P1_T1_tau_base_0.78_no_C15` | `results/vldb_ablation/p1_full_gpt/P1_T1_tau_base_0.78_no_C15/summary.json` | `results/vldb_ablation/p1_full_gpt/P1_T1_tau_base_0.78_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P1_T1_tau_base_0.80_no_C15` | `results/vldb_ablation/p1_full_gpt/P1_T1_tau_base_0.80_no_C15/summary.json` | `results/vldb_ablation/p1_full_gpt/P1_T1_tau_base_0.80_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P1_T3_tau_min_0.70_no_C15` | `results/vldb_ablation/p1_full_gpt/P1_T3_tau_min_0.70_no_C15/summary.json` | `results/vldb_ablation/p1_full_gpt/P1_T3_tau_min_0.70_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P1_T3_tau_min_0.80_no_C15` | `results/vldb_ablation/p1_full_gpt/P1_T3_tau_min_0.80_no_C15/summary.json` | `results/vldb_ablation/p1_full_gpt/P1_T3_tau_min_0.80_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P1_T2_alpha_0.00_beta_0.10_no_C15` | `results/vldb_ablation/p1_full_gpt/P1_T2_alpha_0.00_beta_0.10_no_C15/summary.json` | `results/vldb_ablation/p1_full_gpt/P1_T2_alpha_0.00_beta_0.10_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P1_T2_alpha_0.00_beta_0.14_no_C15` | `results/vldb_ablation/p1_full_gpt/P1_T2_alpha_0.00_beta_0.14_no_C15/summary.json` | `results/vldb_ablation/p1_full_gpt/P1_T2_alpha_0.00_beta_0.14_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P1_T2_alpha_0.14_beta_0.10_no_C15` | `results/vldb_ablation/p1_full_gpt/P1_T2_alpha_0.14_beta_0.10_no_C15/summary.json` | `results/vldb_ablation/p1_full_gpt/P1_T2_alpha_0.14_beta_0.10_no_C15/attrsc_adaptive_per_query.jsonl` |
| `P1_T2_alpha_0.14_beta_0.14_no_C15` | `results/vldb_ablation/p1_full_gpt/P1_T2_alpha_0.14_beta_0.14_no_C15/summary.json` | `results/vldb_ablation/p1_full_gpt/P1_T2_alpha_0.14_beta_0.14_no_C15/attrsc_adaptive_per_query.jsonl` |

## P2 Experiments

| Experiment | Summary | Per-query |
|---|---|---|
| `p2_diagnostics` | `results/vldb_ablation/p2_diagnostics/summary.json` | - |
| `order101_promoted_lookup_asr_no_C15` | `results/vldb_ablation/p2_order_full_gpt/order101_promoted_lookup_asr_no_C15/summary.json` | `results/vldb_ablation/p2_order_full_gpt/order101_promoted_lookup_asr_no_C15/attrsc_adaptive_per_query.jsonl` |
| `order101_fifo_asr_0_70_no_C15` | `results/vldb_ablation/p2_order_full_gpt/order101_fifo_asr_0_70_no_C15/summary.json` | `results/vldb_ablation/p2_order_full_gpt/order101_fifo_asr_0_70_no_C15/attrsc_adaptive_per_query.jsonl` |
| `order101_fifo_all_no_C15` | `results/vldb_ablation/p2_order_full_gpt/order101_fifo_all_no_C15/summary.json` | `results/vldb_ablation/p2_order_full_gpt/order101_fifo_all_no_C15/attrsc_adaptive_per_query.jsonl` |
| `order202_promoted_lookup_asr_no_C15` | `results/vldb_ablation/p2_order_full_gpt/order202_promoted_lookup_asr_no_C15/summary.json` | `results/vldb_ablation/p2_order_full_gpt/order202_promoted_lookup_asr_no_C15/attrsc_adaptive_per_query.jsonl` |
| `order202_fifo_asr_0_70_no_C15` | `results/vldb_ablation/p2_order_full_gpt/order202_fifo_asr_0_70_no_C15/summary.json` | `results/vldb_ablation/p2_order_full_gpt/order202_fifo_asr_0_70_no_C15/attrsc_adaptive_per_query.jsonl` |
| `order202_fifo_all_no_C15` | `results/vldb_ablation/p2_order_full_gpt/order202_fifo_all_no_C15/summary.json` | `results/vldb_ablation/p2_order_full_gpt/order202_fifo_all_no_C15/attrsc_adaptive_per_query.jsonl` |
| `gptcache_on_threshold_0.80` | `results/vldb_ablation/p2_baseline_sanity/gptcache_on_threshold_0.80/summary.json` | `results/vldb_ablation/p2_baseline_sanity/gptcache_on_threshold_0.80/gptcache_on_per_query.jsonl` |
| `gptcache_on_threshold_0.85` | `results/vldb_ablation/p2_baseline_sanity/gptcache_on_threshold_0.85/summary.json` | `results/vldb_ablation/p2_baseline_sanity/gptcache_on_threshold_0.85/gptcache_on_per_query.jsonl` |
| `gptcache_on_threshold_0.90` | `results/vldb_ablation/p2_baseline_sanity/gptcache_on_threshold_0.90/summary.json` | `results/vldb_ablation/p2_baseline_sanity/gptcache_on_threshold_0.90/gptcache_on_per_query.jsonl` |
| `context_cache_threshold_0.80` | `results/vldb_ablation/p2_baseline_sanity/context_cache_threshold_0.80/summary.json` | `results/vldb_ablation/p2_baseline_sanity/context_cache_threshold_0.80/context_cache_per_query.jsonl` |
| `context_cache_threshold_0.85` | `results/vldb_ablation/p2_baseline_sanity/context_cache_threshold_0.85/summary.json` | `results/vldb_ablation/p2_baseline_sanity/context_cache_threshold_0.85/context_cache_per_query.jsonl` |
| `context_cache_threshold_0.90` | `results/vldb_ablation/p2_baseline_sanity/context_cache_threshold_0.90/summary.json` | `results/vldb_ablation/p2_baseline_sanity/context_cache_threshold_0.90/context_cache_per_query.jsonl` |
| `cortex_sim_0.85` | `results/vldb_ablation/p2_baseline_sanity/cortex_sim_0.85/summary.json` | `results/vldb_ablation/p2_baseline_sanity/cortex_sim_0.85/cortex_per_query.jsonl` |
| `cortex_sim_0.90` | `results/vldb_ablation/p2_baseline_sanity/cortex_sim_0.90/summary.json` | `results/vldb_ablation/p2_baseline_sanity/cortex_sim_0.90/cortex_per_query.jsonl` |
| `cortex_sim_0.95` | `results/vldb_ablation/p2_baseline_sanity/cortex_sim_0.95/summary.json` | `results/vldb_ablation/p2_baseline_sanity/cortex_sim_0.95/cortex_per_query.jsonl` |
