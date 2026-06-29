# VLDB Experiment Results Index

**Date:** 2026-06-29

This index maps each VLDB main, P1, and P2 experiment to its result files.
`summary.json` contains aggregate metrics. `*_per_query.jsonl` contains
per-query records when the experiment produced them.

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
