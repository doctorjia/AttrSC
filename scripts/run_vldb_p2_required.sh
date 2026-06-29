#!/usr/bin/env bash
# P2 required batch:
#   1) offline diagnostics
#   2) order robustness for top AttrSC variants
#   3) baseline sanity grids
set -euo pipefail

cd "$(dirname "$0")/.."

LOG_DIR="${LOG_DIR:-logs/vldb_ablation/p2_required}"
mkdir -p "$LOG_DIR"

{
  echo "P2 required batch started at $(date -u +%Y-%m-%dT%H:%M:%SZ)"

  python scripts/diagnose_vldb_p2.py \
    --inputs \
      results/vldb_ablation/full_gpt_writeback/G1_without_C1_5_predicate/attrsc_adaptive_per_query.jsonl \
      results/vldb_ablation/p0_full_gpt/P0_WB_asr_0_70_fifo_no_C15/attrsc_adaptive_per_query.jsonl \
      results/vldb_ablation/p0_full_gpt/P0_WB_all_fifo_no_C15/attrsc_adaptive_per_query.jsonl \
      results/vldb_main/context_cache_per_query.jsonl \
      results/vldb_main/cortex_per_query.jsonl \
    --out results/vldb_ablation/p2_diagnostics/summary.json

  bash scripts/run_vldb_p2_order_robustness.sh
  bash scripts/run_vldb_p2_baseline_sanity.sh

  echo "P2 required batch finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee "$LOG_DIR/driver.log"
