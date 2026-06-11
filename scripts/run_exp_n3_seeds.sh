#!/usr/bin/env bash
# EXP-N3 — 5-seed stability sweep (REVIEW M6).
#
# Runs exp_crag_main for 4 systems × 5 seeds = 20 cells.
# Systems: gptcache_off, gptcache_on, vcache_static, attrhc_static
# Seeds: 42, 123, 2024, 7, 999
#
# Each cell output lands in: results/exp_n3_seed{SEED}_{CONFIG}/
#
# Usage:
#   bash scripts/run_exp_n3_seeds.sh
#   bash scripts/run_exp_n3_seeds.sh --dry-run   (print commands only)
#
# NOTE: LLM costs ~$0.003/query × 700 queries × 4 systems × 5 seeds = ~$42 total.
#       Set OPENAI_API_KEY before running.

set -euo pipefail

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=true
fi

SEEDS=(42 123 2024 7 999)
CONFIGS="gptcache_off gptcache_on vcache_static attrhc_static"
BASE_DIR="results"
LOG_DIR="logs"

mkdir -p "$BASE_DIR" "$LOG_DIR"

for SEED in "${SEEDS[@]}"; do
  for CONFIG in $CONFIGS; do
    OUT_DIR="${BASE_DIR}/exp_n3_seed${SEED}_${CONFIG}"
    LOG_FILE="${LOG_DIR}/exp_n3_seed${SEED}_${CONFIG}.log"

    # Skip if already completed (summary.json exists).
    if [[ -f "${OUT_DIR}/summary.json" ]]; then
      echo "[SKIP] ${OUT_DIR} already done"
      continue
    fi

    CMD="python -m experiments.exp_crag_main \
      --crag-dir cache/crag_balanced \
      --db-cache cache/crag_enriched_local.pkl \
      --warmup-mode gold \
      --seed ${SEED} \
      --configs ${CONFIG} \
      --out ${OUT_DIR}"

    if [[ "$DRY_RUN" == "true" ]]; then
      echo "[DRY-RUN] $CMD"
      continue
    fi

    echo "[RUN] seed=${SEED} config=${CONFIG} → ${OUT_DIR}"
    eval "$CMD" > "$LOG_FILE" 2>&1
    echo "[DONE] seed=${SEED} config=${CONFIG} (exit $?)"
  done
done

echo ""
echo "=== EXP-N3 all cells done ==="
