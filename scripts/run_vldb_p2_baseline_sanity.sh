#!/usr/bin/env bash
# P2 baseline sanity grid for VLDB / CRAG Repeat v2.
#
# Small threshold grids for the strongest or most reviewer-sensitive baselines:
# GPTCache, ContextCache, and Cortex.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
WARMUP_STATE="${WARMUP_STATE:-cache/attrsc_warmup_v5_cap620.pkl}"
OUT_ROOT="${OUT_ROOT:-results/vldb_ablation/p2_baseline_sanity}"
LOG_DIR="${LOG_DIR:-logs/vldb_ablation/p2_baseline_sanity}"
CAPACITY="${CAPACITY:-620}"
TOP_K="${TOP_K:-8}"
BACKEND="${BACKEND:-openai_compat}"
MODEL="${MODEL:-gpt-4.1-mini}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4.1-mini}"
BASE_URL="${BASE_URL:-https://api.openai.com/v1}"
API_KEY_ENV="${API_KEY_ENV:-OPENAI_API_KEY}"
TEXT_MODEL="${TEXT_MODEL:-BAAI/bge-base-en-v1.5}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "$OUT_ROOT" "$LOG_DIR"

COMMON_ARGS=(
  --hn-set /dev/null
  --warmup-file "$DATA_DIR/warmup_620.jsonl"
  --warmup-paraphrase-file "$DATA_DIR/warmup/calibration_paras.jsonl"
  --warmup-hn-file "$DATA_DIR/warmup/calibration_hn.jsonl"
  --test-paraphrase "$DATA_DIR/test/test_paraphrase.jsonl"
  --test-hn "$DATA_DIR/test/test_hn.jsonl"
  --test-novel "$DATA_DIR/test/test_novel.jsonl"
  --crag-dir "$DATA_DIR"
  --db-cache "$DATA_DIR/content_db.pkl"
  --warmup-state "$WARMUP_STATE"
  --capacity "$CAPACITY"
  --top-k "$TOP_K"
  --backend "$BACKEND"
  --model "$MODEL"
  --judge-model "$JUDGE_MODEL"
  --base-url "$BASE_URL"
  --api-key-env "$API_KEY_ENV"
  --text-model "$TEXT_MODEL"
)

run_cell() {
  local name="$1"
  shift
  local out_dir="$OUT_ROOT/$name"
  local log="$LOG_DIR/${name}.log"
  mkdir -p "$out_dir"
  if [ -f "$out_dir/summary.json" ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SKIP  $name"
    return 0
  fi
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] START $name"
  python -m experiments.exp_v7_main \
    "${COMMON_ARGS[@]}" \
    --out "$out_dir" \
    "$@" \
    > "$log" 2>&1
  local code=$?
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] DONE  $name exit=$code"
  return "$code"
}

{
  echo "P2 baseline sanity queue started at $(date -u +%Y-%m-%dT%H:%M:%SZ)"

  for threshold in 0.80 0.85 0.90; do
    run_cell "gptcache_on_threshold_${threshold}" \
      --systems gptcache_on \
      --threshold "$threshold"
  done

  for threshold in 0.80 0.85 0.90; do
    run_cell "context_cache_threshold_${threshold}" \
      --systems context_cache \
      --threshold "$threshold"
  done

  for sim in 0.85 0.90 0.95; do
    run_cell "cortex_sim_${sim}" \
      --systems cortex \
      --threshold 0.85 \
      --cortex-sim "$sim"
  done

  echo "P2 baseline sanity queue finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee "$LOG_DIR/driver.log"
