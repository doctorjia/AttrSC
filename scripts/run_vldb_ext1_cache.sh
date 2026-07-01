#!/usr/bin/env bash
# EXT1 decomposition-cache generation for CRAG Repeat v2 / VLDB.
#
# By default this creates only non-LLM artifacts: rule and noisy-drop caches.
# Set RUN_LLM=1 to also create schema-constrained LLM and hybrid caches.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
OUT_DIR="${OUT_DIR:-cache/crag_repeat_v2/decomp}"
LOG_DIR="${LOG_DIR:-logs/vldb_ablation/ext1_decomp}"
BACKEND="${BACKEND:-openai_compat}"
MODEL="${MODEL:-gpt-4.1-mini}"
BASE_URL="${BASE_URL:-https://api.openai.com/v1}"
API_KEY_ENV="${API_KEY_ENV:-OPENAI_API_KEY}"
RUN_LLM="${RUN_LLM:-0}"

mkdir -p "$OUT_DIR" "$LOG_DIR"

run_cache() {
  local name="$1"
  shift
  local out="$OUT_DIR/${name}.jsonl"
  local log="$LOG_DIR/${name}.log"
  if [ -f "$out" ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SKIP  $name"
    return 0
  fi
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] START $name"
  if python -m scripts.cache_vldb_decompositions \
      --data-dir "$DATA_DIR" \
      --out "$out" \
      --backend "$BACKEND" \
      --model "$MODEL" \
      --base-url "$BASE_URL" \
      --api-key-env "$API_KEY_ENV" \
      "$@" \
      > "$log" 2>&1; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] DONE  $name exit=0"
    return 0
  else
    local code=$?
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] FAIL  $name exit=$code"
    return "$code"
  fi
}

{
  echo "EXT1 decomposition-cache queue started at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  run_cache "rule_all" --extractor rule
  for p in 0.10 0.20 0.30; do
    run_cache "noisy_drop_${p}" --extractor noisy-drop --drop-prob "$p"
  done
  if [ "$RUN_LLM" = "1" ] || [ "$RUN_LLM" = "true" ]; then
    run_cache "llm_${MODEL}" --extractor llm
    run_cache "hybrid_${MODEL}" --extractor hybrid
  fi
  echo "EXT1 decomposition-cache queue finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee "$LOG_DIR/driver.log"
