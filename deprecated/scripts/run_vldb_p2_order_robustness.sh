#!/usr/bin/env bash
# P2 order robustness for top AttrSC variants.
#
# Original-order references already exist in P0/full_gpt_writeback. This queue
# runs two mixed shuffled test streams for three top AttrSC configurations.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
ORDER_DIR="${ORDER_DIR:-$DATA_DIR/p2_orders}"
WARMUP_STATE="${WARMUP_STATE:-cache/attrsc_warmup_v5_cap620.pkl}"
OUT_ROOT="${OUT_ROOT:-results/vldb_ablation/p2_order_full_gpt}"
LOG_DIR="${LOG_DIR:-logs/vldb_ablation/p2_order_full_gpt}"
CAPACITY="${CAPACITY:-620}"
THRESHOLD="${THRESHOLD:-0.85}"
TOP_K="${TOP_K:-8}"
BACKEND="${BACKEND:-openai_compat}"
MODEL="${MODEL:-gpt-4.1-mini}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4.1-mini}"
BASE_URL="${BASE_URL:-https://api.openai.com/v1}"
API_KEY_ENV="${API_KEY_ENV:-OPENAI_API_KEY}"
TEXT_MODEL="${TEXT_MODEL:-BAAI/bge-base-en-v1.5}"
PROMOTED_CHECKS="${PROMOTED_CHECKS:-C1.1,C1.2,C1.3,C1.4,C1.6}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "$OUT_ROOT" "$LOG_DIR"
python scripts/build_vldb_p2_order_files.py --data-dir "$DATA_DIR" --out-dir "$ORDER_DIR" --seeds 101,202

COMMON_ARGS=(
  --hn-set /dev/null
  --warmup-file "$DATA_DIR/warmup_620.jsonl"
  --warmup-paraphrase-file "$DATA_DIR/warmup/calibration_paras.jsonl"
  --warmup-hn-file "$DATA_DIR/warmup/calibration_hn.jsonl"
  --crag-dir "$DATA_DIR"
  --db-cache "$DATA_DIR/content_db.pkl"
  --warmup-state "$WARMUP_STATE"
  --capacity "$CAPACITY"
  --threshold "$THRESHOLD"
  --top-k "$TOP_K"
  --backend "$BACKEND"
  --model "$MODEL"
  --judge-model "$JUDGE_MODEL"
  --base-url "$BASE_URL"
  --api-key-env "$API_KEY_ENV"
  --text-model "$TEXT_MODEL"
  --systems attrsc_adaptive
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
  echo "P2 order robustness queue started at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  for seed in 101 202; do
    order_file="$ORDER_DIR/test_order_seed${seed}.jsonl"

    run_cell "order${seed}_promoted_lookup_asr_no_C15" \
      --test-order-file "$order_file" \
      --attrsc-enabled-checks "$PROMOTED_CHECKS"

    run_cell "order${seed}_fifo_asr_0_70_no_C15" \
      --test-order-file "$order_file" \
      --attrsc-enabled-checks "$PROMOTED_CHECKS" \
      --attrsc-write-back-mode asr \
      --attrsc-write-back-threshold 0.70 \
      --attrsc-eviction-policy fifo

    run_cell "order${seed}_fifo_all_no_C15" \
      --test-order-file "$order_file" \
      --attrsc-enabled-checks "$PROMOTED_CHECKS" \
      --attrsc-write-back-mode all \
      --attrsc-eviction-policy fifo
  done
  echo "P2 order robustness queue finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee "$LOG_DIR/driver.log"
