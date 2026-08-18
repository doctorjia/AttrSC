#!/usr/bin/env bash
# Sequential full GPT write-back runs for top AttrSC Stage-A candidates.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
WARMUP_STATE="${WARMUP_STATE:-cache/attrsc_warmup_v5_cap620.pkl}"
OUT_ROOT="${OUT_ROOT:-results/vldb_ablation/full_gpt_writeback}"
LOG_DIR="${LOG_DIR:-logs/vldb_ablation/full_gpt_writeback}"
CAPACITY="${CAPACITY:-620}"
THRESHOLD="${THRESHOLD:-0.85}"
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

run_candidate() {
  local name="$1"
  shift
  local out_dir="$OUT_ROOT/$name"
  local log="$LOG_DIR/${name}.log"
  mkdir -p "$out_dir"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] START $name"
  python -m experiments.exp_v7_main \
    "${COMMON_ARGS[@]}" \
    --out "$out_dir" \
    "$@" \
    > "$log" 2>&1
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] DONE  $name"
}

run_candidate "G1_without_C1_5_predicate" \
  --attrsc-enabled-checks "C1.1,C1.2,C1.3,C1.4,C1.6"

run_candidate "T1_tau_base_0_86" \
  --attrsc-tau-base 0.86

run_candidate "T2_beta_0_10" \
  --attrsc-beta 0.10

echo "All full GPT write-back candidates finished."
