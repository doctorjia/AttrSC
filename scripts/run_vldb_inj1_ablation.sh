#!/usr/bin/env bash
# INJ1 LLM-based warmup injection queue for CRAG Repeat v2 / VLDB.
#
# Default behavior expects generated-answer JSONL files to already exist. Set
# GENERATE=1 to create them with scripts.generate_vldb_llm_warmup_answers.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
STATE_DIR="${STATE_DIR:-cache}"
OUT_ROOT="${OUT_ROOT:-results/vldb_ablation/inj1_full_gpt}"
LOG_DIR="${LOG_DIR:-logs/vldb_ablation/inj1_full_gpt}"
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
GENERATE="${GENERATE:-0}"
RUN_ASR="${RUN_ASR:-0}"
ASR_THRESHOLD="${ASR_THRESHOLD:-0.70}"
BUILD_ONLY="${BUILD_ONLY:-0}"
LLM_DIR="${LLM_DIR:-$DATA_DIR/warmup_llm/$MODEL}"
ORIGINAL_ANSWERS="${ORIGINAL_ANSWERS:-$LLM_DIR/original_answers.jsonl}"
FULL_ANSWERS="${FULL_ANSWERS:-$LLM_DIR/all_answers.jsonl}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "$STATE_DIR" "$OUT_ROOT" "$LOG_DIR" "$LLM_DIR"

generate_if_missing() {
  local path="$1"
  local include="$2"
  if [ -f "$path" ]; then
    return 0
  fi
  if [ "$GENERATE" != "1" ] && [ "$GENERATE" != "true" ]; then
    echo "ERROR: missing generated answers: $path" >&2
    echo "Generate it first, or rerun with GENERATE=1." >&2
    exit 1
  fi
  gen_args=(
    --data-dir "$DATA_DIR"
    --db-cache "$DATA_DIR/content_db.pkl"
    --out "$path"
    --include "$include"
    --top-k "$TOP_K"
    --backend "$BACKEND"
    --model "$MODEL"
    --base-url "$BASE_URL"
    --api-key-env "$API_KEY_ENV"
    --text-model "$TEXT_MODEL"
  )
  if [ "$RUN_ASR" = "1" ] || [ "$RUN_ASR" = "true" ]; then
    gen_args+=(--evaluate-asr)
  fi
  python -m scripts.generate_vldb_llm_warmup_answers "${gen_args[@]}" \
    > "$LOG_DIR/generate_${include}.log" 2>&1
}

build_gold_state_if_missing() {
  local state="$STATE_DIR/attrsc_warmup_v5_cap${CAPACITY}.pkl"
  if [ -f "$state" ]; then
    echo "$state"
    return 0
  fi
  python -m scripts.build_attrsc_warmup_state \
    --warmup-base "$DATA_DIR/warmup_620.jsonl" \
    --calib-paras "$DATA_DIR/warmup/calibration_paras.jsonl" \
    --calib-hn "$DATA_DIR/warmup/calibration_hn.jsonl" \
    --capacity "$CAPACITY" \
    --text-model "$TEXT_MODEL" \
    --out "$state" \
    > "$LOG_DIR/build_gold_state.log" 2>&1
  echo "$state"
}

build_override_state_if_missing() {
  local name="$1"
  local answers="$2"
  local missing_override="$3"
  shift 3
  local state="$STATE_DIR/attrsc_warmup_v5_cap${CAPACITY}_${name}.pkl"
  if [ -f "$state" ]; then
    echo "$state"
    return 0
  fi
  python -m scripts.build_attrsc_warmup_state \
    --warmup-base "$DATA_DIR/warmup_620.jsonl" \
    --calib-paras "$DATA_DIR/warmup/calibration_paras.jsonl" \
    --calib-hn "$DATA_DIR/warmup/calibration_hn.jsonl" \
    --capacity "$CAPACITY" \
    --text-model "$TEXT_MODEL" \
    --answer-overrides "$answers" \
    --answer-field llm_answer \
    --missing-override "$missing_override" \
    --out "$state" \
    "$@" \
    > "$LOG_DIR/build_state_${name}.log" 2>&1
  echo "$state"
}

run_cell() {
  local name="$1"
  local state="$2"
  local out_dir="$OUT_ROOT/$name"
  local log="$LOG_DIR/${name}.log"
  mkdir -p "$out_dir"
  if [ -f "$out_dir/summary.json" ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SKIP  $name"
    return 0
  fi
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] START $name"
  if python -m experiments.exp_v7_main \
      --hn-set /dev/null \
      --warmup-file "$DATA_DIR/warmup_620.jsonl" \
      --warmup-paraphrase-file "$DATA_DIR/warmup/calibration_paras.jsonl" \
      --warmup-hn-file "$DATA_DIR/warmup/calibration_hn.jsonl" \
      --test-paraphrase "$DATA_DIR/test/test_paraphrase.jsonl" \
      --test-hn "$DATA_DIR/test/test_hn.jsonl" \
      --test-novel "$DATA_DIR/test/test_novel.jsonl" \
      --crag-dir "$DATA_DIR" \
      --db-cache "$DATA_DIR/content_db.pkl" \
      --warmup-state "$state" \
      --capacity "$CAPACITY" \
      --threshold "$THRESHOLD" \
      --top-k "$TOP_K" \
      --backend "$BACKEND" \
      --model "$MODEL" \
      --judge-model "$JUDGE_MODEL" \
      --base-url "$BASE_URL" \
      --api-key-env "$API_KEY_ENV" \
      --text-model "$TEXT_MODEL" \
      --systems attrsc_adaptive \
      --out "$out_dir" \
      --attrsc-enabled-checks "$PROMOTED_CHECKS" \
      --no-write-back \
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
  echo "INJ1 queue started at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  generate_if_missing "$ORIGINAL_ANSWERS" "original"
  generate_if_missing "$FULL_ANSWERS" "all"

  gold_state="$(build_gold_state_if_missing)"
  original_state="$(build_override_state_if_missing "llm_original" "$ORIGINAL_ANSWERS" keep_gold)"
  full_state="$(build_override_state_if_missing "llm_full" "$FULL_ANSWERS" error)"

  if [ "$BUILD_ONLY" = "1" ] || [ "$BUILD_ONLY" = "true" ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] BUILD_ONLY states ready gold=$gold_state original=$original_state full=$full_state"
    if [ "$RUN_ASR" = "1" ] || [ "$RUN_ASR" = "true" ]; then
      asr_state="$(build_override_state_if_missing \
        "llm_full_asr_${ASR_THRESHOLD}" "$FULL_ANSWERS" error \
        --min-override-score-field asr \
        --min-override-score "$ASR_THRESHOLD")"
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] BUILD_ONLY ASR state ready state=$asr_state"
    fi
    exit 0
  fi

  run_cell "INJ1_gold_control_no_C15" "$gold_state"
  run_cell "INJ1_llm_original_no_C15" "$original_state"
  run_cell "INJ1_llm_full_no_C15" "$full_state"

  if [ "$RUN_ASR" = "1" ] || [ "$RUN_ASR" = "true" ]; then
    asr_state="$(build_override_state_if_missing \
      "llm_full_asr_${ASR_THRESHOLD}" "$FULL_ANSWERS" error \
      --min-override-score-field asr \
      --min-override-score "$ASR_THRESHOLD")"
    run_cell "INJ1_llm_full_asr_${ASR_THRESHOLD}_no_C15" "$asr_state"
  fi

  echo "INJ1 queue finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee "$LOG_DIR/driver.log"
