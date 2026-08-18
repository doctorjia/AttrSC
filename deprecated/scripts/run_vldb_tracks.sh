#!/usr/bin/env bash
# TRK1/TRK2 split evaluation.
#
# Track A: oracle-answer cache-decision evaluation (no LLM generation in replay).
# Track B: end-to-end stream evaluation with generation and write-back.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
OUT_ROOT="${OUT_ROOT:-results/vldb_ablation/tracks}"
LOG_DIR="${LOG_DIR:-logs/vldb_ablation/tracks}"
CAPACITY="${CAPACITY:-620}"
TEXT_MODEL="${TEXT_MODEL:-BAAI/bge-base-en-v1.5}"
BACKEND="${BACKEND:-openai_compat}"
MODEL="${MODEL:-gpt-4.1-mini}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4.1-mini}"
BASE_URL="${BASE_URL:-https://api.openai.com/v1}"
API_KEY_ENV="${API_KEY_ENV:-OPENAI_API_KEY}"
TOP_K="${TOP_K:-8}"
PROMOTED_CHECKS="${PROMOTED_CHECKS:-C1.1,C1.2,C1.3,C1.4,C1.6}"
TRACK_B_STATE="${TRACK_B_STATE:-cache/attrsc_warmup_v5_cap${CAPACITY}_llm_full.pkl}"
TRACK_B_WRITE_BACK_MODE="${TRACK_B_WRITE_BACK_MODE:-asr}"
TRACK_B_ASR="${TRACK_B_ASR:-0.70}"
RUN_TRACK_A="${RUN_TRACK_A:-1}"
RUN_TRACK_B="${RUN_TRACK_B:-1}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "$OUT_ROOT" "$LOG_DIR"

if [ "$RUN_TRACK_A" = "1" ] || [ "$RUN_TRACK_A" = "true" ]; then
  TRACK_A_STATE="cache/attrsc_warmup_v5_cap${CAPACITY}_original_only.pkl"
  if [ ! -f "$TRACK_A_STATE" ]; then
    python -m scripts.build_attrsc_warmup_state \
      --warmup-base "$DATA_DIR/warmup_620.jsonl" \
      --original-only \
      --capacity "$CAPACITY" \
      --text-model "$TEXT_MODEL" \
      --out "$TRACK_A_STATE" \
      > "$LOG_DIR/build_trackA_state.log" 2>&1
  fi

  if [ -f "$OUT_ROOT/trackA_oracle_cache_decision/summary.json" ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SKIP  Track A oracle cache-decision"
  else
    python -m experiments.exp_vldb_budget_calibration \
      --data-dir "$DATA_DIR" \
      --warmup-state "$TRACK_A_STATE" \
      --capacity "$CAPACITY" \
      --text-model "$TEXT_MODEL" \
      --enabled-checks "$PROMOTED_CHECKS" \
      --out "$OUT_ROOT/trackA_oracle_cache_decision" \
      > "$LOG_DIR/trackA.log" 2>&1
  fi
fi

if [ "$RUN_TRACK_B" != "1" ] && [ "$RUN_TRACK_B" != "true" ]; then
  echo "Track evaluation complete under $OUT_ROOT (Track B skipped)"
  exit 0
fi

if [ ! -f "$TRACK_B_STATE" ]; then
  echo "ERROR: Track B state missing: $TRACK_B_STATE" >&2
  echo "Build it with scripts/run_vldb_inj1_ablation.sh or pass TRACK_B_STATE=..." >&2
  exit 1
fi

TRACK_B_OUT="$OUT_ROOT/trackB_stream_llm_writeback"
if [ -f "$TRACK_B_OUT/summary.json" ]; then
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SKIP  Track B stream write-back"
else
  python -m experiments.exp_v7_main \
    --hn-set /dev/null \
    --warmup-file "$DATA_DIR/warmup_620.jsonl" \
    --warmup-paraphrase-file "$DATA_DIR/warmup/calibration_paras.jsonl" \
    --warmup-hn-file "$DATA_DIR/warmup/calibration_hn.jsonl" \
    --test-paraphrase "$DATA_DIR/test/test_paraphrase.jsonl" \
    --test-hn "$DATA_DIR/test/test_hn.jsonl" \
    --test-novel "$DATA_DIR/test/test_novel.jsonl" \
    --crag-dir "$DATA_DIR" \
    --db-cache "$DATA_DIR/content_db.pkl" \
    --warmup-state "$TRACK_B_STATE" \
    --capacity "$CAPACITY" \
    --threshold 0.85 \
    --top-k "$TOP_K" \
    --backend "$BACKEND" \
    --model "$MODEL" \
    --judge-model "$JUDGE_MODEL" \
    --base-url "$BASE_URL" \
    --api-key-env "$API_KEY_ENV" \
    --text-model "$TEXT_MODEL" \
    --systems attrsc_adaptive \
    --out "$TRACK_B_OUT" \
    --attrsc-enabled-checks "$PROMOTED_CHECKS" \
    --write-back \
    --attrsc-write-back-mode "$TRACK_B_WRITE_BACK_MODE" \
    --attrsc-write-back-threshold "$TRACK_B_ASR" \
    > "$LOG_DIR/trackB.log" 2>&1
fi

if [ -f "$TRACK_B_OUT/trackB_diagnostics.json" ]; then
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SKIP  Track B diagnostics"
else
  python -m scripts.diagnose_vldb_track_b \
    --per-query "$TRACK_B_OUT/attrsc_adaptive_per_query.jsonl" \
    --out "$TRACK_B_OUT/trackB_diagnostics.json" \
    > "$LOG_DIR/trackB_diagnostics.log" 2>&1
fi

echo "Track evaluation complete under $OUT_ROOT"
