#!/usr/bin/env bash
# Reviewer-critical MB1 + ENC2 matched baseline queue.
#
# Runs the same capacity, warmup protocol, encoder, validation split, and
# original-only AttrSC state across the direct offline gates requested by the
# review: tuned global threshold, typed fixed Tier-2 threshold, budget AttrSC,
# no-typed residual estimator, and supervised logistic gate.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
OUT_ROOT="${OUT_ROOT:-results/vldb_ablation/matched_baselines}"
LOG_DIR="${LOG_DIR:-logs/vldb_ablation/matched_baselines}"
CAPACITY="${CAPACITY:-620}"
ENCODERS="${ENCODERS:-BAAI/bge-base-en-v1.5 sentence-transformers/paraphrase-albert-small-v2}"
ALPHA_SYS="${ALPHA_SYS:-0.01,0.03,0.05,0.10}"
FIXED_THRESHOLD="${FIXED_THRESHOLD:-0.85}"
PROMOTED_CHECKS="${PROMOTED_CHECKS:-C1.1,C1.2,C1.3,C1.4,C1.6}"
SOURCE_SPLIT="${SOURCE_SPLIT:-by-src-qid}"
CALIB_SOURCE_FRAC="${CALIB_SOURCE_FRAC:-0.5}"

mkdir -p "$OUT_ROOT" "$LOG_DIR"

run_budget_cell() {
  local name="$1"
  local text_model="$2"
  local state="$3"
  local out_dir="$OUT_ROOT/$name"
  local log="$LOG_DIR/${name}.log"
  mkdir -p "$out_dir"
  if [ -f "$out_dir/summary.json" ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SKIP  $name"
    return 0
  fi
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] START $name"
  if python -m experiments.exp_vldb_budget_calibration \
      --data-dir "$DATA_DIR" \
      --warmup-state "$state" \
      --capacity "$CAPACITY" \
      --text-model "$text_model" \
      --alpha-sys "$ALPHA_SYS" \
      --fixed-threshold "$FIXED_THRESHOLD" \
      --enabled-checks "$PROMOTED_CHECKS" \
      --source-split "$SOURCE_SPLIT" \
      --calib-source-frac "$CALIB_SOURCE_FRAC" \
      --out "$out_dir" \
      > "$log" 2>&1; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] DONE  $name exit=0"
    return 0
  else
    local code=$?
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] FAIL  $name exit=$code"
    return "$code"
  fi
}

sanitize_model() {
  echo "$1" | tr '/.' '__'
}

{
  echo "Matched baseline queue started at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  for enc in $ENCODERS; do
    enc_id="$(sanitize_model "$enc")"
    state="cache/attrsc_warmup_v5_cap${CAPACITY}_${enc_id}_original_only.pkl"
    if [ ! -f "$state" ]; then
      python -m scripts.build_attrsc_warmup_state \
        --warmup-base "$DATA_DIR/warmup_620.jsonl" \
        --original-only \
        --capacity "$CAPACITY" \
        --text-model "$enc" \
        --out "$state" \
        > "$LOG_DIR/build_state_${enc_id}.log" 2>&1
    fi

    run_budget_cell "${enc_id}_matched_offline_budget" "$enc" "$state"
  done
  echo "Matched baseline queue finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee "$LOG_DIR/driver.log"
