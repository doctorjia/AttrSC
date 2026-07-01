#!/usr/bin/env bash
# DS1 domain-shift queue for CRAG Repeat v2 / VLDB.
#
# Materializes domain-filtered data if needed, builds one warmup state per
# variant, and runs attrsc_adaptive on the matching target-domain test rows.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
SPLIT_DIR="${SPLIT_DIR:-cache/crag_repeat_v2/domain_shift}"
STATE_DIR="${STATE_DIR:-cache/crag_repeat_v2/domain_shift_states}"
OUT_ROOT="${OUT_ROOT:-results/vldb_ablation/domain_shift_full_gpt}"
LOG_DIR="${LOG_DIR:-logs/vldb_ablation/domain_shift_full_gpt}"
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
INCLUDE_PAIRWISE="${INCLUDE_PAIRWISE:-0}"
VARIANTS="${VARIANTS:-}"
BUILD_ONLY="${BUILD_ONLY:-0}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "$SPLIT_DIR" "$STATE_DIR" "$OUT_ROOT" "$LOG_DIR"

if [ ! -f "$SPLIT_DIR/manifest.json" ]; then
  materialize_args=(--data-dir "$DATA_DIR" --out-dir "$SPLIT_DIR")
  if [ "$INCLUDE_PAIRWISE" = "1" ] || [ "$INCLUDE_PAIRWISE" = "true" ]; then
    materialize_args+=(--include-pairwise)
  fi
  python -m scripts.materialize_vldb_domain_shift "${materialize_args[@]}" \
    > "$LOG_DIR/materialize.log" 2>&1
fi

if [ -n "$VARIANTS" ]; then
  read -r -a VARIANT_LIST <<< "$VARIANTS"
else
  mapfile -t VARIANT_LIST < <(
    python - "$SPLIT_DIR/manifest.json" <<'PY'
import json, sys
for row in json.load(open(sys.argv[1])):
    print(row["variant"])
PY
  )
fi

build_state_if_missing() {
  local variant="$1"
  local variant_dir="$SPLIT_DIR/$variant"
  local state="$STATE_DIR/${variant}_cap${CAPACITY}.pkl"
  if [ -f "$state" ]; then
    echo "$state"
    return 0
  fi
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] BUILD state variant=$variant -> $state" >&2
  python -m scripts.build_attrsc_warmup_state \
    --warmup-base "$variant_dir/warmup_620.jsonl" \
    --calib-paras "$variant_dir/warmup/calibration_paras.jsonl" \
    --calib-hn "$variant_dir/warmup/calibration_hn.jsonl" \
    --capacity "$CAPACITY" \
    --text-model "$TEXT_MODEL" \
    --out "$state" \
    > "$LOG_DIR/build_state_${variant}.log" 2>&1
  echo "$state"
}

run_variant() {
  local variant="$1"
  local variant_dir="$SPLIT_DIR/$variant"
  local state="$2"
  local out_dir="$OUT_ROOT/$variant"
  local log="$LOG_DIR/${variant}.log"
  mkdir -p "$out_dir"
  if [ -f "$out_dir/summary.json" ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SKIP  $variant"
    return 0
  fi
  while python - "$out_dir" <<'PY'
import os
import sys

target = os.path.normpath(sys.argv[1])
for pid in os.listdir("/proc"):
    if not pid.isdigit() or pid == str(os.getpid()):
        continue
    try:
        raw = open(f"/proc/{pid}/cmdline", "rb").read()
    except OSError:
        continue
    if not raw:
        continue
    parts = [p.decode("utf-8", "replace") for p in raw.split(b"\0") if p]
    if "experiments.exp_v7_main" not in " ".join(parts):
        continue
    for idx, part in enumerate(parts[:-1]):
        if part == "--out" and os.path.normpath(parts[idx + 1]) == target:
            sys.exit(0)
sys.exit(1)
PY
  do
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] WAIT  $variant existing exp_v7_main still owns $out_dir"
    sleep 60
    if [ -f "$out_dir/summary.json" ]; then
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SKIP  $variant"
      return 0
    fi
  done
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] START $variant"
  if python -m experiments.exp_v7_main \
      --hn-set /dev/null \
      --warmup-file "$variant_dir/warmup_620.jsonl" \
      --warmup-paraphrase-file "$variant_dir/warmup/calibration_paras.jsonl" \
      --warmup-hn-file "$variant_dir/warmup/calibration_hn.jsonl" \
      --test-paraphrase "$variant_dir/test/test_paraphrase.jsonl" \
      --test-hn "$variant_dir/test/test_hn.jsonl" \
      --test-novel "$variant_dir/test/test_novel.jsonl" \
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
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] DONE  $variant exit=0"
    return 0
  else
    local code=$?
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] FAIL  $variant exit=$code"
    return "$code"
  fi
}

{
  echo "DS1 queue started at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "Variants: ${VARIANT_LIST[*]}"
  for variant in "${VARIANT_LIST[@]}"; do
    state="$(build_state_if_missing "$variant")"
    if [ "$BUILD_ONLY" = "1" ] || [ "$BUILD_ONLY" = "true" ]; then
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] BUILD_ONLY state ready variant=$variant state=$state"
      continue
    fi
    run_variant "$variant" "$state"
  done
  echo "DS1 queue finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee "$LOG_DIR/driver.log"
