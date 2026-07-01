#!/usr/bin/env bash
# CAP2 larger-cache-capacity queue for CRAG Repeat v2 / VLDB.
#
# For each capacity, build a matching AttrSC warmup state when missing, then run:
#   1. no-write-back sanity control
#   2. ASR-gated write-back with lookup-aligned eviction
#
# Existing summary.json files are skipped, so this queue is safe to resume.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
STATE_DIR="${STATE_DIR:-cache}"
OUT_ROOT="${OUT_ROOT:-results/vldb_ablation/cap2_full_gpt}"
LOG_DIR="${LOG_DIR:-logs/vldb_ablation/cap2_full_gpt}"
CAPACITIES="${CAPACITIES:-620 800 1000 1240 1983 4000}"
THRESHOLD="${THRESHOLD:-0.85}"
TOP_K="${TOP_K:-8}"
BACKEND="${BACKEND:-openai_compat}"
MODEL="${MODEL:-gpt-4.1-mini}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4.1-mini}"
BASE_URL="${BASE_URL:-https://api.openai.com/v1}"
API_KEY_ENV="${API_KEY_ENV:-OPENAI_API_KEY}"
TEXT_MODEL="${TEXT_MODEL:-BAAI/bge-base-en-v1.5}"
PROMOTED_CHECKS="${PROMOTED_CHECKS:-C1.1,C1.2,C1.3,C1.4,C1.6}"
ASR_THRESHOLD="${ASR_THRESHOLD:-0.70}"
BUILD_ONLY="${BUILD_ONLY:-0}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "$OUT_ROOT" "$LOG_DIR" "$STATE_DIR"

build_state_if_missing() {
  local cap="$1"
  local state="$STATE_DIR/attrsc_warmup_v5_cap${cap}.pkl"
  if [ -f "$state" ]; then
    echo "$state"
    return 0
  fi
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] BUILD state cap=$cap -> $state" >&2
  python -m scripts.build_attrsc_warmup_state \
    --warmup-base "$DATA_DIR/warmup_620.jsonl" \
    --calib-paras "$DATA_DIR/warmup/calibration_paras.jsonl" \
    --calib-hn "$DATA_DIR/warmup/calibration_hn.jsonl" \
    --capacity "$cap" \
    --text-model "$TEXT_MODEL" \
    --out "$state" \
    > "$LOG_DIR/build_state_cap${cap}.log" 2>&1
  echo "$state"
}

run_cell() {
  local name="$1"
  local cap="$2"
  local state="$3"
  shift 3
  local out_dir="$OUT_ROOT/$name"
  local log="$LOG_DIR/${name}.log"
  mkdir -p "$out_dir"
  if [ -f "$out_dir/summary.json" ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SKIP  $name"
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
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] WAIT  $name existing exp_v7_main still owns $out_dir"
    sleep 60
    if [ -f "$out_dir/summary.json" ]; then
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SKIP  $name"
      return 0
    fi
  done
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
      --capacity "$cap" \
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
  echo "CAP2 queue started at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  for cap in $CAPACITIES; do
    state="$(build_state_if_missing "$cap")"
    if [ "$BUILD_ONLY" = "1" ] || [ "$BUILD_ONLY" = "true" ]; then
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] BUILD_ONLY state ready cap=$cap state=$state"
      continue
    fi
    run_cell "CAP2_cap${cap}_wb_off_no_C15" "$cap" "$state" \
      --no-write-back
    run_cell "CAP2_cap${cap}_wb_asr_${ASR_THRESHOLD}_lookup_no_C15" "$cap" "$state" \
      --write-back \
      --attrsc-write-back-mode asr \
      --attrsc-write-back-threshold "$ASR_THRESHOLD" \
      --attrsc-eviction-policy lookup_aligned
  done
  echo "CAP2 queue finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee "$LOG_DIR/driver.log"
