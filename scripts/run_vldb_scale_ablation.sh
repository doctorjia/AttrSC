#!/usr/bin/env bash
# SCALE1 cache-entry scale stress: 1e3 / 1e4 / 1e5 synthetic cache entries.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
STATE_DIR="${STATE_DIR:-cache/vldb_scale_states}"
OUT_ROOT="${OUT_ROOT:-results/vldb_ablation/scale_lookup}"
LOG_DIR="${LOG_DIR:-logs/vldb_ablation/scale_lookup}"
SCALES="${SCALES:-1000 10000 100000}"
TEXT_MODEL="${TEXT_MODEL:-BAAI/bge-base-en-v1.5}"
LIMIT="${LIMIT:-500}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "$STATE_DIR" "$OUT_ROOT" "$LOG_DIR"

{
  echo "SCALE1 queue started at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  for n in $SCALES; do
    state="$STATE_DIR/attrsc_synthetic_scale_${n}.pkl"
    if [ ! -f "$state" ]; then
      python -m scripts.build_vldb_scale_state \
        --db-cache "$DATA_DIR/content_db.pkl" \
        --target-entries "$n" \
        --text-model "$TEXT_MODEL" \
        --out "$state" \
        > "$LOG_DIR/build_${n}.log" 2>&1
    fi
    out_dir="$OUT_ROOT/scale_${n}"
    if [ -f "$out_dir/summary.json" ]; then
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SKIP lookup scale=$n"
      continue
    fi
    python -m experiments.exp_vldb_scale_lookup \
      --data-dir "$DATA_DIR" \
      --warmup-state "$state" \
      --text-model "$TEXT_MODEL" \
      --limit "$LIMIT" \
      --out "$out_dir" \
      > "$LOG_DIR/lookup_${n}.log" 2>&1
  done
  echo "SCALE1 queue finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee "$LOG_DIR/driver.log"
