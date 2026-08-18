#!/usr/bin/env bash
# Reviewer-critical HG1 hard-gate threshold sweep.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
OUT_DIR="${OUT_DIR:-results/vldb_ablation/hard_gate_sweep}"
LOG_DIR="${LOG_DIR:-logs/vldb_ablation/hard_gate_sweep}"
CAPACITY="${CAPACITY:-620}"
TEXT_MODEL="${TEXT_MODEL:-BAAI/bge-base-en-v1.5}"
STATE="${STATE:-cache/attrsc_warmup_v5_cap${CAPACITY}_original_only.pkl}"
PROMOTED_CHECKS="${PROMOTED_CHECKS:-C1.1,C1.2,C1.3,C1.4,C1.6}"
ALPHA_SYS="${ALPHA_SYS:-0.05}"
SOURCE_SPLIT="${SOURCE_SPLIT:-by-src-qid}"
CALIB_SOURCE_FRAC="${CALIB_SOURCE_FRAC:-0.5}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "$OUT_DIR" "$LOG_DIR"

if [ ! -f "$STATE" ]; then
  python -m scripts.build_attrsc_warmup_state \
    --warmup-base "$DATA_DIR/warmup_620.jsonl" \
    --original-only \
    --capacity "$CAPACITY" \
    --text-model "$TEXT_MODEL" \
    --out "$STATE" \
    > "$LOG_DIR/build_original_only_state.log" 2>&1
fi

python -m experiments.exp_vldb_hard_gate_sweep \
  --data-dir "$DATA_DIR" \
  --warmup-state "$STATE" \
  --capacity "$CAPACITY" \
  --text-model "$TEXT_MODEL" \
  --enabled-checks "$PROMOTED_CHECKS" \
  --alpha-sys "$ALPHA_SYS" \
  --source-split "$SOURCE_SPLIT" \
  --calib-source-frac "$CALIB_SOURCE_FRAC" \
  --out "$OUT_DIR" \
  > "$LOG_DIR/hard_gate_sweep.log" 2>&1

echo "Hard-gate sweep complete: $OUT_DIR/summary.json"
