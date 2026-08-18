#!/usr/bin/env bash
# Run the VLDB AttrSC v5 Stage-A ablation replay in the background.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
WARMUP_STATE="${WARMUP_STATE:-cache/attrsc_warmup_v5_cap620.pkl}"
OUT_DIR="${OUT_DIR:-results/vldb_ablation/stageA_lookup_replay}"
LOG_DIR="${LOG_DIR:-logs/vldb_ablation}"
CAPACITY="${CAPACITY:-620}"
TEXT_MODEL="${TEXT_MODEL:-BAAI/bge-base-en-v1.5}"
ABLATION_GROUPS="${ABLATION_GROUPS:-T1 C1 T2 T3 G1}"

# The VLDB main runs already use this encoder locally. Keep the ablation replay
# offline so HuggingFace metadata probes do not stall under restricted network.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "$OUT_DIR" "$LOG_DIR"

REQUIRED_FILES=(
  "$DATA_DIR/test/test_paraphrase.jsonl"
  "$DATA_DIR/test/test_hn.jsonl"
  "$DATA_DIR/test/test_novel.jsonl"
  "$WARMUP_STATE"
)

for f in "${REQUIRED_FILES[@]}"; do
  if [[ ! -f "$f" ]]; then
    echo "ERROR: required file missing: $f" >&2
    exit 1
  fi
done

read -r -a GROUP_ARGS <<< "$ABLATION_GROUPS"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$LOG_DIR/stageA_lookup_replay_${STAMP}.log"
PID_FILE="$LOG_DIR/stageA_lookup_replay.pid"

echo "Dataset:      $DATA_DIR"
echo "Warmup state: $WARMUP_STATE"
echo "Output:       $OUT_DIR"
echo "Groups:       ${GROUP_ARGS[*]}"
echo "Log:          $LOG"

nohup python -m experiments.exp_vldb_attrsc_ablation \
  --data-dir "$DATA_DIR" \
  --warmup-state "$WARMUP_STATE" \
  --capacity "$CAPACITY" \
  --text-model "$TEXT_MODEL" \
  --out "$OUT_DIR" \
  --groups "${GROUP_ARGS[@]}" \
  "$@" \
  > "$LOG" 2>&1 &

PID=$!
echo "$PID" > "$PID_FILE"
echo "Launched PID $PID"
echo "Monitor: tail -f $LOG"
echo "PID file: $PID_FILE"
