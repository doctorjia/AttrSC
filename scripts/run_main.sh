#!/usr/bin/env bash
# Primary AttrSC comparison on the local MS MARCO workload.
# CRAG Repeat v2 remains available separately through run_vldb_main.sh.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/ms_marco}"
DB_CACHE="${DB_CACHE:-$DATA_DIR/content_db.pkl}"
OUT_DIR="${OUT_DIR:-results/main_msmarco}"
LOG_DIR="${LOG_DIR:-logs/main_msmarco}"
CAPACITY="${CAPACITY:-200}"
TOP_K="${TOP_K:-8}"
THRESHOLD="${THRESHOLD:-0.85}"
BACKEND="${BACKEND:-openai_compat}"
MODEL="${MODEL:-gpt-4.1-mini}"
BASE_URL="${BASE_URL:-https://api.openai.com/v1}"
API_KEY_ENV="${API_KEY_ENV:-OPENAI_API_KEY}"
TEXT_MODEL="${TEXT_MODEL:-BAAI/bge-base-en-v1.5}"

mkdir -p "$OUT_DIR" "$LOG_DIR"

for file in "$DATA_DIR/warmup.jsonl" "$DATA_DIR/test.jsonl"; do
  if [[ ! -f "$file" ]]; then
    echo "ERROR: required MS MARCO artifact missing: $file" >&2
    echo "Run the MS MARCO preparation commands in README.md first." >&2
    exit 1
  fi
done

CONFIG_ARGS=()
if [[ -n "${SYSTEMS:-}" ]]; then
  read -r -a SYSTEM_LIST <<< "$SYSTEMS"
  CONFIG_ARGS=(--configs "${SYSTEM_LIST[@]}")
fi

LOG="$LOG_DIR/main.log"
PID_FILE="$LOG_DIR/main.pid"

nohup python -m experiments.exp_msmarco_balanced \
  --balanced-dir "$DATA_DIR" \
  --db-cache "$DB_CACHE" \
  --capacity "$CAPACITY" \
  --top-k "$TOP_K" \
  --gptcache-threshold "$THRESHOLD" \
  --backend "$BACKEND" \
  --model "$MODEL" \
  --base-url "$BASE_URL" \
  --api-key-env "$API_KEY_ENV" \
  --text-model "$TEXT_MODEL" \
  --out "$OUT_DIR" \
  "${CONFIG_ARGS[@]}" \
  "$@" \
  > "$LOG" 2>&1 &

PID=$!
echo "$PID" > "$PID_FILE"
echo "Launched MS MARCO main run as PID $PID"
echo "Monitor: tail -f $LOG"
