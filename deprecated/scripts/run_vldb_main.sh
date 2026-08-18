#!/usr/bin/env bash
# Run AttrSC + baselines on the CRAG Repeat v2 / VLDB dataset.
#
# Defaults run the current VLDB main systems wired into experiments.exp_v7_main.
# Deprecated adaptive ablations can still be run explicitly via SYSTEMS. To run a subset:
#   SYSTEMS="attrsc_off attrsc_static attrsc_adaptive gptcache_on vcache_static" \
#     bash scripts/run_vldb_main.sh
#
# To run all systems EXCEPT a few baselines (e.g. skip the expensive judge-LLM ones):
#   EXCLUDE_SYSTEMS="cortex krites gencache" bash scripts/run_vldb_main.sh
#
# SYSTEMS and EXCLUDE_SYSTEMS compose: SYSTEMS is the whitelist, EXCLUDE_SYSTEMS
# is then subtracted from it. Pass space-separated names; both flags are optional.
#
# Other useful overrides:
#   OUT_DIR=results/vldb_main_smoke TOP_K=8 CAPACITY=620 bash scripts/run_vldb_main.sh
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
WARMUP_STATE="${WARMUP_STATE:-cache/attrsc_warmup_v5_cap620.pkl}"
OUT_DIR="${OUT_DIR:-results/vldb_main}"
LOG_DIR="${LOG_DIR:-logs/vldb_main}"
CAPACITY="${CAPACITY:-620}"
THRESHOLD="${THRESHOLD:-0.85}"
TOP_K="${TOP_K:-8}"
BACKEND="${BACKEND:-openai_compat}"
MODEL="${MODEL:-gpt-4.1-mini}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4.1-mini}"
BASE_URL="${BASE_URL:-https://api.openai.com/v1}"
API_KEY_ENV="${API_KEY_ENV:-OPENAI_API_KEY}"
TEXT_MODEL="${TEXT_MODEL:-BAAI/bge-base-en-v1.5}"
ATTRSC_WRITE_BACK="${ATTRSC_WRITE_BACK:-0}"

mkdir -p "$OUT_DIR" "$LOG_DIR"

REQUIRED_FILES=(
  "$DATA_DIR/warmup_620.jsonl"
  "$DATA_DIR/warmup/calibration_paras.jsonl"
  "$DATA_DIR/warmup/calibration_hn.jsonl"
  "$DATA_DIR/test/test_paraphrase.jsonl"
  "$DATA_DIR/test/test_hn.jsonl"
  "$DATA_DIR/test/test_novel.jsonl"
  "$DATA_DIR/content_db.pkl"
  "$WARMUP_STATE"
)

for f in "${REQUIRED_FILES[@]}"; do
  if [[ ! -f "$f" ]]; then
    echo "ERROR: required file missing: $f" >&2
    echo "Build the VLDB dataset with scripts/run_v6v2_pipeline.sh and, if needed:" >&2
    echo "  python -m scripts.build_attrsc_warmup_state \\" >&2
    echo "    --warmup-base $DATA_DIR/warmup_620.jsonl \\" >&2
    echo "    --calib-paras $DATA_DIR/warmup/calibration_paras.jsonl \\" >&2
    echo "    --calib-hn $DATA_DIR/warmup/calibration_hn.jsonl \\" >&2
    echo "    --capacity $CAPACITY --out $WARMUP_STATE" >&2
    exit 1
  fi
done

# Default systems. Keep in sync with `default_systems` in
# experiments/exp_v7_main.py. Used when SYSTEMS is unset so the script can
# apply EXCLUDE_SYSTEMS against the canonical main set.
DEFAULT_SYSTEMS=(
  gptcache_off gptcache_on
  vcache_static vcache_verified
  gencache category_cache context_cache cortex krites
  attrsc_off attrsc_static attrsc_adaptive
)

SYSTEM_LIST=()
if [[ -n "${SYSTEMS:-}" ]]; then
  read -r -a SYSTEM_LIST <<< "$SYSTEMS"
else
  SYSTEM_LIST=("${DEFAULT_SYSTEMS[@]}")
fi

# Apply EXCLUDE_SYSTEMS (space-separated) as a blacklist on SYSTEM_LIST.
if [[ -n "${EXCLUDE_SYSTEMS:-}" ]]; then
  read -r -a EXCLUDE_LIST <<< "$EXCLUDE_SYSTEMS"
  filtered=()
  for sys in "${SYSTEM_LIST[@]}"; do
    skip=0
    for ex in "${EXCLUDE_LIST[@]}"; do
      [[ "$sys" == "$ex" ]] && { skip=1; break; }
    done
    (( skip == 0 )) && filtered+=("$sys")
  done
  SYSTEM_LIST=("${filtered[@]}")
fi

if [[ ${#SYSTEM_LIST[@]} -eq 0 ]]; then
  echo "ERROR: no systems left after applying SYSTEMS / EXCLUDE_SYSTEMS" >&2
  exit 1
fi

SYSTEM_ARGS=(--systems "${SYSTEM_LIST[@]}")
WRITE_BACK_ARGS=()
if [[ "$ATTRSC_WRITE_BACK" == "1" || "$ATTRSC_WRITE_BACK" == "true" ]]; then
  WRITE_BACK_ARGS=(--write-back)
else
  WRITE_BACK_ARGS=(--no-write-back)
fi

LOG="$LOG_DIR/main.log"
PID_FILE="$LOG_DIR/main.pid"

echo "Dataset: $DATA_DIR"
echo "Output:  $OUT_DIR"
echo "Log:     $LOG"
echo "Systems: ${SYSTEM_LIST[*]}"
echo "AttrSC write-back: $ATTRSC_WRITE_BACK"

nohup python -m experiments.exp_v7_main \
  --hn-set /dev/null \
  --warmup-file "$DATA_DIR/warmup_620.jsonl" \
  --warmup-paraphrase-file "$DATA_DIR/warmup/calibration_paras.jsonl" \
  --warmup-hn-file "$DATA_DIR/warmup/calibration_hn.jsonl" \
  --test-paraphrase "$DATA_DIR/test/test_paraphrase.jsonl" \
  --test-hn "$DATA_DIR/test/test_hn.jsonl" \
  --test-novel "$DATA_DIR/test/test_novel.jsonl" \
  --crag-dir "$DATA_DIR" \
  --db-cache "$DATA_DIR/content_db.pkl" \
  --warmup-state "$WARMUP_STATE" \
  --capacity "$CAPACITY" \
  --threshold "$THRESHOLD" \
  --top-k "$TOP_K" \
  --backend "$BACKEND" \
  --model "$MODEL" \
  --judge-model "$JUDGE_MODEL" \
  --base-url "$BASE_URL" \
  --api-key-env "$API_KEY_ENV" \
  --text-model "$TEXT_MODEL" \
  --out "$OUT_DIR" \
  "${SYSTEM_ARGS[@]}" \
  "${WRITE_BACK_ARGS[@]}" \
  "$@" \
  > "$LOG" 2>&1 &

PID=$!
echo "$PID" > "$PID_FILE"
echo "Launched PID $PID"
echo "Monitor: tail -f $LOG"
echo "Stop:    kill -TERM $PID  (or kill \$(cat $PID_FILE))"
