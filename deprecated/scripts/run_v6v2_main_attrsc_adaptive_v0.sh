#!/usr/bin/env bash
# Plan B: re-run ONLY deprecated attrsc_adaptive_v0 after Fix 1+2 are applied.
# Pre-existing per_query.jsonl has been removed; other 11 systems are
# untouched (their per_query.jsonl + summary.json still exist).
#
# Expected wall time: ~12 min (1 system × 954 test queries, 1983 warmup).
set -euo pipefail

cd "$(dirname "$0")/../.."

OUT_DIR="results/v6_v2_main"
LOG_DIR="logs/v6_v2_main"
mkdir -p "$LOG_DIR"

LOG="$LOG_DIR/attrsc_adaptive_v0_rerun.log"
PID_FILE="$LOG_DIR/attrsc_adaptive_v0_rerun.pid"
echo "Output: $OUT_DIR/attrsc_adaptive_v0_per_query.jsonl"
echo "Log:    $LOG"

# Pre-flight: confirm A+B are applied (cheap grep)
if ! grep -q 'class_weight={0: 3, 1: 1}' attrhc/cache/online_learner.py; then
  echo "ERROR: A (mild class_weight={0:3,1:1}) not found in online_learner.py" >&2
  exit 1
fi
if ! grep -q 'clip_hi' attrhc/cache/online_learner.py; then
  echo "ERROR: B (phi-conditional clip) not found in online_learner.py" >&2
  exit 1
fi

# Launch: only deprecated attrsc_adaptive_v0
nohup python -m experiments.exp_v7_main \
  --warmup-file cache/crag_balanced/warmup.jsonl \
  --warmup-paraphrase-file cache/crag_balanced_v2/warmup/calibration_paras.jsonl \
  --warmup-hn-file cache/crag_balanced_v2/warmup/calibration_hn.jsonl \
  --test-paraphrase cache/crag_balanced_v2/test/test_paraphrase.jsonl \
  --test-hn cache/crag_balanced_v2/test/test_hn.jsonl \
  --test-novel cache/crag_balanced_v2/test/test_novel.jsonl \
  --crag-dir cache/crag_balanced \
  --db-cache cache/crag_enriched_local.pkl \
  --capacity 200 \
  --threshold 0.85 \
  --top-k 8 \
  --backend openai_compat \
  --model gpt-4.1-mini \
  --judge-model gpt-4.1-mini \
  --out "$OUT_DIR" \
  --systems attrsc_adaptive_v0 \
  > "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
echo "Launched PID $PID"
echo "Monitor: tail -f $LOG"
echo "Stop:    kill -TERM $PID  (or kill \$(cat $PID_FILE))"
echo ""
echo "Expected wall time: ~12 min"
