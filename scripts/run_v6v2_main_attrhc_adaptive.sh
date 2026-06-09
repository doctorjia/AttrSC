#!/usr/bin/env bash
# Plan B: re-run ONLY attrhc_adaptive after Fix 1+2 are applied.
# Pre-existing per_query.jsonl has been removed; other 11 systems are
# untouched (their per_query.jsonl + summary.json still exist).
#
# Expected wall time: ~12 min (1 system × 954 test queries, 1983 warmup).
set -euo pipefail

cd "$(dirname "$0")/.."

OUT_DIR="results/v6_v2_main"
LOG_DIR="logs/v6_v2_main"
mkdir -p "$LOG_DIR"

LOG="$LOG_DIR/attrhc_adaptive_rerun.log"
PID_FILE="$LOG_DIR/attrhc_adaptive_rerun.pid"
echo "Output: $OUT_DIR/attrhc_adaptive_per_query.jsonl"
echo "Log:    $LOG"

# Pre-flight: confirm Fix 1+2 are applied (cheap grep)
if ! grep -q 'class_weight="balanced"' attrhc/cache/online_learner.py; then
  echo "ERROR: Fix 2 (class_weight=balanced) not found in online_learner.py" >&2
  exit 1
fi
if ! grep -q 'unconditional positive feedback' experiments/exp_msmarco_balanced.py; then
  echo "ERROR: Fix 1 (unconditional HIT feedback) not found in exp_msmarco_balanced.py" >&2
  exit 1
fi

# Launch: only attrhc_adaptive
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
  --systems attrhc_adaptive \
  > "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
echo "Launched PID $PID"
echo "Monitor: tail -f $LOG"
echo "Stop:    kill -TERM $PID  (or kill \$(cat $PID_FILE))"
echo ""
echo "Expected wall time: ~12 min"
