#!/usr/bin/env bash
# Run all 4 stages of v6-v2 data pipeline sequentially via nohup.
# Each stage writes its own log; re-runs are idempotent (skip-done by stage).
set -euo pipefail

cd "$(dirname "$0")/.."

OUT_BASE="results/v6_v2_main"
LOG_BASE="logs/v6_v2_main"
mkdir -p "$OUT_BASE" "$LOG_BASE"
echo "PIDs and logs in $LOG_BASE"

# Stage 0: decompose warmup
if [[ ! -f cache/crag_balanced_v2/warmup_attrs.jsonl ]]; then
  echo "=== Stage 0: decompose warmup ==="
  nohup python -m scripts.build_v6v2_attrs \
    > "$LOG_BASE/stage0.log" 2>&1 &
  wait $!
  echo "Stage 0 PID was $!"
else
  echo "Stage 0: warmup_attrs.jsonl exists, skipping"
fi

# Stage 1: build content DB
if [[ ! -f cache/crag_balanced_v2/content_db.pkl ]]; then
  echo "=== Stage 1: build content DB ==="
  nohup python -m scripts.build_v6v2_content_db \
    > "$LOG_BASE/stage1.log" 2>&1 &
  wait $!
  echo "Stage 1 PID was $!"
else
  echo "Stage 1: content_db.pkl exists, skipping"
fi

# Stage 2+3: data generation (one big run, all 5 modes)
echo "=== Stage 2+3: generate all 5 modes ==="
nohup python -m scripts.gen_v6v2_data \
  --out-dir cache/crag_balanced_v2 \
  --rpm 30 --sleep-s 2 \
  > "$LOG_BASE/stage23.log" 2>&1 &
GEN_PID=$!
echo "Generation PID: $GEN_PID"
echo "Tail: tail -f $LOG_BASE/stage23.log"

# Don't wait — fire-and-forget so user can monitor
echo "=== Pipeline launched, monitor via tail -f $LOG_BASE/stage23.log ==="
