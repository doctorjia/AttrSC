#!/usr/bin/env bash
# Run the v6 main v2 experiment: 12 baseline systems × 681 3-stratum test
# queries on the 1983-warmup v6-v2 dataset.
#
# Prerequisites (must exist on disk):
#   cache/crag_balanced_v2/warmup/calibration_paras.jsonl
#   cache/crag_balanced_v2/warmup/calibration_hn.jsonl
#   cache/crag_balanced_v2/test/test_paraphrase.jsonl
#   cache/crag_balanced_v2/test/test_hn.jsonl
#   cache/crag_balanced_v2/test/test_novel.jsonl
#   cache/crag_enriched_local.pkl  (ContentDB)
#
# If any v6-v2 data is missing, run scripts/run_v6v2_pipeline.sh first.
set -euo pipefail

cd "$(dirname "$0")/.."

OUT_DIR="${OUT_DIR:-results/v6_v2_main}"
LOG_DIR="logs/v6_v2_main"
mkdir -p "$OUT_DIR" "$LOG_DIR"

LOG="$LOG_DIR/main.log"
PID_FILE="$LOG_DIR/main.pid"
echo "Output: $OUT_DIR"
echo "Log:    $LOG"

# Wipe the per-stratum partition output? NO — preserve for resume; the
# exp_v7_main harness already supports per-config checkpointing via
# _run_with_checkpoint (skips configs whose summary.json exists).

# Cost guard: refuse to launch if v6-v2 data is missing.
for f in \
  cache/crag_balanced_v2/warmup/calibration_paras.jsonl \
  cache/crag_balanced_v2/warmup/calibration_hn.jsonl \
  cache/crag_balanced_v2/test/test_paraphrase.jsonl \
  cache/crag_balanced_v2/test/test_hn.jsonl \
  cache/crag_balanced_v2/test/test_novel.jsonl \
  cache/crag_enriched_local.pkl; do
  if [[ ! -f "$f" ]]; then
    echo "ERROR: required data file missing: $f" >&2
    echo "Run scripts/run_v6v2_pipeline.sh first." >&2
    exit 1
  fi
done

# Launch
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
  > "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
echo "Launched PID $PID"
echo "Monitor: tail -f $LOG"
echo "Stop:    kill -TERM $PID  (or kill \$(cat $PID_FILE))"
echo ""
echo "Expected wall time: 3-4 hours (12 systems × 681 test, single seed=42)"
