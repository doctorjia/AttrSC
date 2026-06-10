#!/usr/bin/env bash
# Run ONLY attrhc_adaptive_v5 on the v7 main test set.
# τ(e,q) = τ_base + α·Ψ_exp + β·V(e)·(1-A_exp(q)), no online learning.
#
# Expected wall time: ~8 min (1 system × 954 test queries, no LLM on HITs)
set -euo pipefail

cd "$(dirname "$0")/.."

OUT_DIR="results/v7_main_v5"
LOG_DIR="logs/v7_main_v5"
mkdir -p "$LOG_DIR"

LOG="$LOG_DIR/attrhc_adaptive_v5.log"
PID_FILE="$LOG_DIR/attrhc_adaptive_v5.pid"
echo "Output: $OUT_DIR/attrhc_adaptive_v5_per_query.jsonl"
echo "Log:    $LOG"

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
  --systems attrhc_adaptive_v5 \
  > "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
echo "Launched PID $PID"
echo "Monitor: tail -f $LOG"
echo "Stop:    kill \$(cat $PID_FILE)"
echo ""
echo "Expected wall time: ~8 min"
