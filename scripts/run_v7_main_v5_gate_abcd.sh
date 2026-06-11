#!/usr/bin/env bash
# v7 main v5 with A-D gate improvements (full eval: paraphrase + hn + novel):
#   - answer_head gate (Category A: nominal predicate)
#   - polar_tokens gate (Category B/D: finance-metric + polarity flip)
#   - Jaccard threshold 0.25 → 0.40 (Category B: object/topic swap)
#   - _build_attrhc_entry now sets predicate/has_deictic/content_tokens/polar_tokens/answer_head
set -euo pipefail

cd "$(dirname "$0")/.."

OUT_DIR="results/v7_main_v5_gate_abcd"
LOG_DIR="logs/v7_main_v5_gate_abcd"
mkdir -p "$OUT_DIR" "$LOG_DIR"

LOG="$LOG_DIR/run.log"
echo "Output: $OUT_DIR"
echo "Log:    $LOG"

nohup python -m experiments.exp_v7_main \
  --hn-set cache/crag_balanced/v7_test.jsonl \
  --warmup-file cache/crag_balanced/warmup_200.jsonl \
  --test-paraphrase cache/crag_balanced_v2/test/test_paraphrase.jsonl \
  --test-hn cache/crag_balanced_v2/test/test_hn.jsonl \
  --test-novel cache/crag_balanced_v2/test/test_novel.jsonl \
  --out "$OUT_DIR" \
  --systems attrhc_adaptive_v5 \
  > "$LOG" 2>&1 &
PID=$!
echo "Launched PID $PID"
echo "Monitor: tail -30 $LOG"
echo "Stop:    kill $PID"
echo ""
echo "Expected wall time: ~15 min (954 queries)"
