#!/usr/bin/env bash
# Plan B (Path 1): re-run ONLY deprecated attrsc_adaptive_escalation after the
# selective LLM escalation feature is added.
#
# Same warmup + test files as the adaptive re-run so the warmup-derived
# learner statistics are comparable.
#
# Expected wall time: ~10 min (1 system × 954 test queries, ~100-150 LLM
# calls for the borderline zone).
set -euo pipefail

cd "$(dirname "$0")/../.."

OUT_DIR="results/v6_v2_main"
LOG_DIR="logs/v6_v2_main"
mkdir -p "$LOG_DIR"

LOG="$LOG_DIR/attrsc_adaptive_escalation_rerun.log"
PID_FILE="$LOG_DIR/attrsc_adaptive_escalation_rerun.pid"
echo "Output: $OUT_DIR/attrsc_adaptive_escalation_per_query.jsonl"
echo "Log:    $LOG"

# Pre-flight: confirm SelectiveLLMVerifier is wired in
if ! grep -q 'class SelectiveLLMVerifier' attrhc/verifier/aej.py; then
  echo "ERROR: SelectiveLLMVerifier not found in attrhc/verifier/aej.py" >&2
  exit 1
fi
if ! grep -q 'attrsc_adaptive_escalation' experiments/exp_v7_main.py; then
  echo "ERROR: attrsc_adaptive_escalation not wired in exp_v7_main.py" >&2
  exit 1
fi

# Launch: only attrsc_adaptive_escalation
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
  --systems attrsc_adaptive_escalation \
  --escalation-cos-min 0.85 \
  --escalation-cos-max 0.95 \
  --escalation-phi-attr-min 0.3 \
  --escalation-phi-attr-max 0.6 \
  > "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
echo "Launched PID $PID"
echo "Monitor: tail -f $LOG"
echo "Stop:    kill -TERM $PID  (or kill \$(cat $PID_FILE))"
echo ""
echo "Expected wall time: ~10 min"
