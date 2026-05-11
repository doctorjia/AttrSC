#!/bin/bash
# Quick smoke test - run 10 instances of hotpotqa to verify setup works
# Usage: ./run_test.sh

set -e

OUT_DIR="results/exp_test"
LOG_FILE="exp_test.log"

echo "[$(date)] Starting smoke test (10 hotpotqa instances)..."

export OPENAI_API_KEY="${OPENAI_API_KEY:-$(cat ~/.api_keys/deepseek 2>/dev/null || echo $OPENAI_API_KEY)}"

python -m experiments.exp1_e2e \
    --dataset hotpotqa \
    --limit 10 \
    --cache on \
    --warmup 5 \
    --backend openai_compat \
    --model gpt-4o-mini \
    --base-url https://api.deepseek.com/v1 \
    --out "$OUT_DIR" \
    --encoder-type openai \
    --embedding-model text-embedding-3-small \
    --embedding-base-url https://api.openai.com/v1 \
    2>&1 | tee "$LOG_FILE"

echo "[$(date)] Smoke test complete. Check $OUT_DIR/exp1/hotpotqa/summary_on.json"