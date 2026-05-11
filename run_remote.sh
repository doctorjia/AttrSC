#!/bin/bash
# Remote experiment runner for AttrHC
# Usage: ./run_remote.sh [--resume]

set -e

OUT_DIR="${OUT_DIR:-results/exp_batch}"
LOG_FILE="exp_batch.log"

echo "[$(date)] Starting AttrHC experiments..."
echo "Output directory: $OUT_DIR"
echo "Log file: $LOG_FILE"

# Check for required env vars
if [ -z "$OPENAI_API_KEY" ]; then
    echo "ERROR: OPENAI_API_KEY not set"
    exit 1
fi

# Build base command
CMD="python -m experiments.exp_batch \
    --backend openai_compat \
    --model gpt-4o-mini \
    --base-url https://api.deepseek.com/v1 \
    --out $OUT_DIR \
    --encoder-type openai \
    --embedding-model text-embedding-3-small \
    --embedding-base-url https://api.openai.com/v1"

# Add resume flag if requested
if [ "$1" = "--resume" ]; then
    CMD="$CMD --resume"
fi

# Run with nohup, logging to both file and console
nohup $CMD > >(tee -a "$LOG_FILE") 2>&1 &
PID=$!

echo "[$(date)] Experiment started in background with PID $PID"
echo "Monitor with: tail -f $LOG_FILE"
echo "Stop with: kill $PID"

# Wait for process and capture exit code
wait $PID
EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo "[$(date)] Experiments completed successfully"
else
    echo "[$(date)] Experiments failed with exit code $EXIT_CODE"
    echo "Check $LOG_FILE for details"
fi

exit $EXIT_CODE