#!/usr/bin/env bash
# HotpotQA full-dataset cache on/off comparison experiment
# Models: gpt-4o-mini (generation) + text-embedding-3-small (embedding)
# Run both jobs in background with nohup; logs go to results/logs/

set -euo pipefail

OUTDIR="results/exp1/hotpotqa_gpt4omini_full"
LOGDIR="results/logs"
mkdir -p "$OUTDIR" "$LOGDIR"

# ── Shared parameters ────────────────────────────────────────────────────────
DATASET="hotpotqa"
LIMIT=7405                     # full dataset
TOP_K=12                       # larger k for better recall
WINDOW=100
BACKEND="openai_compat"
MODEL="gpt-4o-mini"
BASE_URL="https://api.openai.com/v1"
API_KEY_ENV="OPENAI_API_KEY"
ENCODER_TYPE="openai"
EMB_MODEL="text-embedding-3-small"
EMB_API_KEY_ENV="OPENAI_API_KEY"
EMB_BASE_URL="https://api.openai.com/v1"
CAPACITY=2000
WARMUP=1000
WARMUP_SPLIT=0.15              # 15% held-out warmup set, fair accuracy comparison

# ── Cache-on: precision-preserving thresholds ────────────────────────────────
# sim-threshold 0.85 : stricter sub-goal matching, fewer but more accurate hits
# min-serve-confidence 0.65 : only serve entries with established confidence
# write-back-threshold 0.75 : only cache high-quality answers
SIM_THRESH=0.85
MIN_CONF=0.65
WB_THRESH=0.75

COMMON_ARGS=(
  --dataset "$DATASET"
  --limit "$LIMIT"
  --top-k "$TOP_K"
  --backend "$BACKEND"
  --model "$MODEL"
  --base-url "$BASE_URL"
  --api-key-env "$API_KEY_ENV"
  --encoder-type "$ENCODER_TYPE"
  --embedding-model "$EMB_MODEL"
  --embedding-api-key-env "$EMB_API_KEY_ENV"
  --embedding-base-url "$EMB_BASE_URL"
  --window-size "$WINDOW"
  --out "$OUTDIR"
)

echo "=== Starting cache-ON job ==="
nohup python -m experiments.exp1_e2e \
  "${COMMON_ARGS[@]}" \
  --cache on \
  --capacity "$CAPACITY" \
  --warmup "$WARMUP" \
  --warmup-strategy direct_gold \
  --warmup-split "$WARMUP_SPLIT" \
  --sim-threshold "$SIM_THRESH" \
  --min-serve-confidence "$MIN_CONF" \
  --write-back-threshold "$WB_THRESH" \
  > "$LOGDIR/hotpotqa_cache_on.log" 2>&1 &
PID_ON=$!
echo "cache-ON  pid=$PID_ON  log=$LOGDIR/hotpotqa_cache_on.log"

echo "=== Starting cache-OFF job ==="
nohup python -m experiments.exp1_e2e \
  "${COMMON_ARGS[@]}" \
  --cache off \
  --warmup-strategy none \
  > "$LOGDIR/hotpotqa_cache_off.log" 2>&1 &
PID_OFF=$!
echo "cache-OFF pid=$PID_OFF  log=$LOGDIR/hotpotqa_cache_off.log"

echo ""
echo "Both jobs running in background."
echo "Monitor with:"
echo "  tail -f $LOGDIR/hotpotqa_cache_on.log"
echo "  tail -f $LOGDIR/hotpotqa_cache_off.log"
echo ""
echo "Results will be written to: $OUTDIR/"
echo "  summary_on_direct_gold.json   ← cache-on results + token cost"
echo "  summary_off_none.json         ← cache-off baseline"
echo "  per_query_on_direct_gold.jsonl"
echo "  per_query_off_none.jsonl"
echo "  windows_on_direct_gold.jsonl  ← rolling windows (every 100 queries)"
