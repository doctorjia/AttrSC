#!/usr/bin/env bash
# MS MARCO v2.1 validation cache on/off comparison experiment
# High-repetition FAQ-style queries; good for cache hit-rate validation.
# Models: gpt-4o-mini (generation) + text-embedding-3-small (embedding)

set -euo pipefail

OUTDIR="results/exp1/msmarco_gpt4omini"
LOGDIR="results/logs"
mkdir -p "$OUTDIR" "$LOGDIR"

# ── Shared parameters ────────────────────────────────────────────────────────
DATASET="msmarco"
SPLIT="validation"
LIMIT=5000                     # 5k from 101k validation rows
TOP_K=10
WINDOW=100
BACKEND="openai_compat"
MODEL="gpt-4o-mini"
BASE_URL="https://api.openai.com/v1"
API_KEY_ENV="OPENAI_API_KEY"
DECOMP_BACKEND="openai_compat"
DECOMP_MODEL="gpt-4o-mini"
ENCODER_TYPE="openai"
EMB_MODEL="text-embedding-3-small"
EMB_API_KEY_ENV="OPENAI_API_KEY"
EMB_BASE_URL="https://api.openai.com/v1"
CAPACITY=2000
WARMUP=1000
WARMUP_SPLIT=0.20              # 20% warmup; MS MARCO has many similar queries

# ── Cache-on thresholds ──────────────────────────────────────────────────────
SIM_THRESH=0.82
MIN_CONF=0.60
WB_THRESH=0.70

COMMON_ARGS=(
  --dataset "$DATASET"
  --split "$SPLIT"
  --limit "$LIMIT"
  --top-k "$TOP_K"
  --backend "$BACKEND"
  --model "$MODEL"
  --base-url "$BASE_URL"
  --api-key-env "$API_KEY_ENV"
  --decomp-backend "$DECOMP_BACKEND"
  --decomp-model "$DECOMP_MODEL"
  --encoder-type "$ENCODER_TYPE"
  --embedding-model "$EMB_MODEL"
  --embedding-api-key-env "$EMB_API_KEY_ENV"
  --embedding-base-url "$EMB_BASE_URL"
  --window-size "$WINDOW"
  --out "$OUTDIR"
)

echo "=== Starting MS MARCO cache-ON job ==="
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
  > "$LOGDIR/msmarco_cache_on.log" 2>&1 &
PID_ON=$!
echo "cache-ON  pid=$PID_ON  log=$LOGDIR/msmarco_cache_on.log"

echo "=== Starting MS MARCO cache-OFF job ==="
nohup python -m experiments.exp1_e2e \
  "${COMMON_ARGS[@]}" \
  --cache off \
  --warmup-strategy none \
  > "$LOGDIR/msmarco_cache_off.log" 2>&1 &
PID_OFF=$!
echo "cache-OFF pid=$PID_OFF  log=$LOGDIR/msmarco_cache_off.log"

echo ""
echo "Both jobs running in background."
echo "Monitor with:"
echo "  tail -f $LOGDIR/msmarco_cache_on.log"
echo "  tail -f $LOGDIR/msmarco_cache_off.log"
echo ""
echo "Results will be written to: $OUTDIR/"
echo "  summary_on_direct_gold.json"
echo "  summary_off_none.json"
echo "  per_query_on_direct_gold.jsonl"
echo "  per_query_off_none.jsonl"
echo "  windows_on_direct_gold.jsonl"
