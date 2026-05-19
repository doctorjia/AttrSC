#!/usr/bin/env bash
# Natural Questions validation cache on/off comparison experiment
# Google search-log queries with Wikipedia-sourced answers.
# Factoid "who/where/when" structure produces similar sub-goals across questions.
# Models: gpt-4o-mini (generation) + text-embedding-3-small (embedding)

set -euo pipefail

OUTDIR="results/exp1/nq_gpt4omini"
LOGDIR="results/logs"
mkdir -p "$OUTDIR" "$LOGDIR"

# ── Shared parameters ────────────────────────────────────────────────────────
DATASET="natural_questions"
SPLIT="validation"
LIMIT=5000                     # 5k from ~7.8k validation rows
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
WARMUP_SPLIT=0.20

# ── Cache-on thresholds ──────────────────────────────────────────────────────
# NQ has shorter questions → slightly looser sim threshold to capture variants.
SIM_THRESH=0.80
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

echo "=== Starting NQ cache-ON job ==="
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
  > "$LOGDIR/nq_cache_on.log" 2>&1 &
PID_ON=$!
echo "cache-ON  pid=$PID_ON  log=$LOGDIR/nq_cache_on.log"

echo "=== Starting NQ cache-OFF job ==="
nohup python -m experiments.exp1_e2e \
  "${COMMON_ARGS[@]}" \
  --cache off \
  --warmup-strategy none \
  > "$LOGDIR/nq_cache_off.log" 2>&1 &
PID_OFF=$!
echo "cache-OFF pid=$PID_OFF  log=$LOGDIR/nq_cache_off.log"

echo ""
echo "Both jobs running in background."
echo "Monitor with:"
echo "  tail -f $LOGDIR/nq_cache_on.log"
echo "  tail -f $LOGDIR/nq_cache_off.log"
echo ""
echo "Results will be written to: $OUTDIR/"
echo "  summary_on_direct_gold.json"
echo "  summary_off_none.json"
echo "  per_query_on_direct_gold.jsonl"
echo "  per_query_off_none.jsonl"
echo "  windows_on_direct_gold.jsonl"
