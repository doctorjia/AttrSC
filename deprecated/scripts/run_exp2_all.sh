#!/usr/bin/env bash
# Sweep Exp2 (cache ablation) over baselines for each dataset.
set -euo pipefail

LIMIT=${LIMIT:-200}
CAP=${CAP:-500}
BACKEND=${BACKEND:-mock}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
BASE_URL=${BASE_URL:-}
TEXT_MODEL=${TEXT_MODEL:-BAAI/bge-base-en-v1.5}

extra=()
if [[ -n "$BASE_URL" ]]; then
  extra+=(--base-url "$BASE_URL")
fi

for ds in popqa hotpotqa timeqa; do
  for strat in attrhc lru lfu fifo semantic fifo_div proximity none; do
    python -m experiments.exp2_cache \
      --dataset "$ds" --limit "$LIMIT" --strategy "$strat" --capacity "$CAP" \
      --backend "$BACKEND" --model "$MODEL" \
      --text-model "$TEXT_MODEL" "${extra[@]}"
  done
done
