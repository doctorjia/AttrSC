#!/usr/bin/env bash
# Run Exp1 (end-to-end) over all 5 datasets, with cache on and off.
# Adjust the LLM block to your environment.
set -euo pipefail

LIMIT=${LIMIT:-200}
BACKEND=${BACKEND:-mock}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
BASE_URL=${BASE_URL:-}
TEXT_MODEL=${TEXT_MODEL:-BAAI/bge-base-en-v1.5}
DATA_PATH=${DATA_PATH:-}

extra=()
if [[ -n "$BASE_URL" ]]; then
  extra+=(--base-url "$BASE_URL")
fi

for ds in popqa hotpotqa timeqa loong; do
  for cache in on off; do
    python -m experiments.exp1_e2e \
      --dataset "$ds" --limit "$LIMIT" --cache "$cache" \
      --backend "$BACKEND" --model "$MODEL" \
      --text-model "$TEXT_MODEL" "${extra[@]}"
  done
done

if [[ -n "$DATA_PATH" ]]; then
  for cache in on off; do
    python -m experiments.exp1_e2e \
      --dataset crag --limit "$LIMIT" --cache "$cache" \
      --backend "$BACKEND" --model "$MODEL" \
      --text-model "$TEXT_MODEL" --data-path "$DATA_PATH" "${extra[@]}"
  done
fi
