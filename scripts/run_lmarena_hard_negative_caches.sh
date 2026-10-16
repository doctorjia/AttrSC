#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRIVER="${REPO_DIR}/scripts/eval_lmarena_hard_negative_caches.py"

DATA_DIR="${DATA_DIR:-${REPO_DIR}/data/vCache_LMArenaHardNegatives/evaluation}"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/results/lmarena_hard_negative_caches}"
SHARED_DIR="${SHARED_DIR:-${OUT_DIR}/shared}"
SYSTEMS="${SYSTEMS:-gencache cortex krites vcache gptcache attrsc}"
MAX_PAIRS="${MAX_PAIRS:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
DIRECTION="${DIRECTION:-both}"
THRESHOLD="${THRESHOLD:-0.85}"
EMBEDDING_BATCH_SIZE="${EMBEDDING_BATCH_SIZE:-16}"
EMBEDDING_STABILITY_PREFIX_CHARS="${EMBEDDING_STABILITY_PREFIX_CHARS:-2048}"
PREPARE_OVERWRITE="${PREPARE_OVERWRITE:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
GENCACHE_MIN_EXAMPLES="${GENCACHE_MIN_EXAMPLES:-1}"
KRITES_SIGMA_MIN="${KRITES_SIGMA_MIN:-0.82}"
VCACHE_MIN_OBSERVATIONS="${VCACHE_MIN_OBSERVATIONS:-0}"

mkdir -p "${OUT_DIR}" "${SHARED_DIR}"
cd "${REPO_DIR}"

read -r -a ollama_urls <<< "${OLLAMA_URLS:-${OLLAMA_HOST:-http://127.0.0.1:11434}}"
if [[ "${#ollama_urls[@]}" == "0" ]]; then
  echo "OLLAMA_URLS must contain at least one endpoint" >&2
  exit 2
fi
ollama_url_count="${#ollama_urls[@]}"

if [[ ! -f "${SHARED_DIR}/manifest.json" ]]; then
  prepare_overwrite_args=()
  if [[ "${PREPARE_OVERWRITE}" == "1" ]]; then
    prepare_overwrite_args+=(--overwrite)
  fi
  python "${DRIVER}" prepare \
    --data-dir "${DATA_DIR}" \
    --shared-dir "${SHARED_DIR}" \
    --embedding-model qwen3-embedding:8b \
    --embedding-batch-size "${EMBEDDING_BATCH_SIZE}" \
    --embedding-stability-prefix-chars "${EMBEDDING_STABILITY_PREFIX_CHARS}" \
    --ollama-urls "${ollama_urls[@]}" \
    --max-pairs "${MAX_PAIRS}" \
    "${prepare_overwrite_args[@]}" \
    > "${OUT_DIR}/prepare.out" 2>&1
fi

for system in ${SYSTEMS}; do
  pids=()
  for ((shard = 0; shard < NUM_SHARDS; shard++)); do
    shard_dir="${OUT_DIR}/${system}/shard-$(printf '%03d' "${shard}")-of-$(printf '%03d' "${NUM_SHARDS}")"
    if [[ "${NUM_SHARDS}" == "1" ]]; then
      shard_dir="${OUT_DIR}/${system}/full"
    fi
    mkdir -p "${shard_dir}"
    ollama_url="${ollama_urls[$((shard % ollama_url_count))]}"
    python "${DRIVER}" run \
      --system "${system}" \
      --data-dir "${DATA_DIR}" \
      --shared-dir "${SHARED_DIR}" \
      --out-dir "${OUT_DIR}" \
      --ollama-url "${ollama_url}" \
      --threshold "${THRESHOLD}" \
      --max-new-tokens "${MAX_NEW_TOKENS}" \
      --gencache-min-examples "${GENCACHE_MIN_EXAMPLES}" \
      --krites-sigma-min "${KRITES_SIGMA_MIN}" \
      --vcache-min-observations "${VCACHE_MIN_OBSERVATIONS}" \
      --direction "${DIRECTION}" \
      --max-pairs "${MAX_PAIRS}" \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${shard}" \
      > "${shard_dir}/run.out" 2>&1 &
    pids+=("$!")
  done
  failures=0
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
      failures=$((failures + 1))
    fi
  done
  if [[ "${failures}" != "0" ]]; then
    echo "${system}: ${failures} shard(s) failed" >&2
    exit 1
  fi
done

read -r -a selected_systems <<< "${SYSTEMS}"
python "${DRIVER}" aggregate \
  --out-dir "${OUT_DIR}" \
  --systems "${selected_systems[@]}" \
  > "${OUT_DIR}/aggregate.out" 2>&1
