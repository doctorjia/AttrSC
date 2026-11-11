#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PREPARE="${REPO_DIR}/scripts/prepare_attrsc_lmarena_cache_evaluation.py"
DRIVER="${REPO_DIR}/scripts/eval_lmarena_hard_negative_caches.py"

SOURCE_DIR="${SOURCE_DIR:-${REPO_DIR}/data/AnswerReuse-Arena}"
DATA_DIR="${DATA_DIR:-${SOURCE_DIR}/evaluation}"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/results/attrsc_lmarena_six_caches}"
SHARED_DIR="${SHARED_DIR:-${OUT_DIR}/shared}"
SYSTEMS="${SYSTEMS:-gencache vcache gptcache attrsc cortex krites}"
MAX_PAIRS="${MAX_PAIRS:-0}"
NUM_SHARDS="${NUM_SHARDS:-3}"
DIRECTION="${DIRECTION:-both}"
THRESHOLD="${THRESHOLD:-0.85}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
GENCACHE_MIN_EXAMPLES="${GENCACHE_MIN_EXAMPLES:-1}"
KRITES_SIGMA_MIN="${KRITES_SIGMA_MIN:-0.82}"
VCACHE_MIN_OBSERVATIONS="${VCACHE_MIN_OBSERVATIONS:-0}"
OLLAMA_ENDPOINTS="${OLLAMA_URLS:-http://127.0.0.1:6388 http://127.0.0.1:6389 http://127.0.0.1:6390}"

mkdir -p "${OUT_DIR}" "${SHARED_DIR}"
cd "${REPO_DIR}"

# Escalated/background runs do not inherit Conda's library search path in this
# environment.  Keep Python's ICU/sqlite extensions on the matching C++ ABI.
export LD_LIBRARY_PATH="/root/miniforge3/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

prepare_args=()
if [[ -f "${DATA_DIR}/manifest.json" ]]; then
  prepare_args+=(--skip-evaluation)
fi
if [[ -f "${SHARED_DIR}/manifest.json" ]]; then
  prepare_args+=(--skip-shared)
fi
if [[ ! -f "${DATA_DIR}/manifest.json" || ! -f "${SHARED_DIR}/manifest.json" ]]; then
  python "${PREPARE}" \
    --source-dir "${SOURCE_DIR}" \
    --evaluation-dir "${DATA_DIR}" \
    --shared-dir "${SHARED_DIR}" \
    "${prepare_args[@]}" \
    > "${OUT_DIR}/prepare.out" 2>&1
fi

read -r -a ollama_urls <<< "${OLLAMA_ENDPOINTS}"
if [[ "${#ollama_urls[@]}" == "0" ]]; then
  echo "OLLAMA_URLS must contain at least one endpoint" >&2
  exit 2
fi

for system in ${SYSTEMS}; do
  pids=()
  for ((shard = 0; shard < NUM_SHARDS; shard++)); do
    shard_name="shard-$(printf '%03d' "${shard}")-of-$(printf '%03d' "${NUM_SHARDS}")"
    if [[ "${NUM_SHARDS}" == "1" ]]; then
      shard_name="full"
    fi
    shard_dir="${OUT_DIR}/${system}/${shard_name}"
    mkdir -p "${shard_dir}"
    ollama_url="${ollama_urls[$((shard % ${#ollama_urls[@]}))]}"
    PYTHONFAULTHANDLER=1 python "${DRIVER}" run \
      --system "${system}" \
      --data-dir "${DATA_DIR}" \
      --shared-dir "${SHARED_DIR}" \
      --out-dir "${OUT_DIR}" \
      --ollama-url "${ollama_url}" \
      --generation-model qwen3.5:9b \
      --threshold "${THRESHOLD}" \
      --max-new-tokens "${MAX_NEW_TOKENS}" \
      --gencache-min-examples "${GENCACHE_MIN_EXAMPLES}" \
      --krites-sigma-min "${KRITES_SIGMA_MIN}" \
      --vcache-min-observations "${VCACHE_MIN_OBSERVATIONS}" \
      --direction "${DIRECTION}" \
      --answer-policy all \
      --sampling natural \
      --seed 42 \
      --max-pairs "${MAX_PAIRS}" \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${shard}" \
      --checkpoint-every 100 \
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
  --data-dir "${DATA_DIR}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --systems "${selected_systems[@]}" \
  > "${OUT_DIR}/aggregate.out" 2>&1
