#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRIVER="${REPO_DIR}/scripts/eval_attrsc_lmarena_track_b_native.py"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/results/attrsc_lmarena_track_b_global}"
SHARED_DIR="${SHARED_DIR:-${OUT_DIR}/shared}"
OLLAMA_URL="${OLLAMA_URL:-http://127.0.0.1:6388}"
EMBEDDING_URL="${EMBEDDING_URL:-http://127.0.0.1:6389}"

mkdir -p "${OUT_DIR}/gencache" "${OUT_DIR}/vcache"
cd "${REPO_DIR}"
export LD_LIBRARY_PATH="/root/miniforge3/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

python - "${OLLAMA_URL}" "${EMBEDDING_URL}" <<'PY'
import sys
import httpx

for url in sys.argv[1:]:
    response = httpx.get(url.rstrip("/") + "/api/tags", timeout=10.0, trust_env=False)
    response.raise_for_status()
PY

: > "${OUT_DIR}/pids.tsv"
: > "${OUT_DIR}/statuses.tsv"

PYTHONFAULTHANDLER=1 python "${DRIVER}" run \
  --system gencache \
  --shared-dir "${SHARED_DIR}" \
  --out-dir "${OUT_DIR}" \
  --seeds 42 43 44 \
  --ollama-url "${OLLAMA_URL}" \
  --embedding-url "${EMBEDDING_URL}" \
  --generation-model qwen3.5:9b \
  --embedding-model qwen3-embedding:8b \
  --gencache-prompt-sim 0.8 \
  --gencache-output-sim 0.75 \
  --gencache-min-examples 4 \
  --gencache-validation-threshold 0.5 \
  --gencache-max-reflections 3 \
  --gencache-max-new-tokens 2048 \
  --gencache-upstream-guard-semantics \
  --checkpoint-every 100 \
  > "${OUT_DIR}/gencache/nohup.out" 2>&1 &
gencache_pid=$!
printf 'gencache\t%s\n' "${gencache_pid}" >> "${OUT_DIR}/pids.tsv"

PYTHONFAULTHANDLER=1 python "${DRIVER}" run \
  --system vcache \
  --shared-dir "${SHARED_DIR}" \
  --out-dir "${OUT_DIR}" \
  --seeds 42 43 44 \
  --vcache-delta 0.02 \
  --vcache-threshold 0.85 \
  --vcache-min-observations 6 \
  --checkpoint-every 100 \
  > "${OUT_DIR}/vcache/nohup.out" 2>&1 &
vcache_pid=$!
printf 'vcache\t%s\n' "${vcache_pid}" >> "${OUT_DIR}/pids.tsv"

overall=0
if wait "${gencache_pid}"; then
  printf 'gencache\t0\n' >> "${OUT_DIR}/statuses.tsv"
else
  status=$?
  printf 'gencache\t%s\n' "${status}" >> "${OUT_DIR}/statuses.tsv"
  overall=1
fi
if wait "${vcache_pid}"; then
  printf 'vcache\t0\n' >> "${OUT_DIR}/statuses.tsv"
else
  status=$?
  printf 'vcache\t%s\n' "${status}" >> "${OUT_DIR}/statuses.tsv"
  overall=1
fi

if [[ "${overall}" == "0" ]]; then
  python "${DRIVER}" aggregate \
    --out-dir "${OUT_DIR}" \
    --seeds 42 43 44 \
    > "${OUT_DIR}/aggregate.out" 2>&1
fi
exit "${overall}"
