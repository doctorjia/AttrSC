#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${REPO_DIR}/results/lmarena_gencache_vcache_native_qwen"
GENCACHE_SHARED="${OUT_DIR}/gencache_shared"
VCACHE_SHARED="${REPO_DIR}/results/lmarena_five_baselines_qwen/shared"
PRIOR_SELECTION="${VCACHE_SHARED}/rows.jsonl"
DRIVER="${REPO_DIR}/scripts/eval_lmarena_five_baselines.py"

mkdir -p "${OUT_DIR}" "${GENCACHE_SHARED}"
cd "${REPO_DIR}"

python "${DRIVER}" prepare \
  --shared-dir "${GENCACHE_SHARED}" \
  --out-dir "${OUT_DIR}" \
  --embedding-model qwen3-embedding:8b \
  --generation-model qwen3.5:9b \
  --classes 250 \
  --warmup-per-class 4 \
  --test-per-class 8 \
  --threshold 0.85 \
  --seed 42 \
  --selected-classes-from "${PRIOR_SELECTION}" \
  --replace-ineligible-selected-classes \
  > "${OUT_DIR}/prepare_gencache.out" 2>&1
prepare_status=$?
if [[ ${prepare_status} -ne 0 ]]; then
  printf 'prepare_gencache\t%s\n' "${prepare_status}" > "${OUT_DIR}/statuses.tsv"
  exit "${prepare_status}"
fi

: > "${OUT_DIR}/pids.tsv"
: > "${OUT_DIR}/statuses.tsv"

mkdir -p "${OUT_DIR}/gencache" "${OUT_DIR}/vcache"

python "${DRIVER}" run \
  --shared-dir "${GENCACHE_SHARED}" \
  --out-dir "${OUT_DIR}" \
  --generation-model qwen3.5:9b \
  --baseline gencache \
  --gencache-min-examples 1 \
  --gencache-max-reflections 3 \
  --gencache-upstream-guard-semantics \
  --max-new-tokens 2048 \
  > "${OUT_DIR}/gencache/nohup.out" 2>&1 &
gencache_pid=$!
printf 'gencache\t%s\n' "${gencache_pid}" >> "${OUT_DIR}/pids.tsv"

python "${DRIVER}" run \
  --shared-dir "${VCACHE_SHARED}" \
  --out-dir "${OUT_DIR}" \
  --generation-model qwen3.5:9b \
  --baseline vcache \
  --vcache-online-feedback \
  --max-new-tokens 256 \
  > "${OUT_DIR}/vcache/nohup.out" 2>&1 &
vcache_pid=$!
printf 'vcache\t%s\n' "${vcache_pid}" >> "${OUT_DIR}/pids.tsv"

overall=0
if wait "${gencache_pid}"; then
  gencache_status=0
else
  gencache_status=$?
  overall=1
fi
printf 'gencache\t%s\n' "${gencache_status}" >> "${OUT_DIR}/statuses.tsv"

if wait "${vcache_pid}"; then
  vcache_status=0
else
  vcache_status=$?
  overall=1
fi
printf 'vcache\t%s\n' "${vcache_status}" >> "${OUT_DIR}/statuses.tsv"

python "${DRIVER}" aggregate \
  --shared-dir "${GENCACHE_SHARED}" \
  --out-dir "${OUT_DIR}" \
  --generation-model qwen3.5:9b \
  --baselines gencache vcache \
  > "${OUT_DIR}/aggregate.out" 2>&1
aggregate_status=$?
if [[ ${aggregate_status} -ne 0 ]]; then
  overall=1
fi

exit "${overall}"
