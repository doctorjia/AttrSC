#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${REPO_DIR}/results/lmarena_five_baselines_qwen"
SHARED_DIR="${OUT_DIR}/shared"
DRIVER="${REPO_DIR}/scripts/eval_lmarena_five_baselines.py"

mkdir -p "${OUT_DIR}" "${SHARED_DIR}"
cd "${REPO_DIR}"

python "${DRIVER}" prepare \
  --shared-dir "${SHARED_DIR}" \
  --out-dir "${OUT_DIR}" \
  --embedding-model qwen3-embedding:8b \
  --generation-model qwen3.5:9b \
  --classes 250 \
  --warmup-per-class 1 \
  --test-per-class 8 \
  --threshold 0.85 \
  --seed 42 \
  > "${OUT_DIR}/prepare.out" 2>&1
prepare_status=$?
if [[ ${prepare_status} -ne 0 ]]; then
  printf 'prepare\t%s\n' "${prepare_status}" > "${OUT_DIR}/statuses.tsv"
  exit "${prepare_status}"
fi

: > "${OUT_DIR}/pids.tsv"
: > "${OUT_DIR}/statuses.tsv"
pids=()
names=()
for baseline in cortex gencache krites vcache gptcache; do
  mkdir -p "${OUT_DIR}/${baseline}"
  python "${DRIVER}" run \
    --shared-dir "${SHARED_DIR}" \
    --out-dir "${OUT_DIR}" \
    --generation-model qwen3.5:9b \
    --baseline "${baseline}" \
    > "${OUT_DIR}/${baseline}/nohup.out" 2>&1 &
  pid=$!
  pids+=("${pid}")
  names+=("${baseline}")
  printf '%s\t%s\n' "${baseline}" "${pid}" >> "${OUT_DIR}/pids.tsv"
done

overall=0
for index in "${!pids[@]}"; do
  if wait "${pids[$index]}"; then
    status=0
  else
    status=$?
    overall=1
  fi
  printf '%s\t%s\n' "${names[$index]}" "${status}" >> "${OUT_DIR}/statuses.tsv"
done

python "${DRIVER}" aggregate \
  --shared-dir "${SHARED_DIR}" \
  --out-dir "${OUT_DIR}" \
  --generation-model qwen3.5:9b \
  > "${OUT_DIR}/aggregate.out" 2>&1
aggregate_status=$?
if [[ ${aggregate_status} -ne 0 ]]; then
  overall=1
fi
exit "${overall}"
