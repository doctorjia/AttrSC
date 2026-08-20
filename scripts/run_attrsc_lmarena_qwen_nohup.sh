#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${REPO_DIR}/results/attrsc_lmarena/nohup_qwen"

mkdir -p "${OUT_DIR}"
cd "${REPO_DIR}"

exec python -m attrsc.evaluation.lmarena \
  --embedding-source ollama \
  --embedding-model qwen3-embedding:8b \
  --generation-model qwen3.5:9b \
  --classes 250 \
  --warmup-per-class 1 \
  --test-per-class 8 \
  --threshold 0.85 \
  --missing-attribute-policy compatible \
  --gate-profile typed \
  --seed 42 \
  --out "${OUT_DIR}/summary.json"
