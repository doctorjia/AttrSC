#!/usr/bin/env bash
# Recreate the isolated, pinned MVR-Cache evaluation runtime.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONDA_BIN="${CONDA_EXE:-$(command -v conda)}"
MVR_PREFIX="${MVR_ENV_PREFIX:-$("${CONDA_BIN}" info --base)/envs/mvr-cache}"
MVR_PYTHON="${MVR_PREFIX}/bin/python"
MVR_SOURCE="${REPO_DIR}/baseline/MVR-Cache"
MVR_LOCK="${REPO_DIR}/baseline/mvr_cache/requirements.lock.txt"

export PYTHONNOUSERSITE=1
unset PYTHONPATH

if [[ ! -x "${MVR_PYTHON}" ]]; then
  "${CONDA_BIN}" create --prefix "${MVR_PREFIX}" python=3.11.15 pip -y
fi
"${MVR_PYTHON}" -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'

if [[ ! -d "${MVR_SOURCE}" ]]; then
  "${MVR_PYTHON}" "${REPO_DIR}/scripts/eval_mvr_cache.py" --fetch
fi
"${MVR_PYTHON}" - "${REPO_DIR}" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
manifest = json.loads((root / "baseline/mvr_cache/upstream.json").read_text())
source = root / manifest["checkout"]
revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
if revision != manifest["revision"]:
    raise SystemExit(f"Unexpected upstream revision: {revision}")
patch = root / "baseline/mvr_cache/patches/lazy-vllm.patch"
cmd = ["git", "-C", str(source), "apply"]
if subprocess.run([*cmd, "--reverse", "--check", str(patch)], capture_output=True).returncode != 0:
    subprocess.run([*cmd, "--check", str(patch)], check=True)
    subprocess.run([*cmd, str(patch)], check=True)
PY

# The lock pins the CUDA 12.6 PyTorch build, preserving V100 support.
"${MVR_PYTHON}" -m pip install -r "${MVR_LOCK}" \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu126
"${MVR_PYTHON}" -m pip install --no-build-isolation --no-deps -e \
  "${MVR_SOURCE}/mvr-cache/vcache/vcache_core/cache/embedding_store/hnswlib"
"${MVR_PYTHON}" -m pip check

# Reuse a local BGE snapshot when available; keep configuration scoped to this env.
MVR_BGE_PATH="$("${MVR_PYTHON}" - <<'PY'
import os
from pathlib import Path

explicit = os.environ.get("MVR_BGE_MODEL_PATH") or os.environ.get("BGE_MODEL_PATH")
if explicit:
    model = Path(explicit).expanduser().resolve()
    if not (model / "config.json").is_file():
        raise SystemExit(f"BGE config.json not found: {model}")
    print(model)
else:
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")))
    hub = Path(os.environ.get("HF_HUB_CACHE", str(hf_home / "hub")))
    model = hub / "models--BAAI--bge-base-en-v1.5"
    ref = model / "refs/main"
    if ref.is_file():
        snapshot = model / "snapshots" / ref.read_text().strip()
        if (snapshot / "config.json").is_file():
            print(snapshot.resolve())
PY
)"
"${CONDA_BIN}" env config vars set --prefix "${MVR_PREFIX}" PYTHONNOUSERSITE=1
if [[ -n "${MVR_BGE_PATH}" ]]; then
  "${CONDA_BIN}" env config vars set --prefix "${MVR_PREFIX}" "BGE_MODEL_PATH=${MVR_BGE_PATH}"
fi

printf 'MVR-Cache Python: %s\n' "${MVR_PYTHON}"
printf 'Verify with: %s %s/scripts/check_mvr_cache_environment.py --bge-model-path /path/to/bge-snapshot\n' \
  "${MVR_PYTHON}" "${REPO_DIR}"
