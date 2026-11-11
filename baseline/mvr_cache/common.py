"""Pinned upstream bootstrap and inspectable experiment artifacts."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "baseline/MVR-Cache"
TRAINING = UPSTREAM / "rl-training-algorithm"


def bootstrap() -> None:
    manifest = json.loads((ROOT / "baseline/mvr_cache/upstream.json").read_text())
    revision = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if revision != manifest["revision"]:
        raise RuntimeError(f"Unexpected MVR-Cache revision: {revision}")
    for path in [UPSTREAM / "mvr-cache", TRAINING]:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    if not os.environ.get("BGE_MODEL_PATH"):
        cache = Path.home() / ".cache/huggingface/hub/models--BAAI--bge-base-en-v1.5"
        ref = cache / "refs/main"
        if ref.is_file():
            os.environ["BGE_MODEL_PATH"] = str(cache / "snapshots" / ref.read_text().strip())
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)
