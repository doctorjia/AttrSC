#!/usr/bin/env python
"""Exercise the real MVR-Cache runtime without a trained splitter checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bge-model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results/mvr_cache/environment-check.json")
    args = parser.parse_args()
    os.environ["BGE_MODEL_PATH"] = str(args.bge_model_path.resolve())
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    source = REPO_ROOT / "baseline/MVR-Cache/mvr-cache"
    sys.path.insert(0, str(source))

    import hnswlib
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import vcache
    from vcache.vcache_core.splitter.embedding_model import EmbeddingModel
    from vcache.vcache_core.splitter.MaxSimEnv import MaxSimEnv
    from vcache.vcache_core.splitter.MaxSimGenerator import MaxSimGenerator
    from vcache.vcache_core.splitter.AdaptedPointerNetworkPolicy import AdaptedPointerNetworkPolicy
    from vcache.vcache_policy.strategies.verified_splitter import _MultiVectorHNSWIndex

    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    manifest = json.loads((REPO_ROOT / "baseline/mvr_cache/upstream.json").read_text())
    revision = subprocess.check_output(
        ["git", "-C", str(source.parent), "rev-parse", "HEAD"], text=True
    ).strip()
    assert revision == manifest["revision"], "Unexpected upstream revision"
    assert Path(vcache.__file__).resolve().is_relative_to(source), vcache.__file__
    assert "vllm" not in sys.modules, "Offline imports should not load vLLM"
    assert hasattr(hnswlib.Index, "knn_query_skipping_duplicates_with_parent")

    # Two segment vectors share one parent. Both distinct parents must be returned.
    index = _MultiVectorHNSWIndex(max_elements=16, num_threads=1)
    index.add_parent_vectors(parent_id=10, vectors=np.array([[1, 0], [0.99, 0.01]], dtype=np.float32))
    index.add_parent_vectors(parent_id=20, vectors=np.array([[0, 1]], dtype=np.float32))
    nearest = index.query_candidate_parents(query_vectors=np.array([[1, 0]], dtype=np.float32), k_per_vector=1)
    both = index.query_candidate_parents(query_vectors=np.array([[1, 0]], dtype=np.float32), k_per_vector=2)
    assert nearest == [10], nearest
    assert sorted(both) == [10, 20], both

    device = torch.device(args.device)
    if device.type == "cuda":
        assert torch.cuda.is_available(), "CUDA unavailable"
    matrix = torch.eye(4, device=device)
    assert torch.equal(matrix @ matrix, matrix)
    model = EmbeddingModel(device=args.device)
    dataset = REPO_ROOT / "data/AnswerReuse-Arena/train.parquet"
    parquet = pq.ParquetFile(dataset)
    row = next(parquet.iter_batches(batch_size=1, columns=["prompt"])).to_pylist()[0]
    vector = model.get_embedding(row["prompt"])
    assert vector.shape == (768,) and np.isfinite(vector).all(), vector.shape

    # Construct real RL components, but do not invent weights or benchmark scores.
    generator = MaxSimGenerator(prompts=["A short query."], max_len=32, embedding_model=model)
    env = MaxSimEnv(generator=generator, max_segments=4, embedding_model=model, device=device)
    policy = AdaptedPointerNetworkPolicy(env, max_segments=4)
    assert isinstance(policy, torch.nn.Module)

    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = str(source)
    help_result = subprocess.run(
        [sys.executable, "-m", manifest["evaluation_module"], "--help"],
        env=child_env, check=True, capture_output=True, text=True,
    )
    assert "--splitter-checkpoint" in help_result.stdout
    versions = {name: importlib.metadata.version(name) for name in [
        "torch", "numpy", "torchrl", "tensordict", "rl4co", "lightning",
        "transformers", "hnswlib", "pybind11",
    ]}
    report = {
        "status": "passed", "python": sys.executable, "prefix": sys.prefix,
        "upstream_revision": revision, "versions": versions,
        "hnswlib_module": hnswlib.__file__, "hnsw_nearest_parent": nearest,
        "hnswlib_sha256": hashlib.sha256(Path(hnswlib.__file__).read_bytes()).hexdigest(),
        "compatibility_patch_sha256": hashlib.sha256(
            (REPO_ROOT / "baseline/mvr_cache/patches/lazy-vllm.patch").read_bytes()
        ).hexdigest(),
        "requirements_lock_sha256": hashlib.sha256(
            (REPO_ROOT / "baseline/mvr_cache/requirements.lock.txt").read_bytes()
        ).hexdigest(),
        "hnsw_distinct_parents": sorted(both), "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_runtime": torch.version.cuda, "bge_model_path": str(args.bge_model_path.resolve()),
        "bge_embedding_dim": int(vector.shape[0]), "dataset_rows": parquet.metadata.num_rows,
        "upstream_evaluator_help": "passed", "rl_components": "constructed without trained weights",
        "full_benchmark_run": False,
        "remaining_requirements": ["trained splitter checkpoint", "pairwise correctness/feedback adapter"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
