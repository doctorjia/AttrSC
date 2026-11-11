"""Prepare reference-only manifests and shared orders, never vectors or models.

These artifacts are administrative inputs for the future evaluator. They do not
themselves implement the runtime feedback firewall or any method adapter.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .protocol import METHODS, load_protocol


SOURCE_FILES = {"queries": "train.parquet", "semantic_pairs": "semantic_pairs.parquet",
                "manifest": "dataset_manifest.json"}
INVENTORY_COLUMNS = ["query_id", "source_row_index", "source_row_id", "prompt_sha256"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {"bytes": path.stat().st_size, "sha256": sha256(path)}


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _integers(table: pa.Table, name: str) -> np.ndarray:
    column = table[name]
    _check(pa.types.is_integer(column.type) and column.null_count == 0, f"invalid integer column: {name}")
    return column.to_numpy().astype(np.int64, copy=False)


def inspect_source(source_dir: Path, protocol: dict[str, Any]) -> tuple[pa.Table, dict[str, Any]]:
    """Validate the entire population, including queries absent from the pair graph."""
    paths = {key: source_dir / name for key, name in SOURCE_FILES.items()}
    records = {key: {"path": str(path.resolve()), **file_record(path)} for key, path in paths.items()}
    source_manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    for key in ("queries", "semantic_pairs"):
        for field in ("bytes", "sha256"):
            _check(records[key][field] == source_manifest["outputs"][key][field],
                   f"source {key} {field} differs from dataset_manifest.json")
    answer_column = protocol["dataset"]["canonical_answer_column"]
    queries = pq.read_table(paths["queries"], columns=["id", "prompt", answer_column,
                                                     "source_row_id", "semantic_neighbor_count"])
    n = queries.num_rows
    ids = _integers(queries, "id")
    _check(np.array_equal(np.sort(ids), np.arange(n)), "query IDs must be unique, contiguous and zero-based")
    for name in ("prompt", answer_column):
        values = queries[name].to_pylist()
        _check(all(isinstance(value, str) and value.strip() for value in values), f"empty/null text: {name}")
        if name == "prompt":
            _check(len(set(values)) == n, "duplicate exact prompts")
    source_ids = _integers(queries, "source_row_id")
    _check(len(np.unique(source_ids)) == n and np.all(source_ids >= 0), "invalid canonical source row IDs")
    pairs = pq.read_table(paths["semantic_pairs"], columns=["pair_id", "query_id_1", "query_id_2",
                         "source_row_id_1", "source_row_id_2", "query_sim", "answer_sim", "is_equivalent"])
    pair_ids = _integers(pairs, "pair_id")
    _check(np.array_equal(pair_ids, np.arange(pairs.num_rows)), "pair IDs must be contiguous and zero-based")
    left, right = (_integers(pairs, name) for name in ("query_id_1", "query_id_2"))
    _check(np.all((0 <= left) & (left < right) & (right < n)), "invalid semantic pair endpoints")
    _check(len(np.unique(left * n + right)) == len(left), "duplicate unordered semantic pairs")
    row_order = np.argsort(ids)
    canonical_source_ids = source_ids[row_order]
    for side, endpoints in (("1", left), ("2", right)):
        _check(np.array_equal(_integers(pairs, f"source_row_id_{side}"), canonical_source_ids[endpoints]),
               "pair source row ID mapping mismatch")
    query_sim, answer_sim = (pairs[name].to_numpy() for name in ("query_sim", "answer_sim"))
    _check(np.isfinite(query_sim).all() and np.isfinite(answer_sim).all(), "non-finite pair similarities")
    _check(np.all(query_sim > protocol["dataset"]["query_pair_threshold_exclusive"]),
           "pair query similarity threshold mismatch")
    equivalent = pairs["is_equivalent"]
    _check(pa.types.is_boolean(equivalent.type) and equivalent.null_count == 0, "invalid equivalence labels")
    _check(np.array_equal(equivalent.to_numpy(),
                         answer_sim >= protocol["dataset"]["answer_equivalence_threshold_inclusive"]),
           "pair answer equivalence label mismatch")
    degree = np.bincount(np.concatenate([left, right]), minlength=n)
    _check(np.array_equal(_integers(queries, "semantic_neighbor_count"), degree[ids]),
           "semantic neighbor counts differ from pair graph")
    positives = int(equivalent.to_numpy().sum())
    counts = {"queries": n, "pairs": len(left), "positive_pairs": positives,
              "negative_pairs": len(left) - positives, "isolated_queries": int((degree == 0).sum())}
    _check(counts == protocol["dataset"]["expected"], f"dataset counts differ from protocol: {counts}")
    for key, source_key in (("queries", "unique_query_count"), ("pairs", "unique_semantic_pair_count"),
                            ("positive_pairs", "equivalent_pair_count"),
                            ("negative_pairs", "non_equivalent_pair_count"),
                            ("isolated_queries", "duplicate_only_unique_query_count")):
        _check(counts[key] == source_manifest[source_key], f"source manifest count mismatch: {source_key}")
    prompts = queries["prompt"].to_pylist()
    inventory = pa.table({
        "query_id": pa.array(ids[row_order], type=pa.int64()),
        "source_row_index": pa.array(row_order, type=pa.int64()),
        "source_row_id": pa.array(canonical_source_ids, type=pa.int64()),
        "prompt_sha256": pa.array([hashlib.sha256(prompts[i].encode("utf-8")).digest() for i in row_order],
                                  type=pa.binary(32)),
    })
    # Detect concurrent replacement while inspection was in progress.
    for key, path in paths.items():
        _check(file_record(path) == {k: records[key][k] for k in ("bytes", "sha256")},
               f"source changed during inspection: {path}")
    return inventory, {"counts": counts, "files": records}


def _payload_names(protocol: dict[str, Any]) -> set[str]:
    return {"protocol.json", "query_inventory.parquet", "query_ids.npy"} | {
        f"order_seed_{seed}.npy" for seed in protocol["stream"]["seeds"]}


def verify_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Independently recheck hashes, original sources, inventory and every permutation."""
    bundle_dir = bundle_dir.resolve()
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    _check(manifest["schema_version"] == 1 and manifest["phase"] == "P1_protocol_and_data",
           "unsupported bundle manifest")
    protocol = load_protocol(bundle_dir / "protocol.json")
    names = _payload_names(protocol)
    _check(set(manifest["artifacts"]) == names, "unexpected or missing artifacts")
    actual_names = {path.name for path in bundle_dir.iterdir()}
    _check(names | {"manifest.json"} <= actual_names <= names | {"manifest.json", "verification.json"},
           "unexpected or missing bundle files")
    for name in sorted(names):
        _check(file_record(bundle_dir / name) == manifest["artifacts"][name], f"artifact hash mismatch: {name}")
    source_files = manifest["source"]["files"]
    _check(set(source_files) == set(SOURCE_FILES), "unexpected source files")
    source_dir = Path(source_files["manifest"]["path"]).parent
    inventory, source = inspect_source(source_dir, protocol)
    # Compatibility symlinks preserve the frozen source after a directory rename.
    expected_source = {**manifest["source"], "files": {
        key: {**record, "path": str(Path(record["path"]).resolve())}
        for key, record in source_files.items()
    }}
    _check(source == expected_source, "source identity changed since preparation")
    stored_inventory = pq.read_table(bundle_dir / "query_inventory.parquet")
    _check(stored_inventory.column_names == INVENTORY_COLUMNS and stored_inventory.equals(inventory),
           "inventory differs from the full source population")
    ids = np.load(bundle_dir / "query_ids.npy", allow_pickle=False)
    expected_ids = inventory["query_id"].to_numpy()
    _check(ids.dtype == np.dtype("int64") and np.array_equal(ids, expected_ids), "invalid query population")
    bindings = {}
    for seed in protocol["stream"]["seeds"]:
        name = f"order_seed_{seed}.npy"
        order = np.load(bundle_dir / name, allow_pickle=False)
        _check(order.dtype == np.dtype("int64") and order.shape == ids.shape
               and np.array_equal(np.sort(order), ids), f"order is not a full permutation: {seed}")
        expected = np.random.Generator(np.random.PCG64(seed)).permutation(ids)
        _check(np.array_equal(order, expected), f"order does not match frozen seed/algorithm: {seed}")
        bindings[str(seed)] = name
    _check(manifest["method_orders"] == {method: bindings for method in METHODS},
           "methods do not share identical orders")
    written_bytes = sum(path.stat().st_size for path in bundle_dir.iterdir())
    _check(written_bytes <= protocol["storage"]["max_bundle_bytes"], "bundle exceeds storage budget")
    return {"verified": True, "verified_at": datetime.now(timezone.utc).isoformat(),
            "manifest_sha256": sha256(bundle_dir / "manifest.json"),
            "protocol_sha256": sha256(bundle_dir / "protocol.json"),
            "counts": source["counts"], "seeds": protocol["stream"]["seeds"],
            "methods": list(METHODS), "bundle_bytes": written_bytes,
            "free_bytes": shutil.disk_usage(bundle_dir).free}


def _storage_check(output_dir: Path, protocol: dict[str, Any]) -> int:
    ancestor = output_dir.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    free = shutil.disk_usage(ancestor).free
    required = protocol["storage"]["minimum_free_bytes"] + protocol["storage"]["max_bundle_bytes"]
    if free < required:
        raise OSError(f"insufficient free space: {free} bytes available, {required} required including reserve")
    return free


def prepare_bundle(source_dir: Path, protocol_path: Path, output_dir: Path) -> dict[str, Any]:
    """Publish a new tiny bundle atomically. Existing output is never overwritten."""
    output_dir = output_dir.absolute()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"output already exists; use verify or a new directory: {output_dir}")
    protocol = load_protocol(protocol_path)
    free_before = _storage_check(output_dir, protocol)
    inventory, source = inspect_source(source_dir.resolve(), protocol)
    # Conservative upper estimate: raw index/hash bytes, four int64 arrays and metadata.
    estimated_bytes = inventory.num_rows * 160 + 1024 * 1024
    _check(estimated_bytes <= protocol["storage"]["max_bundle_bytes"], "estimated bundle exceeds storage budget")
    _storage_check(output_dir, protocol)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.p1-", dir=output_dir.parent))
    try:
        write_json(staging / "protocol.json", protocol)
        pq.write_table(inventory, staging / "query_inventory.parquet", compression="zstd")
        ids = inventory["query_id"].to_numpy()
        np.save(staging / "query_ids.npy", ids, allow_pickle=False)
        for seed in protocol["stream"]["seeds"]:
            order = np.random.Generator(np.random.PCG64(seed)).permutation(ids)
            np.save(staging / f"order_seed_{seed}.npy", order, allow_pickle=False)
        bindings = {str(seed): f"order_seed_{seed}.npy" for seed in protocol["stream"]["seeds"]}
        manifest = {
            "schema_version": 1, "phase": "P1_protocol_and_data",
            "created_at": datetime.now(timezone.utc).isoformat(), "numpy_version": np.__version__,
            "pyarrow_version": pa.__version__, "source": source,
            "artifacts": {name: file_record(staging / name) for name in sorted(_payload_names(protocol))},
            "method_orders": {method: bindings for method in METHODS},
            "access": {"query_inventory": "administrative_only",
                       "orders": "runner_only; expose one current query at a time",
                       "answers_and_pairs": "evaluator_only; release only authorized feedback",
                       "runtime_enforcement": "P2_pending"},
            "storage": {"free_bytes_before": free_before, "estimated_max_bytes": estimated_bytes,
                        "reserve_bytes": protocol["storage"]["minimum_free_bytes"],
                        "max_bundle_bytes": protocol["storage"]["max_bundle_bytes"],
                        "source_files_copied": False, "embeddings_exported": False},
        }
        write_json(staging / "manifest.json", manifest)
        receipt = verify_bundle(staging)
        # Receipt excludes its own bytes; verify CLI reports the final complete directory size.
        receipt["bundle_bytes_excludes_receipt"] = receipt.pop("bundle_bytes")
        write_json(staging / "verification.json", receipt)
        actual_bytes = sum(path.stat().st_size for path in staging.iterdir())
        _check(actual_bytes <= protocol["storage"]["max_bundle_bytes"], "bundle exceeds storage budget")
        _check(shutil.disk_usage(staging).free >= protocol["storage"]["minimum_free_bytes"],
               "free space dropped below reserve during preparation")
        if output_dir.exists() or output_dir.is_symlink():
            raise FileExistsError(f"output appeared during preparation: {output_dir}")
        os.rename(staging, output_dir)
        return {"output_dir": str(output_dir), "bundle_bytes": actual_bytes, **receipt}
    finally:
        if staging.exists():
            shutil.rmtree(staging)
