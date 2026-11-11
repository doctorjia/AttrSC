#!/usr/bin/env python3
"""Adapt AnswerReuse-Arena to the six-cache pair evaluator.

The source benchmark already contains one row per exact prompt and one row per
unique semantic pair.  This script therefore performs no relabelling: it maps
``is_equivalent`` to the evaluator's binary ground truth and exports the
canonical qwen3 query vectors used to construct the benchmark from the local
Qdrant SQLite store.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import sqlite3
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = REPO_ROOT / "data" / "AnswerReuse-Arena"
DEFAULT_EVALUATION_DIR = DEFAULT_SOURCE_DIR / "evaluation"
DEFAULT_SHARED_DIR = REPO_ROOT / "results" / "attrsc_lmarena_six_caches" / "shared"
DEFAULT_QDRANT_DIR = (
    REPO_ROOT
    / "data"
    / "lmarena_arena_human_preference_140k_qa"
    / "qdrant_qwen3_embedding_8b"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_parquet(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    pq.write_table(table, temporary, compression="zstd", write_statistics=True)
    os.replace(temporary, path)


def _require_absent(paths: list[Path], *, overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        names = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"outputs already exist: {names}; pass --overwrite")


def _validate_source(
    source_dir: Path,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    query_path = source_dir / "train.parquet"
    pair_path = source_dir / "semantic_pairs.parquet"
    manifest_path = source_dir / "dataset_manifest.json"
    for path in (query_path, pair_path, manifest_path):
        if not path.exists():
            raise FileNotFoundError(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    queries = pq.read_table(
        query_path,
        columns=[
            "id",
            "prompt",
            "response_gpt-4.1-nano",
            "source_row_id",
            "source_occurrence_count",
        ],
    )
    pairs = pq.read_table(
        pair_path,
        columns=[
            "pair_id",
            "query_id_1",
            "query_id_2",
            "source_row_id_1",
            "source_row_id_2",
            "query_sim",
            "answer_sim",
            "is_equivalent",
        ],
    )

    query_ids = queries["id"].combine_chunks().to_numpy(zero_copy_only=False)
    if not np.array_equal(query_ids, np.arange(queries.num_rows, dtype=query_ids.dtype)):
        raise ValueError("train.parquet id must be contiguous and zero-based")
    prompts = queries["prompt"].to_pylist()
    if len(set(prompts)) != len(prompts):
        raise ValueError("train.parquet prompt must be unique")
    if pc.any(pc.is_null(queries["response_gpt-4.1-nano"])).as_py():
        raise ValueError("canonical answers must not be null")

    pair_ids = pairs["pair_id"].combine_chunks().to_numpy(zero_copy_only=False)
    if not np.array_equal(pair_ids, np.arange(pairs.num_rows, dtype=pair_ids.dtype)):
        raise ValueError("semantic_pairs.parquet pair_id must be contiguous and zero-based")
    left = pairs["query_id_1"].combine_chunks().to_numpy(zero_copy_only=False)
    right = pairs["query_id_2"].combine_chunks().to_numpy(zero_copy_only=False)
    if np.any(left < 0) or np.any(right >= queries.num_rows) or np.any(left >= right):
        raise ValueError("semantic pair query IDs must satisfy 0 <= left < right < query_count")
    query_sim = pairs["query_sim"].combine_chunks().to_numpy(zero_copy_only=False)
    answer_sim = pairs["answer_sim"].combine_chunks().to_numpy(zero_copy_only=False)
    equivalent = pairs["is_equivalent"].combine_chunks().to_numpy(zero_copy_only=False)
    if not np.isfinite(query_sim).all() or not np.isfinite(answer_sim).all():
        raise ValueError("pair similarities must be finite")
    if np.any(query_sim <= 0.8):
        raise ValueError("AnswerReuse-Arena semantic pairs must satisfy query_sim > 0.8")
    if not np.array_equal(equivalent, answer_sim >= 0.8):
        raise ValueError("is_equivalent must equal answer_sim >= 0.8")
    if int(manifest["unique_query_count"]) != queries.num_rows:
        raise ValueError("dataset manifest unique_query_count mismatch")
    if int(manifest["unique_semantic_pair_count"]) != pairs.num_rows:
        raise ValueError("dataset manifest unique_semantic_pair_count mismatch")
    return queries, pairs, manifest


def prepare_evaluation(
    source_dir: Path,
    evaluation_dir: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write the four-table input expected by eval_lmarena_hard_negative_caches."""
    source_queries, source_pairs, source_manifest = _validate_source(source_dir)
    filenames = (
        "queries.parquet",
        "query_answer_variants.parquet",
        "pair_ground_truth.parquet",
        "query_pair_consensus.parquet",
    )
    output_paths = [evaluation_dir / name for name in filenames]
    manifest_path = evaluation_dir / "manifest.json"
    _require_absent(output_paths + [manifest_path], overwrite=overwrite)

    query_ids = pc.cast(source_queries["id"], pa.int64())
    prompts = source_queries["prompt"].combine_chunks()
    answers = source_queries["response_gpt-4.1-nano"].combine_chunks()
    source_row_ids = pc.cast(source_queries["source_row_id"], pa.int64())
    occurrence_counts = pc.cast(source_queries["source_occurrence_count"], pa.int64())
    query_hashes = pa.array([_text_sha256(value) for value in prompts.to_pylist()])
    answer_hashes = pa.array([_text_sha256(value) for value in answers.to_pylist()])
    query_count = source_queries.num_rows
    ones_i64 = pa.array(np.ones(query_count, dtype=np.int64))
    false_values = pa.array(np.zeros(query_count, dtype=np.bool_))
    true_values = pa.array(np.ones(query_count, dtype=np.bool_))

    queries = pa.table(
        {
            "query_id": query_ids,
            "query_sha256": query_hashes,
            "prompt": prompts,
            "canonical_answer": answers,
            "source_row_count": occurrence_counts,
            "distinct_answer_count": ones_i64,
            "canonical_answer_count": ones_i64,
            "has_answer_ambiguity": false_values,
            "first_source_row_id": source_row_ids,
        }
    )
    variants = pa.table(
        {
            "query_id": query_ids,
            "answer_variant_id": pa.array(np.zeros(query_count, dtype=np.int64)),
            "answer_sha256": answer_hashes,
            "answer": answers,
            "source_row_count": ones_i64,
            "first_source_row_id": source_row_ids,
            "is_canonical": true_values,
        }
    )

    pair_count = source_pairs.num_rows
    pair_ids = pc.cast(source_pairs["pair_id"], pa.int64())
    left = pc.cast(source_pairs["query_id_1"], pa.int64())
    right = pc.cast(source_pairs["query_id_2"], pa.int64())
    query_sim = pc.cast(source_pairs["query_sim"], pa.float32())
    answer_sim = pc.cast(source_pairs["answer_sim"], pa.float32())
    equivalent_bool = source_pairs["is_equivalent"].combine_chunks()
    equivalent_i64 = pc.cast(equivalent_bool, pa.int64())
    equivalent_i8 = pc.cast(equivalent_bool, pa.int8())
    non_equivalent_i64 = pc.subtract(pa.scalar(1, pa.int64()), equivalent_i64)
    self_pair = pa.array(np.zeros(pair_count, dtype=np.bool_))
    primary = pa.array(np.ones(pair_count, dtype=np.bool_))
    evidence = pa.array(np.ones(pair_count, dtype=np.int64))
    statuses = pc.if_else(
        equivalent_bool,
        pa.scalar("consensus_equivalent"),
        pa.scalar("consensus_non_equivalent"),
    )

    pair_ground_truth = pa.table(
        {
            "pair_id": pair_ids,
            "source_row_id_1": pc.cast(source_pairs["source_row_id_1"], pa.int64()),
            "source_row_id_2": pc.cast(source_pairs["source_row_id_2"], pa.int64()),
            "query_id_1": left,
            "query_id_2": right,
            "query_sim": query_sim,
            "answer_sim": answer_sim,
            "is_equivalent": equivalent_i64,
            "is_self_pair": self_pair,
        }
    )
    consensus = pa.table(
        {
            "query_id_low": left,
            "query_id_high": right,
            "first_pair_id": pair_ids,
            "evidence_pair_count": evidence,
            "non_equivalent_votes": non_equivalent_i64,
            "equivalent_votes": equivalent_i64,
            "ground_truth_label": equivalent_i8,
            "ground_truth_status": statuses,
            "is_self_pair": self_pair,
            "is_primary_evaluable": primary,
            "query_sim_min": query_sim,
            "query_sim_max": query_sim,
            "query_sim_mean": query_sim,
            "answer_sim_min": answer_sim,
            "answer_sim_max": answer_sim,
            "answer_sim_mean": answer_sim,
        }
    )

    tables = {
        "queries.parquet": queries,
        "query_answer_variants.parquet": variants,
        "pair_ground_truth.parquet": pair_ground_truth,
        "query_pair_consensus.parquet": consensus,
    }
    outputs: dict[str, dict[str, Any]] = {}
    for filename, table in tables.items():
        path = evaluation_dir / filename
        _write_parquet(path, table)
        outputs[filename] = {"rows": table.num_rows, "sha256": _sha256(path)}

    equivalent_count = int(pc.sum(equivalent_i64).as_py() or 0)
    manifest = {
        "schema_version": 1,
        "created_at": _utc_now(),
        "benchmark": "AnswerReuse-Arena-unique-semantic-pairs",
        "source": str(source_dir),
        "source_dataset_manifest_sha256": _sha256(source_dir / "dataset_manifest.json"),
        "source_queries_sha256": _sha256(source_dir / "train.parquet"),
        "source_pairs_sha256": _sha256(source_dir / "semantic_pairs.parquet"),
        "adaptation": (
            "one source row per exact prompt; one source row per unique semantic pair; "
            "no pair aggregation or relabelling"
        ),
        "ground_truth": "ground_truth_label = int(answer_sim >= 0.8)",
        "answer_ambiguity": (
            "not represented: AnswerReuse-Arena retains one canonical answer per exact prompt"
        ),
        "counts": {
            "source_rows": query_count,
            "source_pairs": pair_count,
            "unique_queries": query_count,
            "query_answer_variants": query_count,
            "queries_with_multiple_answers": 0,
            "unique_query_pairs": pair_count,
            "primary_evaluable_query_pairs": pair_count,
            "primary_non_equivalent_pairs": pair_count - equivalent_count,
            "primary_equivalent_pairs": equivalent_count,
            "queries_covered_by_primary_pairs": int(
                len(
                    set(source_pairs["query_id_1"].to_pylist())
                    | set(source_pairs["query_id_2"].to_pylist())
                )
            ),
        },
        "ground_truth_status_counts": {
            "consensus_equivalent": equivalent_count,
            "consensus_non_equivalent": pair_count - equivalent_count,
        },
        "primary_scoring": {
            "eligible_when": "is_primary_evaluable = true",
            "positive_label": "ground_truth_label = 1 (answer_sim >= 0.8; HIT expected)",
            "negative_label": "ground_truth_label = 0 (answer_sim < 0.8; MISS expected)",
        },
        "source_manifest_counts": {
            "unique_query_count": int(source_manifest["unique_query_count"]),
            "unique_semantic_pair_count": int(source_manifest["unique_semantic_pair_count"]),
        },
        "outputs": outputs,
    }
    _write_json(manifest_path, manifest)
    return manifest


def _qdrant_sqlite_key(point_id: int) -> str:
    return base64.b64encode(pickle.dumps(int(point_id))).decode("ascii")


def _point_vector(point: Any) -> np.ndarray:
    vector = point.vector
    if isinstance(vector, dict):
        if set(vector) != {""}:
            raise ValueError("query collection unexpectedly contains named vectors")
        vector = vector[""]
    value = np.asarray(vector, dtype=np.float32)
    if value.ndim != 1 or not np.isfinite(value).all():
        raise ValueError(f"invalid vector for point {point.id}")
    norm = float(np.linalg.norm(value))
    if norm <= 0:
        raise ValueError(f"zero-norm vector for point {point.id}")
    return value / norm


def _validate_pair_cosines(
    vectors: np.ndarray,
    pairs_path: Path,
    *,
    batch_size: int = 2048,
) -> dict[str, Any]:
    pairs = pq.read_table(
        pairs_path,
        columns=["query_id_1", "query_id_2", "query_sim"],
    )
    left = pairs["query_id_1"].combine_chunks().to_numpy(zero_copy_only=False)
    right = pairs["query_id_2"].combine_chunks().to_numpy(zero_copy_only=False)
    expected = pairs["query_sim"].combine_chunks().to_numpy(zero_copy_only=False)
    max_error = 0.0
    error_sum = 0.0
    for start in range(0, len(left), batch_size):
        stop = min(start + batch_size, len(left))
        observed = np.einsum(
            "ij,ij->i",
            np.asarray(vectors[left[start:stop]], dtype=np.float32),
            np.asarray(vectors[right[start:stop]], dtype=np.float32),
            optimize=True,
        )
        errors = np.abs(observed - expected[start:stop])
        max_error = max(max_error, float(errors.max(initial=0.0)))
        error_sum += float(errors.sum(dtype=np.float64))
    return {
        "pair_count": len(left),
        "max_abs_error": max_error,
        "mean_abs_error": error_sum / len(left) if len(left) else 0.0,
        "matched_at_atol_1e-5": bool(max_error <= 1e-5),
    }


def prepare_shared_vectors(
    source_dir: Path,
    evaluation_dir: Path,
    qdrant_dir: Path,
    shared_dir: Path,
    *,
    sqlite_batch_size: int = 500,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export only canonical AnswerReuse-Arena query vectors from local Qdrant."""
    if sqlite_batch_size < 1:
        raise ValueError("sqlite_batch_size must be positive")
    source_queries, _, source_manifest = _validate_source(source_dir)
    evaluation_manifest = evaluation_dir / "manifest.json"
    evaluation_queries = evaluation_dir / "queries.parquet"
    for path in (evaluation_manifest, evaluation_queries):
        if not path.exists():
            raise FileNotFoundError(path)
    import_manifest_path = qdrant_dir / "import_manifest.json"
    if not import_manifest_path.exists():
        raise FileNotFoundError(import_manifest_path)
    imported = json.loads(import_manifest_path.read_text(encoding="utf-8"))
    model = str(imported["model"])
    dim = int(imported["vector_dim"])
    collection = str(imported["query_collection"])
    database = qdrant_dir / "collection" / collection / "storage.sqlite"
    if not database.exists():
        raise FileNotFoundError(database)
    if model != source_manifest["embedding_model"]:
        raise ValueError("Qdrant embedding model differs from dataset manifest")

    texts_path = shared_dir / "texts.json"
    vectors_path = shared_dir / "vectors.npy"
    manifest_path = shared_dir / "manifest.json"
    _require_absent([texts_path, vectors_path, manifest_path], overwrite=overwrite)
    shared_dir.mkdir(parents=True, exist_ok=True)

    texts = source_queries["prompt"].to_pylist()
    source_ids = (
        source_queries["source_row_id"].combine_chunks().to_numpy(zero_copy_only=False)
    )
    source_to_query = {int(source_id): index for index, source_id in enumerate(source_ids)}
    if len(source_to_query) != len(source_ids):
        raise ValueError("canonical source_row_id must be unique")
    temporary_texts = texts_path.with_name(f".{texts_path.name}.{os.getpid()}.tmp")
    temporary_texts.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary_texts, texts_path)

    temporary_vectors = vectors_path.with_name(f".{vectors_path.name}.{os.getpid()}.tmp")
    if temporary_vectors.exists():
        temporary_vectors.unlink()
    output = np.lib.format.open_memmap(
        temporary_vectors,
        mode="w+",
        dtype=np.float32,
        shape=(len(texts), dim),
    )
    seen = np.zeros(len(texts), dtype=np.bool_)
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    started_at = _utc_now()
    try:
        connection.execute("PRAGMA query_only = ON")
        for start in range(0, len(source_ids), sqlite_batch_size):
            selected = source_ids[start : start + sqlite_batch_size]
            keys = [_qdrant_sqlite_key(int(source_id)) for source_id in selected]
            placeholders = ",".join("?" for _ in keys)
            rows = connection.execute(
                f"SELECT point FROM points WHERE id IN ({placeholders})", keys
            ).fetchall()
            if len(rows) != len(keys):
                raise ValueError(
                    f"Qdrant lookup returned {len(rows)}/{len(keys)} rows for batch {start}"
                )
            for (blob,) in rows:
                # This is a trusted local database created by this repository's
                # Qdrant import script; its PointStruct values are pickle-backed.
                point = pickle.loads(blob)
                source_id = int(point.id)
                query_id = source_to_query.get(source_id)
                if query_id is None:
                    raise ValueError(f"unexpected Qdrant point id {source_id}")
                if seen[query_id]:
                    raise ValueError(f"duplicate Qdrant point id {source_id}")
                output[query_id] = _point_vector(point)
                seen[query_id] = True
            if start == 0 or start + len(selected) == len(source_ids) or start % 5000 == 0:
                print(
                    f"exported {min(start + len(selected), len(source_ids)):,}/"
                    f"{len(source_ids):,} canonical query vectors",
                    flush=True,
                )
        if not seen.all():
            raise ValueError(f"missing {int(np.count_nonzero(~seen))} canonical query vectors")
        output.flush()
    finally:
        connection.close()
        del output
    os.replace(temporary_vectors, vectors_path)

    vectors = np.load(vectors_path, mmap_mode="r", allow_pickle=False)
    validation = _validate_pair_cosines(
        vectors,
        source_dir / "semantic_pairs.parquet",
    )
    if not validation["matched_at_atol_1e-5"]:
        raise ValueError(f"exported vectors do not reproduce source query_sim: {validation}")
    del vectors

    manifest = {
        "protocol": "shared exact-query embeddings for isolated pair episodes",
        "created_at": _utc_now(),
        "export_started_at": started_at,
        "benchmark": "AnswerReuse-Arena-unique-semantic-pairs",
        "queries": str(evaluation_queries),
        "queries_sha256": _sha256(evaluation_queries),
        "prepared_manifest_sha256": _sha256(evaluation_manifest),
        "prepared_counts": json.loads(evaluation_manifest.read_text(encoding="utf-8"))[
            "counts"
        ],
        "query_count": len(texts),
        "total_prepared_query_count": len(texts),
        "selection": {
            "max_pairs": 0,
            "selected_pairs": int(source_manifest["unique_semantic_pair_count"]),
            "sampling": "natural",
            "answer_policy": "all",
            "seed": 42,
        },
        "unique_text_count": len(texts),
        "embedding": {
            "source": "local_qdrant_sqlite",
            "model": model,
            "dimension": dim,
            "collection": collection,
            "canonical_source_rows_only": True,
        },
        "pair_cosine_validation": validation,
        "texts_sha256": _sha256(texts_path),
        "vectors_sha256": _sha256(vectors_path),
    }
    _write_json(manifest_path, manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--evaluation-dir", type=Path, default=DEFAULT_EVALUATION_DIR)
    parser.add_argument("--qdrant-dir", type=Path, default=DEFAULT_QDRANT_DIR)
    parser.add_argument("--shared-dir", type=Path, default=DEFAULT_SHARED_DIR)
    parser.add_argument("--sqlite-batch-size", type=int, default=500)
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--skip-shared", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.skip_evaluation:
        manifest = prepare_evaluation(
            args.source_dir,
            args.evaluation_dir,
            overwrite=args.overwrite,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)
    if not args.skip_shared:
        manifest = prepare_shared_vectors(
            args.source_dir,
            args.evaluation_dir,
            args.qdrant_dir,
            args.shared_dir,
            sqlite_batch_size=args.sqlite_batch_size,
            overwrite=args.overwrite,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
