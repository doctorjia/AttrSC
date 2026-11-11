#!/usr/bin/env python3
"""Build AnswerReuse-Arena from all unique queries in semantic-similar pairs.

Inclusion depends only on query cosine similarity. Answer cosine is computed
for every retained unique query pair and used as its equivalence label; it is
never used to decide whether either query enters the benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    from scripts.mine_lmarena_hard_negatives import _export_collection_sqlite
except ModuleNotFoundError as exc:
    if exc.name != "scripts":
        raise
    # ``python scripts/build_attrsc_lmarena_dataset.py`` places ``scripts/``
    # rather than the repository root on sys.path.
    from mine_lmarena_hard_negatives import _export_collection_sqlite


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO_ROOT / "data/lmarena_arena_human_preference_140k_qa/train.parquet"
DEFAULT_QDRANT_PATH = (
    REPO_ROOT / "data/lmarena_arena_human_preference_140k_qa/qdrant_qwen3_embedding_8b"
)
DEFAULT_IMPORT_MANIFEST = DEFAULT_QDRANT_PATH / "import_manifest.json"
DEFAULT_MINING_MANIFEST = (
    REPO_ROOT
    / "data/lmarena_arena_human_preference_140k_qa"
    / "hard_negative_candidates_qwen3_embedding_8b/mining_manifest.json"
)
DEFAULT_REFERENCE = REPO_ROOT / "data/vCache_SBLAClean/train.parquet"
DEFAULT_OUTPUT = REPO_ROOT / "data/AnswerReuse-Arena"
DEFAULT_QUERY_COLLECTION = "lmarena_qa_queries_qwen3_embedding_8b"
DEFAULT_ANSWER_COLLECTION = "lmarena_qa_answers_qwen3_embedding_8b"

REFERENCE_COLUMNS = (
    "id", "prompt", "ID_Set", "dataset_name",
    "emb_text-embedding-3-large", "emb_text-embedding-3-large_lat",
    "emb_text-embedding-3-small", "emb_text-embedding-3-small_lat",
    "response_gpt-4o-mini", "response_gpt-4o-mini_lat",
    "response_gpt-4.1-nano", "response_gpt-4.1-nano_lat",
    "emb_gte", "emb_gte_lat", "emb_gte_ft", "emb_gte_ft_lat",
    "emb_e5_large_v2", "emb_e5_large_v2_lat",
    "emb_e5_large_v2_ft", "emb_e5_large_v2_ft_lat",
)
OUTPUT_REFERENCE_COLUMNS = (
    "id", "prompt", "ID_Set", "dataset_name", "response_gpt-4.1-nano"
)


@dataclass(frozen=True)
class SemanticScanResult:
    degrees: np.ndarray
    max_similarities: np.ndarray
    source_pair_id_1: np.ndarray
    source_pair_id_2: np.ndarray
    query_similarities: np.ndarray

    @property
    def pair_count(self) -> int:
        return len(self.source_pair_id_1)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _output_schema(reference_path: Path) -> pa.Schema:
    reference = pq.ParquetFile(reference_path).schema_arrow.remove_metadata()
    if tuple(reference.names) != REFERENCE_COLUMNS:
        raise ValueError(
            "reference schema columns do not match vCache_SBLAClean: "
            f"{reference.names}"
        )
    compact = pa.schema([reference.field(name) for name in OUTPUT_REFERENCE_COLUMNS])
    return (
        compact.append(pa.field("source_row_id", pa.int64()))
        .append(pa.field("source_occurrence_count", pa.int32()))
        .append(pa.field("semantic_neighbor_count", pa.int64()))
        .append(pa.field("equivalent_neighbor_count", pa.int64()))
        .append(pa.field("non_equivalent_neighbor_count", pa.int64()))
        .append(pa.field("max_query_sim", pa.float32()))
    )


def _save_checkpoint(
    path: Path,
    *,
    next_outer: int,
    rows: int,
    dim: int,
    block_size: int,
    query_min: float,
    degrees: np.ndarray,
    max_similarities: np.ndarray,
    pair_id_1: np.ndarray,
    pair_id_2: np.ndarray,
    query_similarities: np.ndarray,
) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            next_outer=np.int64(next_outer), rows=np.int64(rows), dim=np.int64(dim),
            block_size=np.int64(block_size), query_min=np.float64(query_min),
            degrees=degrees, max_similarities=max_similarities,
            pair_id_1=pair_id_1, pair_id_2=pair_id_2,
            query_similarities=query_similarities,
        )
    os.replace(tmp, path)


def scan_semantic_neighbors(
    vectors: np.ndarray,
    *,
    query_min: float = 0.8,
    block_size: int = 1024,
    checkpoint_path: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> SemanticScanResult:
    """Exactly enumerate all source query pairs above ``query_min``."""
    if vectors.ndim != 2:
        raise ValueError(f"query vectors must be 2D, got shape {vectors.shape}")
    if not 0.0 <= query_min < 1.0:
        raise ValueError("query_min must be in [0, 1)")
    if block_size < 1:
        raise ValueError("block_size must be positive")

    rows, dim = vectors.shape
    total_outer = math.ceil(rows / block_size)
    degrees = np.zeros(rows, dtype=np.int64)
    max_similarities = np.full(rows, -1.0, dtype=np.float32)
    pair_1 = np.empty(0, dtype=np.int64)
    pair_2 = np.empty(0, dtype=np.int64)
    pair_sims = np.empty(0, dtype=np.float32)
    next_outer = 0

    if checkpoint_path is not None and checkpoint_path.exists():
        with np.load(checkpoint_path) as saved:
            expected = {"rows": rows, "dim": dim, "block_size": block_size, "query_min": query_min}
            actual = {key: saved[key].item() for key in expected}
            mismatches = [key for key in expected if actual[key] != expected[key]]
            if mismatches:
                raise ValueError(
                    "semantic scan checkpoint is incompatible: " + ", ".join(mismatches)
                )
            next_outer = int(saved["next_outer"].item())
            degrees = saved["degrees"].astype(np.int64, copy=True)
            max_similarities = saved["max_similarities"].astype(np.float32, copy=True)
            pair_1 = saved["pair_id_1"].astype(np.int64, copy=True)
            pair_2 = saved["pair_id_2"].astype(np.int64, copy=True)
            pair_sims = saved["query_similarities"].astype(np.float32, copy=True)
        if progress:
            progress(f"resuming semantic scan at outer block {next_outer}/{total_outer}")

    for outer_index in range(next_outer, total_outer):
        outer_start = outer_index * block_size
        outer_stop = min(outer_start + block_size, rows)
        query_outer = np.asarray(vectors[outer_start:outer_stop], dtype=np.float32)
        if not np.isfinite(query_outer).all():
            raise ValueError(f"query vectors contain NaN or infinity in block {outer_index}")
        block_1: list[np.ndarray] = []
        block_2: list[np.ndarray] = []
        block_sims: list[np.ndarray] = []

        for inner_index in range(outer_index + 1):
            inner_start = inner_index * block_size
            inner_stop = min(inner_start + block_size, rows)
            query_inner = np.asarray(vectors[inner_start:inner_stop], dtype=np.float32)
            scores = np.matmul(query_outer, query_inner.T)
            mask = scores > query_min
            if inner_index == outer_index:
                mask[np.triu_indices(mask.shape[0], k=0)] = False
            outer_offsets, inner_offsets = np.nonzero(mask)
            if not len(outer_offsets):
                continue
            outer_ids = outer_offsets.astype(np.int64, copy=False) + outer_start
            inner_ids = inner_offsets.astype(np.int64, copy=False) + inner_start
            similarities = scores[outer_offsets, inner_offsets].astype(np.float32, copy=False)
            np.add.at(degrees, outer_ids, 1)
            np.add.at(degrees, inner_ids, 1)
            np.maximum.at(max_similarities, outer_ids, similarities)
            np.maximum.at(max_similarities, inner_ids, similarities)
            block_1.append(inner_ids.copy())
            block_2.append(outer_ids.copy())
            block_sims.append(similarities.copy())

        if block_1:
            pair_1 = np.concatenate((pair_1, *block_1))
            pair_2 = np.concatenate((pair_2, *block_2))
            pair_sims = np.concatenate((pair_sims, *block_sims))
        if checkpoint_path is not None:
            _save_checkpoint(
                checkpoint_path,
                next_outer=outer_index + 1, rows=rows, dim=dim,
                block_size=block_size, query_min=query_min,
                degrees=degrees, max_similarities=max_similarities,
                pair_id_1=pair_1, pair_id_2=pair_2,
                query_similarities=pair_sims,
            )
        if progress:
            progress(
                f"completed semantic scan block {outer_index + 1}/{total_outer}; "
                f"pairs={len(pair_1):,}; source endpoints={np.count_nonzero(degrees):,}"
            )

    return SemanticScanResult(degrees, max_similarities, pair_1, pair_2, pair_sims)


def _canonical_endpoint_rows(
    questions: pa.ChunkedArray,
    endpoint_ids: np.ndarray,
    source_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    endpoint_questions = pc.take(questions, pa.array(endpoint_ids, type=pa.int64())).to_pylist()
    prompt_to_query: dict[str, int] = {}
    canonical_ids: list[int] = []
    occurrences: list[int] = []
    source_to_query = np.full(source_rows, -1, dtype=np.int64)
    for source_id, question in zip(endpoint_ids.tolist(), endpoint_questions, strict=True):
        query_id = prompt_to_query.get(question)
        if query_id is None:
            query_id = len(canonical_ids)
            prompt_to_query[question] = query_id
            canonical_ids.append(source_id)
            occurrences.append(0)
        occurrences[query_id] += 1
        source_to_query[source_id] = query_id
    return (
        np.asarray(canonical_ids, dtype=np.int64),
        np.asarray(occurrences, dtype=np.int32),
        source_to_query,
    )


def build_unique_pair_table(
    scan: SemanticScanResult,
    source_to_query: np.ndarray,
    canonical_ids: np.ndarray,
    query_vectors: np.ndarray,
    answer_vectors: np.ndarray,
    *,
    query_min: float,
    answer_equivalence_min: float,
) -> pa.Table:
    """Deduplicate source pairs and compute canonical query/answer cosines."""
    left = source_to_query[scan.source_pair_id_1]
    right = source_to_query[scan.source_pair_id_2]
    if np.any(left < 0) or np.any(right < 0):
        raise ValueError("semantic pair endpoint is missing from the query table")
    low = np.minimum(left, right)
    high = np.maximum(left, right)
    non_self = low != high
    low = low[non_self]
    high = high[non_self]
    query_count = len(canonical_ids)
    keys = low * query_count + high
    _, first = np.unique(keys, return_index=True)
    first.sort()
    low = low[first]
    high = high[first]

    source_1 = canonical_ids[low]
    source_2 = canonical_ids[high]
    q_sim = np.einsum(
        "ij,ij->i",
        np.asarray(query_vectors[source_1], dtype=np.float32),
        np.asarray(query_vectors[source_2], dtype=np.float32),
        optimize=True,
    ).astype(np.float32, copy=False)
    a_sim = np.einsum(
        "ij,ij->i",
        np.asarray(answer_vectors[source_1], dtype=np.float32),
        np.asarray(answer_vectors[source_2], dtype=np.float32),
        optimize=True,
    ).astype(np.float32, copy=False)
    if np.any(q_sim <= query_min):
        raise ValueError("canonical exact-prompt deduplication produced a pair below query_min")
    return pa.table(
        {
            "pair_id": pa.array(np.arange(len(low), dtype=np.int64)),
            "query_id_1": pa.array(low, type=pa.int64()),
            "query_id_2": pa.array(high, type=pa.int64()),
            "source_row_id_1": pa.array(source_1, type=pa.int64()),
            "source_row_id_2": pa.array(source_2, type=pa.int64()),
            "query_sim": pa.array(q_sim, type=pa.float32()),
            "answer_sim": pa.array(a_sim, type=pa.float32()),
            "is_equivalent": pa.array(a_sim >= answer_equivalence_min, type=pa.bool_()),
        }
    )


def _query_pair_stats(pair_table: pa.Table, query_count: int) -> tuple[np.ndarray, ...]:
    left = pair_table["query_id_1"].to_numpy(zero_copy_only=False)
    right = pair_table["query_id_2"].to_numpy(zero_copy_only=False)
    equivalent = pair_table["is_equivalent"].to_numpy(zero_copy_only=False)
    similarities = pair_table["query_sim"].to_numpy(zero_copy_only=False)
    degree = np.bincount(np.concatenate((left, right)), minlength=query_count).astype(np.int64)
    equivalent_degree = np.bincount(
        np.concatenate((left[equivalent], right[equivalent])), minlength=query_count
    ).astype(np.int64)
    max_similarity = np.full(query_count, -1.0, dtype=np.float32)
    np.maximum.at(max_similarity, left, similarities)
    np.maximum.at(max_similarity, right, similarities)
    return degree, equivalent_degree, degree - equivalent_degree, max_similarity


def write_dataset(
    source_path: Path,
    reference_path: Path,
    output_dir: Path,
    *,
    scan: SemanticScanResult,
    query_vectors: np.ndarray,
    answer_vectors: np.ndarray,
    query_min: float,
    answer_equivalence_min: float,
    embedding_model: str | None,
    source_sha256: str | None,
    overwrite: bool = False,
    compression: str = "zstd",
) -> dict[str, Any]:
    """Materialize unique queries plus pair-level cosine equivalence evidence."""
    for path in (source_path, reference_path):
        if not path.exists():
            raise FileNotFoundError(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "train.parquet"
    pair_path = output_dir / "semantic_pairs.parquet"
    if (output_path.exists() or pair_path.exists()) and not overwrite:
        raise FileExistsError(f"output already exists under {output_dir}; pass --overwrite")

    source = pq.read_table(source_path, columns=["question", "answer"])
    if len(scan.degrees) != source.num_rows:
        raise ValueError("semantic scan row count does not match source dataset")
    endpoint_ids = np.flatnonzero(scan.degrees).astype(np.int64, copy=False)
    canonical_ids, occurrences, source_to_query = _canonical_endpoint_rows(
        source["question"], endpoint_ids, source.num_rows
    )
    pair_table = build_unique_pair_table(
        scan, source_to_query, canonical_ids, query_vectors, answer_vectors,
        query_min=query_min, answer_equivalence_min=answer_equivalence_min,
    )
    degree, eq_degree, neq_degree, max_similarity = _query_pair_stats(
        pair_table, len(canonical_ids)
    )
    duplicate_only = degree == 0
    # These prompts participated only in source-row pairs whose two endpoints
    # have identical text. They remain valid benchmark members after exact-text
    # deduplication even though the resulting unique-query graph has no edge.
    max_similarity[duplicate_only] = scan.max_similarities[canonical_ids[duplicate_only]]

    row_count = len(canonical_ids)
    schema = _output_schema(reference_path)
    ids = np.arange(row_count, dtype=np.int64)
    populated: dict[str, pa.Array | pa.ChunkedArray] = {
        "id": pa.array(ids),
        "prompt": pc.take(source["question"], pa.array(canonical_ids)),
        "ID_Set": pa.array(ids),
        "dataset_name": pa.array(["AnswerReuse-Arena"] * row_count),
        "response_gpt-4.1-nano": pc.take(source["answer"], pa.array(canonical_ids)),
        "source_row_id": pa.array(canonical_ids),
        "source_occurrence_count": pa.array(occurrences),
        "semantic_neighbor_count": pa.array(degree),
        "equivalent_neighbor_count": pa.array(eq_degree),
        "non_equivalent_neighbor_count": pa.array(neq_degree),
        "max_query_sim": pa.array(max_similarity),
    }
    query_table = pa.Table.from_arrays([populated[field.name] for field in schema], schema=schema)

    tmp_query = output_dir / f".train.parquet.{os.getpid()}.tmp"
    tmp_pair = output_dir / f".semantic_pairs.parquet.{os.getpid()}.tmp"
    pq.write_table(query_table, tmp_query, compression=compression,
                   use_dictionary=["dataset_name"], write_statistics=True)
    pq.write_table(pair_table, tmp_pair, compression=compression, write_statistics=True)
    os.replace(tmp_query, output_path)
    os.replace(tmp_pair, pair_path)

    equivalent_sum = pc.sum(pc.cast(pair_table["is_equivalent"], pa.int64())).as_py()
    equivalent_pairs = int(equivalent_sum or 0)
    result = {
        "schema_version": 2,
        "created_at": _utc_now(),
        "benchmark": "AnswerReuse-Arena",
        "source": str(source_path),
        "source_sha256": source_sha256 or _sha256(source_path),
        "embedding_model": embedding_model,
        "selection": {"query_sim": f"> {query_min}", "answer_sim": "not filtered"},
        "equivalence": {"is_equivalent": f"answer_sim >= {answer_equivalence_min}"},
        "deduplication": "exact prompt text; lowest source_row_id is canonical",
        "source_semantic_pair_count": scan.pair_count,
        "source_endpoint_count": int(len(endpoint_ids)),
        "unique_query_count": row_count,
        "unique_semantic_pair_count": pair_table.num_rows,
        "equivalent_pair_count": equivalent_pairs,
        "non_equivalent_pair_count": pair_table.num_rows - equivalent_pairs,
        "duplicate_endpoint_rows_removed": int(len(endpoint_ids) - row_count),
        "self_pairs_removed_after_query_deduplication": int(np.count_nonzero(
            source_to_query[scan.source_pair_id_1] == source_to_query[scan.source_pair_id_2]
        )),
        "duplicate_only_unique_query_count": int(np.count_nonzero(duplicate_only)),
        "query_columns": schema.names,
        "pair_columns": pair_table.column_names,
        "id_set_semantics": (
            "one unique ID_Set per exact prompt; equivalence lives in semantic_pairs.parquet"
        ),
        "outputs": {
            "queries": {"path": str(output_path), "bytes": output_path.stat().st_size,
                        "sha256": _sha256(output_path)},
            "semantic_pairs": {"path": str(pair_path), "bytes": pair_path.stat().st_size,
                               "sha256": _sha256(pair_path)},
        },
    }
    manifest_path = output_dir / "dataset_manifest.json"
    tmp_manifest = output_dir / f".dataset_manifest.json.{os.getpid()}.tmp"
    tmp_manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    return result


def build_dataset(
    source_path: Path,
    qdrant_path: Path,
    import_manifest_path: Path,
    mining_manifest_path: Path,
    reference_path: Path,
    output_dir: Path,
    *,
    query_collection: str = DEFAULT_QUERY_COLLECTION,
    answer_collection: str = DEFAULT_ANSWER_COLLECTION,
    query_vectors_path: Path | None = None,
    answer_vectors_path: Path | None = None,
    query_min: float = 0.8,
    answer_equivalence_min: float = 0.8,
    block_size: int = 1024,
    export_batch_size: int = 256,
    overwrite: bool = False,
    compression: str = "zstd",
    keep_vectors: bool = False,
) -> dict[str, Any]:
    imported = _read_json(import_manifest_path)
    mined = _read_json(mining_manifest_path)
    rows, dim = int(imported["source_rows"]), int(imported["vector_dim"])
    if imported.get("status") != "complete":
        raise ValueError("embedding import is not complete")
    if imported.get("query_collection") != query_collection:
        raise ValueError("query collection does not match import manifest")
    if imported.get("answer_collection") != answer_collection:
        raise ValueError("answer collection does not match import manifest")
    if mined.get("status") != "complete":
        raise ValueError("reference semantic-pair mining is not complete")
    if float(mined.get("query_min", -1)) != query_min:
        raise ValueError("query_min does not match reference mining manifest")
    if mined.get("source_sha256") != imported.get("source_sha256"):
        raise ValueError("import and mining manifests refer to different sources")

    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / name).exists() for name in ("train.parquet", "semantic_pairs.parquet")):
        if not overwrite:
            raise FileExistsError(f"output already exists under {output_dir}; pass --overwrite")
    query_path = query_vectors_path or output_dir / ".query_vectors.npy"
    answer_path = answer_vectors_path or output_dir / ".answer_vectors.npy"
    if query_vectors_path is None:
        _export_collection_sqlite(qdrant_path, query_collection, query_path,
                                  rows, dim, export_batch_size)
    if answer_vectors_path is None:
        _export_collection_sqlite(qdrant_path, answer_collection, answer_path,
                                  rows, dim, export_batch_size)
    query_vectors = np.load(query_path, mmap_mode="r")
    answer_vectors = np.load(answer_path, mmap_mode="r")
    for name, vectors in (("query", query_vectors), ("answer", answer_vectors)):
        if vectors.shape != (rows, dim) or vectors.dtype != np.float32:
            raise ValueError(f"{name} vector matrix is incompatible: {vectors.shape}, {vectors.dtype}")

    checkpoint_path = output_dir / ".semantic_scan_checkpoint.npz"
    scan = scan_semantic_neighbors(
        query_vectors, query_min=query_min, block_size=block_size,
        checkpoint_path=checkpoint_path, progress=lambda message: print(message, flush=True),
    )
    expected_pairs = int(mined["query_candidates"])
    if scan.pair_count != expected_pairs:
        raise ValueError(
            f"semantic scan found {scan.pair_count} pairs, reference mining found {expected_pairs}"
        )
    result = write_dataset(
        source_path, reference_path, output_dir,
        scan=scan, query_vectors=query_vectors, answer_vectors=answer_vectors,
        query_min=query_min, answer_equivalence_min=answer_equivalence_min,
        embedding_model=imported.get("model"), source_sha256=imported.get("source_sha256"),
        overwrite=overwrite, compression=compression,
    )
    result["semantic_pair_validation"] = {
        "reference_manifest": str(mining_manifest_path),
        "expected": expected_pairs, "observed": scan.pair_count, "matched": True,
    }
    manifest_path = output_dir / "dataset_manifest.json"
    tmp_manifest = output_dir / f".dataset_manifest.json.{os.getpid()}.tmp"
    tmp_manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    checkpoint_path.unlink(missing_ok=True)
    del query_vectors, answer_vectors
    if not keep_vectors:
        if query_vectors_path is None:
            query_path.unlink(missing_ok=True)
        if answer_vectors_path is None:
            answer_path.unlink(missing_ok=True)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--qdrant-path", type=Path, default=DEFAULT_QDRANT_PATH)
    parser.add_argument("--import-manifest", type=Path, default=DEFAULT_IMPORT_MANIFEST)
    parser.add_argument("--mining-manifest", type=Path, default=DEFAULT_MINING_MANIFEST)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--query-collection", default=DEFAULT_QUERY_COLLECTION)
    parser.add_argument("--answer-collection", default=DEFAULT_ANSWER_COLLECTION)
    parser.add_argument("--query-vectors", type=Path)
    parser.add_argument("--answer-vectors", type=Path)
    parser.add_argument("--query-min", type=float, default=0.8)
    parser.add_argument("--answer-equivalence-min", type=float, default=0.8)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--export-batch-size", type=int, default=256)
    parser.add_argument("--compression", choices=("zstd", "snappy"), default="zstd")
    parser.add_argument("--keep-vectors", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_dataset(
        args.source.resolve(), args.qdrant_path.resolve(), args.import_manifest.resolve(),
        args.mining_manifest.resolve(), args.reference.resolve(), args.output.resolve(),
        query_collection=args.query_collection, answer_collection=args.answer_collection,
        query_vectors_path=args.query_vectors.resolve() if args.query_vectors else None,
        answer_vectors_path=args.answer_vectors.resolve() if args.answer_vectors else None,
        query_min=args.query_min, answer_equivalence_min=args.answer_equivalence_min,
        block_size=args.block_size, export_batch_size=args.export_batch_size,
        overwrite=args.overwrite, compression=args.compression, keep_vectors=args.keep_vectors,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
