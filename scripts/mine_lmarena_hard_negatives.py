#!/usr/bin/env python3
"""Mine LM Arena semantic hard-negative candidates from paired Qdrant vectors.

The script performs an exact, blockwise scan of query-query cosine similarity.
It computes answer-answer similarity only for query pairs above ``query_min``
and writes only pairs whose answer similarity is below ``answer_max``.  No full
pairwise matrix is materialized or persisted.

The local Qdrant SQLite files are streamed into normalized ``.npy`` memmaps
without eagerly loading payloads. Mining is resumable at the outer-block
boundary; each completed block has an atomic marker and up to one Parquet file
per similarity band.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pickle
import shutil
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QDRANT_PATH = (
    REPO_ROOT / "data/lmarena_arena_human_preference_140k_qa/qdrant_qwen3_embedding_8b"
)
DEFAULT_OUTPUT = (
    REPO_ROOT / "data/lmarena_arena_human_preference_140k_qa/"
    "hard_negative_candidates_qwen3_embedding_8b"
)
DEFAULT_QUERY_COLLECTION = "lmarena_qa_queries_qwen3_embedding_8b"
DEFAULT_ANSWER_COLLECTION = "lmarena_qa_answers_qwen3_embedding_8b"
BANDS = (80, 85, 90)


@dataclass(frozen=True)
class MiningConfig:
    qdrant_path: Path
    import_manifest: Path
    output_dir: Path
    query_collection: str
    answer_collection: str
    query_min: float = 0.8
    answer_max: float = 0.8
    band_085: float = 0.85
    band_090: float = 0.9
    block_size: int = 1024
    export_batch_size: int = 256
    answer_chunk_size: int = 4096
    compression: str = "zstd"
    min_free_gb: float = 20.0
    max_output_gb: float = 80.0
    keep_vectors: bool = False
    max_outer_blocks: int | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_config(config: MiningConfig) -> dict[str, Any]:
    if not config.qdrant_path.is_dir():
        raise FileNotFoundError(config.qdrant_path)
    if not config.import_manifest.is_file():
        raise FileNotFoundError(config.import_manifest)
    if not (0.0 <= config.query_min < config.band_085 < config.band_090 <= 1.0):
        raise ValueError("thresholds must satisfy query_min < band_085 < band_090 <= 1")
    if not (-1.0 <= config.answer_max <= 1.0):
        raise ValueError("answer_max must be in [-1, 1]")
    if config.block_size < 1 or config.export_batch_size < 1 or config.answer_chunk_size < 1:
        raise ValueError("batch and block sizes must be positive")
    if config.min_free_gb < 0 or config.max_output_gb <= 0:
        raise ValueError("storage limits must be positive")

    source = _read_json(config.import_manifest)
    required = ("source_rows", "vector_dim", "query_points", "answer_points")
    missing = [key for key in required if key not in source]
    if missing:
        raise ValueError(f"import manifest is missing fields: {', '.join(missing)}")
    rows = int(source["source_rows"])
    if source.get("status") != "complete":
        raise ValueError(f"embedding import is not complete: status={source.get('status')!r}")
    if int(source["query_points"]) != rows or int(source["answer_points"]) != rows:
        raise ValueError("query and answer collection counts do not match source_rows")
    if source.get("query_collection") != config.query_collection:
        raise ValueError("query collection does not match import manifest")
    if source.get("answer_collection") != config.answer_collection:
        raise ValueError("answer collection does not match import manifest")
    return source


def _config_signature(config: MiningConfig, source: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "source_sha256": source.get("source_sha256"),
        "source_rows": int(source["source_rows"]),
        "model": source.get("model"),
        "vector_dim": int(source["vector_dim"]),
        "query_collection": config.query_collection,
        "answer_collection": config.answer_collection,
        "query_min": config.query_min,
        "answer_max": config.answer_max,
        "band_085": config.band_085,
        "band_090": config.band_090,
        "block_size": config.block_size,
    }


def _validate_existing_manifest(existing: dict[str, Any], expected: dict[str, Any]) -> None:
    mismatches = [key for key, value in expected.items() if existing.get(key) != value]
    if mismatches:
        details = ", ".join(
            f"{key}: existing={existing.get(key)!r}, requested={expected[key]!r}"
            for key in mismatches
        )
        raise ValueError(f"output manifest has incompatible settings ({details})")


def _normalized_rows(vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"expected a 2D vector batch, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("embedding batch contains NaN or infinity")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("embedding batch contains a zero vector")
    values /= norms
    return values


def _export_collection_sqlite(
    qdrant_path: Path,
    collection: str,
    target: Path,
    rows: int,
    dim: int,
    batch_size: int,
) -> None:
    if target.exists():
        existing = np.load(target, mmap_mode="r")
        if existing.shape == (rows, dim) and existing.dtype == np.float32:
            print(f"reusing exported vectors: {target}", flush=True)
            return
        raise ValueError(f"existing vector export has incompatible shape or dtype: {target}")

    collection_path = qdrant_path / "collection" / collection
    database = collection_path / "storage.sqlite"
    if not database.is_file():
        raise FileNotFoundError(database)
    target.parent.mkdir(parents=True, exist_ok=True)
    for stale in target.parent.glob(f".{target.name}.*.tmp"):
        stale.unlink()
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    output = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(rows, dim))
    seen = np.zeros(rows, dtype=np.bool_)
    exported = 0
    started = time.monotonic()
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only = ON")
        stored_rows = int(connection.execute("SELECT COUNT(*) FROM points").fetchone()[0])
        if stored_rows != rows:
            raise ValueError(f"{collection} contains {stored_rows} points, expected {rows}")
        cursor = connection.execute("SELECT point FROM points")
        while True:
            stored = cursor.fetchmany(batch_size)
            if not stored:
                break
            # This database was created locally by embed_lmarena_qdrant.py.
            # Streaming one trusted PointStruct pickle at a time avoids
            # QdrantLocal.load(), whose fetchall eagerly expands every payload.
            points = [pickle.loads(row[0]) for row in stored]
            ids = np.asarray([point.id for point in points], dtype=np.int64)
            if np.any(ids < 0) or np.any(ids >= rows):
                raise ValueError(f"{collection} contains a point id outside [0, {rows})")
            if np.any(seen[ids]):
                raise ValueError(f"{collection} contains duplicate point ids")
            raw_vectors = []
            for point in points:
                vector = point.vector
                if isinstance(vector, dict):
                    if set(vector) != {""}:
                        raise ValueError(f"{collection} unexpectedly contains named vectors")
                    vector = vector[""]
                raw_vectors.append(vector)
            batch = _normalized_rows(np.asarray(raw_vectors, dtype=np.float32))
            if batch.shape[1] != dim:
                raise ValueError(f"{collection} vector dimension is {batch.shape[1]}, expected {dim}")
            output[ids] = batch
            seen[ids] = True
            exported += len(ids)
            if exported == rows or exported % max(batch_size * 20, 1) == 0:
                elapsed = max(time.monotonic() - started, 1e-9)
                print(
                    f"exporting {collection}: {exported:,}/{rows:,} "
                    f"({exported / elapsed:.1f} vectors/s)",
                    flush=True,
                )
        if exported != rows or not seen.all():
            raise ValueError(f"{collection} export is incomplete: exported={exported}, expected={rows}")
        output.flush()
        del output
        os.replace(tmp, target)
    except BaseException:
        del output
        raise
    finally:
        connection.close()


def export_vectors(config: MiningConfig, source: dict[str, Any]) -> tuple[Path, Path]:
    rows = int(source["source_rows"])
    dim = int(source["vector_dim"])
    vectors_dir = config.output_dir / "_vectors"
    query_path = vectors_dir / "queries.npy"
    answer_path = vectors_dir / "answers.npy"
    if query_path.exists() and answer_path.exists():
        for path in (query_path, answer_path):
            existing = np.load(path, mmap_mode="r")
            if existing.shape != (rows, dim) or existing.dtype != np.float32:
                raise ValueError(f"existing vector export is incompatible: {path}")
        print("reusing complete query and answer vector exports", flush=True)
        return query_path, answer_path

    for collection, target in (
        (config.query_collection, query_path),
        (config.answer_collection, answer_path),
    ):
        if target.exists():
            existing = np.load(target, mmap_mode="r")
            if existing.shape != (rows, dim) or existing.dtype != np.float32:
                raise ValueError(f"existing vector export is incompatible: {target}")
            print(f"reusing exported vectors: {target}", flush=True)
            continue
        print(f"streaming vectors from SQLite for {collection}", flush=True)
        _export_collection_sqlite(
            config.qdrant_path,
            collection,
            target,
            rows,
            dim,
            config.export_batch_size,
        )
        gc.collect()
        print(f"finished SQLite vector export for {collection}", flush=True)
    print("finished vector exports; starting blockwise similarity scan", flush=True)
    return query_path, answer_path


def _band_for_scores(scores: np.ndarray, band_085: float, band_090: float) -> np.ndarray:
    bands = np.full(scores.shape, 80, dtype=np.uint8)
    bands[scores > band_085] = 85
    bands[scores > band_090] = 90
    return bands


def iter_hard_negative_batches(
    query_outer: np.ndarray,
    query_inner: np.ndarray,
    answers: np.ndarray,
    outer_start: int,
    inner_start: int,
    query_min: float,
    answer_max: float,
    band_085: float,
    band_090: float,
    answer_chunk_size: int,
    same_block: bool,
    precomputed_scores: np.ndarray | None = None,
) -> Iterator[tuple[int, dict[str, np.ndarray], int]]:
    """Yield retained candidate columns by band, plus pre-answer-filter chunk size."""
    scores = (
        np.matmul(query_outer, query_inner.T)
        if precomputed_scores is None
        else precomputed_scores
    )
    mask = scores > query_min
    if same_block:
        # outer row id must be greater than inner column id: excludes diagonal
        # and keeps each symmetric pair exactly once.
        mask[np.triu_indices(mask.shape[0], k=0)] = False
    outer_offsets, inner_offsets = np.nonzero(mask)

    for start in range(0, len(outer_offsets), answer_chunk_size):
        stop = min(start + answer_chunk_size, len(outer_offsets))
        outer_ids = outer_offsets[start:stop].astype(np.int64, copy=False) + outer_start
        inner_ids = inner_offsets[start:stop].astype(np.int64, copy=False) + inner_start
        q_scores = scores[outer_offsets[start:stop], inner_offsets[start:stop]].astype(
            np.float32, copy=False
        )
        a_scores = np.einsum(
            "ij,ij->i",
            np.asarray(answers[outer_ids], dtype=np.float32),
            np.asarray(answers[inner_ids], dtype=np.float32),
            optimize=True,
        ).astype(np.float32, copy=False)
        keep = a_scores < answer_max
        if not np.any(keep):
            continue
        outer_ids = outer_ids[keep]
        inner_ids = inner_ids[keep]
        q_scores = q_scores[keep]
        a_scores = a_scores[keep]
        bands = _band_for_scores(q_scores, band_085, band_090)
        for band in BANDS:
            selected = bands == band
            if not np.any(selected):
                continue
            yield (
                band,
                {
                    "query_id_1": inner_ids[selected].astype(np.uint32, copy=False),
                    "query_id_2": outer_ids[selected].astype(np.uint32, copy=False),
                    "query_similarity": q_scores[selected],
                    "answer_similarity": a_scores[selected],
                    "query_band": bands[selected],
                },
                stop - start,
            )


def _result_schema() -> Any:
    import pyarrow as pa

    return pa.schema(
        [
            ("query_id_1", pa.uint32()),
            ("query_id_2", pa.uint32()),
            ("query_similarity", pa.float32()),
            ("answer_similarity", pa.float32()),
            ("query_band", pa.uint8()),
        ]
    )


def _directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _completed_markers(output_dir: Path) -> list[dict[str, Any]]:
    marker_dir = output_dir / "_completed"
    markers: list[dict[str, Any]] = []
    index = 0
    while True:
        marker = marker_dir / f"outer-{index:05d}.json"
        if not marker.exists():
            break
        value = _read_json(marker)
        if int(value.get("outer_block", -1)) != index:
            raise ValueError(f"invalid completion marker: {marker}")
        markers.append(value)
        index += 1
    return markers


def _summarize_markers(markers: list[dict[str, Any]]) -> tuple[int, dict[str, int], int]:
    retained = {str(band): 0 for band in BANDS}
    query_candidates = 0
    compared_pairs = 0
    for marker in markers:
        query_candidates += int(marker["query_candidates"])
        compared_pairs += int(marker["compared_pairs"])
        for band in BANDS:
            retained[str(band)] += int(marker["retained_by_band"].get(str(band), 0))
    return query_candidates, retained, compared_pairs


def mine(config: MiningConfig) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = _validate_config(config)
    signature = _config_signature(config, source)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = config.output_dir / "mining_manifest.json"
    existing = _read_json(manifest_path) if manifest_path.exists() else None
    if existing is not None:
        _validate_existing_manifest(existing, signature)

    rows = int(source["source_rows"])
    dim = int(source["vector_dim"])
    total_outer_blocks = math.ceil(rows / config.block_size)
    if (
        existing is not None
        and existing.get("status") == "complete"
        and int(existing.get("completed_outer_blocks", -1)) == total_outer_blocks
    ):
        print(f"mining output is already complete: {manifest_path}", flush=True)
        return existing
    manifest = {
        **signature,
        "status": "exporting_vectors",
        "qdrant_path": str(config.qdrant_path.resolve()),
        "output_dir": str(config.output_dir.resolve()),
        "started_at": (existing or {}).get("started_at", _utc_now()),
        "updated_at": _utc_now(),
        "total_outer_blocks": total_outer_blocks,
        "completed_outer_blocks": 0,
        "query_candidates": 0,
        "retained_by_band": {str(band): 0 for band in BANDS},
        "compared_pairs": 0,
    }
    _atomic_json(manifest_path, manifest)

    try:
        query_path, answer_path = export_vectors(config, source)
        queries = np.load(query_path, mmap_mode="r")
        answers = np.load(answer_path, mmap_mode="r")
        if queries.shape != (rows, dim) or answers.shape != (rows, dim):
            raise ValueError("exported vector matrix shape does not match manifest")

        markers = _completed_markers(config.output_dir)
        query_candidates, retained_by_band, compared_pairs = _summarize_markers(markers)
        next_outer = len(markers)
        stop_outer = total_outer_blocks
        if config.max_outer_blocks is not None:
            stop_outer = min(stop_outer, next_outer + config.max_outer_blocks)

        manifest.update(
            {
                "status": "running",
                "updated_at": _utc_now(),
                "completed_outer_blocks": next_outer,
                "query_candidates": query_candidates,
                "retained_by_band": retained_by_band,
                "compared_pairs": compared_pairs,
            }
        )
        _atomic_json(manifest_path, manifest)
        schema = _result_schema()
        run_started = time.monotonic()

        for outer_index in range(next_outer, stop_outer):
            usage = shutil.disk_usage(config.output_dir)
            output_bytes = _directory_size(config.output_dir)
            if usage.free < config.min_free_gb * 1024**3:
                raise RuntimeError(
                    f"free disk space {usage.free / 1024**3:.1f} GiB is below "
                    f"the {config.min_free_gb:.1f} GiB safety reserve"
                )
            if output_bytes > config.max_output_gb * 1024**3:
                raise RuntimeError(
                    f"output size {output_bytes / 1024**3:.1f} GiB exceeds "
                    f"the {config.max_output_gb:.1f} GiB safety limit"
                )

            outer_start = outer_index * config.block_size
            outer_stop = min(outer_start + config.block_size, rows)
            query_outer = np.asarray(queries[outer_start:outer_stop], dtype=np.float32)
            writers: dict[int, Any] = {}
            tmp_paths: dict[int, Path] = {}
            final_paths: dict[int, Path] = {}
            block_retained = {str(band): 0 for band in BANDS}
            block_query_candidates = 0
            block_compared_pairs = 0
            try:
                for inner_index in range(outer_index + 1):
                    inner_start = inner_index * config.block_size
                    inner_stop = min(inner_start + config.block_size, rows)
                    query_inner = np.asarray(queries[inner_start:inner_stop], dtype=np.float32)
                    same_block = inner_index == outer_index
                    if same_block:
                        block_compared_pairs += (outer_stop - outer_start) * (
                            outer_stop - outer_start - 1
                        ) // 2
                    else:
                        block_compared_pairs += (outer_stop - outer_start) * (
                            inner_stop - inner_start
                        )

                    # Count above-threshold query pairs independently from answer filtering.
                    scores_for_count = np.matmul(query_outer, query_inner.T)
                    count_mask = scores_for_count > config.query_min
                    if same_block:
                        count_mask[np.triu_indices(count_mask.shape[0], k=0)] = False
                    block_query_candidates += int(np.count_nonzero(count_mask))
                    del count_mask

                    for band, columns, _ in iter_hard_negative_batches(
                        query_outer=query_outer,
                        query_inner=query_inner,
                        answers=answers,
                        outer_start=outer_start,
                        inner_start=inner_start,
                        query_min=config.query_min,
                        answer_max=config.answer_max,
                        band_085=config.band_085,
                        band_090=config.band_090,
                        answer_chunk_size=config.answer_chunk_size,
                        same_block=same_block,
                        precomputed_scores=scores_for_count,
                    ):
                        if band not in writers:
                            band_dir = config.output_dir / f"band={band:03d}"
                            band_dir.mkdir(parents=True, exist_ok=True)
                            final_path = band_dir / f"outer-{outer_index:05d}.parquet"
                            tmp_path = band_dir / f".outer-{outer_index:05d}.{os.getpid()}.tmp"
                            if tmp_path.exists():
                                tmp_path.unlink()
                            writers[band] = pq.ParquetWriter(
                                tmp_path,
                                schema=schema,
                                compression=config.compression,
                                use_dictionary=["query_band"],
                            )
                            tmp_paths[band] = tmp_path
                            final_paths[band] = final_path
                        table = pa.Table.from_pydict(columns, schema=schema)
                        writers[band].write_table(table)
                        block_retained[str(band)] += table.num_rows
                    del scores_for_count
                for writer in writers.values():
                    writer.close()
                writers.clear()
                for band, tmp_path in tmp_paths.items():
                    os.replace(tmp_path, final_paths[band])

                marker = {
                    "outer_block": outer_index,
                    "outer_start": outer_start,
                    "outer_stop": outer_stop,
                    "completed_at": _utc_now(),
                    "compared_pairs": block_compared_pairs,
                    "query_candidates": block_query_candidates,
                    "retained_by_band": block_retained,
                }
                _atomic_json(
                    config.output_dir / "_completed" / f"outer-{outer_index:05d}.json",
                    marker,
                )
            finally:
                for writer in writers.values():
                    writer.close()

            query_candidates += block_query_candidates
            compared_pairs += block_compared_pairs
            for band in BANDS:
                retained_by_band[str(band)] += block_retained[str(band)]
            completed = outer_index + 1
            elapsed = max(time.monotonic() - run_started, 1e-9)
            run_blocks = completed - next_outer
            rate = run_blocks / elapsed
            remaining_seconds = (total_outer_blocks - completed) / rate if rate else math.inf
            manifest.update(
                {
                    "status": "running",
                    "updated_at": _utc_now(),
                    "completed_outer_blocks": completed,
                    "query_candidates": query_candidates,
                    "retained_by_band": retained_by_band,
                    "compared_pairs": compared_pairs,
                    "output_bytes": _directory_size(config.output_dir),
                    "eta_seconds": round(remaining_seconds, 1),
                }
            )
            _atomic_json(manifest_path, manifest)
            print(
                f"completed outer block {completed}/{total_outer_blocks}; "
                f"query candidates={query_candidates:,}; retained={sum(retained_by_band.values()):,}; "
                f"ETA={remaining_seconds / 3600:.2f}h",
                flush=True,
            )

        fully_complete = stop_outer == total_outer_blocks
        manifest.update(
            {
                "status": "complete" if fully_complete else "partial",
                "updated_at": _utc_now(),
                "completed_at": _utc_now() if fully_complete else None,
                "completed_outer_blocks": stop_outer,
                "query_candidates": query_candidates,
                "retained_by_band": retained_by_band,
                "retained_total": sum(retained_by_band.values()),
                "compared_pairs": compared_pairs,
                "output_bytes": _directory_size(config.output_dir),
            }
        )
        if fully_complete and not config.keep_vectors:
            del queries, answers
            gc.collect()
            for vector_path in (query_path, answer_path):
                vector_path.unlink(missing_ok=True)
            vector_dir = query_path.parent
            try:
                vector_dir.rmdir()
            except OSError:
                pass
            manifest["temporary_vectors_removed"] = True
            manifest["output_bytes"] = _directory_size(config.output_dir)
        _atomic_json(manifest_path, manifest)
        return manifest
    except BaseException as exc:
        manifest.update(
            {
                "status": "failed",
                "updated_at": _utc_now(),
                "error": f"{type(exc).__name__}: {exc}",
                "output_bytes": _directory_size(config.output_dir),
            }
        )
        _atomic_json(manifest_path, manifest)
        raise


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qdrant-path", type=Path, default=DEFAULT_QDRANT_PATH)
    parser.add_argument("--import-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--query-collection", default=DEFAULT_QUERY_COLLECTION)
    parser.add_argument("--answer-collection", default=DEFAULT_ANSWER_COLLECTION)
    parser.add_argument("--query-min", type=float, default=0.8)
    parser.add_argument("--answer-max", type=float, default=0.8)
    parser.add_argument("--band-085", type=float, default=0.85)
    parser.add_argument("--band-090", type=float, default=0.9)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--export-batch-size", type=int, default=256)
    parser.add_argument("--answer-chunk-size", type=int, default=4096)
    parser.add_argument("--compression", choices=("zstd", "snappy"), default="zstd")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument("--max-output-gb", type=float, default=80.0)
    parser.add_argument("--keep-vectors", action="store_true")
    parser.add_argument("--max-outer-blocks", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    qdrant_path = args.qdrant_path
    import_manifest = args.import_manifest or qdrant_path / "import_manifest.json"
    config = MiningConfig(
        qdrant_path=qdrant_path,
        import_manifest=import_manifest,
        output_dir=args.output_dir,
        query_collection=args.query_collection,
        answer_collection=args.answer_collection,
        query_min=args.query_min,
        answer_max=args.answer_max,
        band_085=args.band_085,
        band_090=args.band_090,
        block_size=args.block_size,
        export_batch_size=args.export_batch_size,
        answer_chunk_size=args.answer_chunk_size,
        compression=args.compression,
        min_free_gb=args.min_free_gb,
        max_output_gb=args.max_output_gb,
        keep_vectors=args.keep_vectors,
        max_outer_blocks=args.max_outer_blocks,
    )
    result = mine(config)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
