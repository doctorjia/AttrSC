#!/usr/bin/env python3
"""Embed every LM Arena QA row with Qwen3 and persist it in Qdrant.

The default backend is the project's local Ollama service and its
``qwen3-embedding:8b`` model.  Queries and answers are deliberately stored in
separate collections so callers cannot accidentally compare vectors with
different semantic roles.  The parquet row number is the point id in both
collections, which makes a QA pair an inexpensive id join.

The importer is resumable.  It commits complete batches to both collections
and records source/model settings in an atomic JSON manifest.  If one
collection is ahead after an interruption, the shorter collection determines
the resume point and already-written ids in the other collection are safely
upserted again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DEFAULT_PARQUET = REPO_ROOT / "data/lmarena_arena_human_preference_140k_qa/train.parquet"
DEFAULT_QDRANT_PATH = (
    REPO_ROOT / "data/lmarena_arena_human_preference_140k_qa/qdrant_qwen3_embedding_8b"
)
DEFAULT_MODEL = "qwen3-embedding:8b"
DEFAULT_QUERY_COLLECTION = "lmarena_qa_queries_qwen3_embedding_8b"
DEFAULT_ANSWER_COLLECTION = "lmarena_qa_answers_qwen3_embedding_8b"
MANIFEST_NAME = "import_manifest.json"
NAN_FALLBACK_CHARS = 256
PAYLOAD_COLUMNS = (
    "id",
    "model_a",
    "model_b",
    "winner",
    "evaluation_session_id",
    "evaluation_order",
    "selected_side",
    "selected_model",
    "language",
    "is_code",
    "timestamp",
    "quality",
)


@dataclass(frozen=True)
class ImportConfig:
    parquet: Path
    qdrant_path: Path
    qdrant_url: str | None
    manifest_path: Path
    model: str
    base_url: str | None
    vector_dim: int
    query_collection: str
    answer_collection: str
    batch_size: int
    retries: int
    include_text_payload: bool
    max_rows: int | None
    recreate: bool


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _json_scalar(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _payload(
    row: dict[str, Any],
    row_index: int,
    role: str,
    include_text: bool,
    used_fallback: bool = False,
) -> dict[str, Any]:
    payload = {
        "row_index": row_index,
        "sample_id": _json_scalar(row["id"]),
        "role": role,
    }
    for name in PAYLOAD_COLUMNS[1:]:
        value = _json_scalar(row.get(name))
        if value is not None:
            payload[name] = value
    if include_text:
        payload["text"] = row["question" if role == "query" else "answer"]
    if used_fallback:
        payload["embedding_strategy"] = f"chunk_mean_{NAN_FALLBACK_CHARS}_chars"
    return payload


def _is_nan_response_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "unsupported value: nan" in message or "contain nan" in message


class NaNResilientOllamaEmbedder:
    """Recover from a known Ollama/Qwen3 NaN failure on rare input strings.

    A failed request leaves the loaded Ollama runner returning NaN for later
    requests too.  The wrapper unloads that runner, retries the affected texts
    one at a time, and represents a still-failing text by the normalized mean
    of small, independently embedded chunks.  ``last_fallback_indices`` lets
    the caller record this exceptional strategy in Qdrant payloads.
    """

    def __init__(
        self,
        base: Any,
        model: str,
        reset_runner: Any | None = None,
        chunk_chars: int = NAN_FALLBACK_CHARS,
    ) -> None:
        self.base = base
        self.model = model
        self.chunk_chars = chunk_chars
        self.last_fallback_indices: set[int] = set()
        self._reset_runner = reset_runner or self._stop_ollama_runner

    def _stop_ollama_runner(self) -> None:
        subprocess.run(
            ["ollama", "stop", self.model],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        time.sleep(2.0)

    def _encode_chunk(self, text: str) -> np.ndarray:
        try:
            return np.asarray(self.base.encode(text), dtype=np.float32)
        except Exception as exc:
            if not _is_nan_response_error(exc) or len(text) <= 1:
                raise
            self._reset_runner()
            middle = max(1, len(text) // 2)
            children = [text[:middle], text[middle:]]
            vectors = np.stack([self._encode_chunk(child) for child in children if child])
            mean = vectors.mean(axis=0)
            return mean / (np.linalg.norm(mean) + 1e-12)

    def _chunk_mean(self, text: str) -> np.ndarray:
        chunks = [text[i : i + self.chunk_chars] for i in range(0, len(text), self.chunk_chars)]
        if not chunks:
            chunks = [text]
        vectors = np.stack([self._encode_chunk(chunk) for chunk in chunks])
        mean = vectors.mean(axis=0)
        return mean / (np.linalg.norm(mean) + 1e-12)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        items = list(texts)
        self.last_fallback_indices = set()
        try:
            return np.asarray(self.base.encode(items), dtype=np.float32)
        except Exception as exc:
            if not _is_nan_response_error(exc):
                raise

        self._reset_runner()
        vectors: list[np.ndarray] = []
        for index, text in enumerate(items):
            try:
                vector = np.asarray(self.base.encode(text), dtype=np.float32)
            except Exception as exc:
                if not _is_nan_response_error(exc):
                    raise
                self._reset_runner()
                vector = self._chunk_mean(text)
                self.last_fallback_indices.add(index)
                print(
                    f"NaN fallback: embedded text index {index} as normalized mean of "
                    f"{self.chunk_chars}-character chunks",
                    file=sys.stderr,
                    flush=True,
                )
            vectors.append(vector)
        return np.stack(vectors)


def _encode_with_retry(
    embedder: Any,
    texts: Sequence[str],
    retries: int,
    role: str,
) -> tuple[np.ndarray, set[int]]:
    for attempt in range(retries + 1):
        try:
            vectors = np.asarray(embedder.encode(texts), dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[0] != len(texts):
                raise ValueError(
                    f"{role} embedder returned shape {vectors.shape}; expected ({len(texts)}, dim)"
                )
            if not np.isfinite(vectors).all():
                raise ValueError(f"{role} embeddings contain NaN or infinity")
            fallback_indices = set(getattr(embedder, "last_fallback_indices", set()))
            return vectors, fallback_indices
        except Exception:
            if attempt >= retries:
                raise
            delay = min(30.0, 2.0**attempt)
            print(
                f"{role} embedding attempt {attempt + 1} failed; retrying in {delay:.0f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


def _collection_size(client: Any, collection_name: str) -> int:
    info = client.get_collection(collection_name)
    vectors = info.config.params.vectors
    if isinstance(vectors, dict):
        raise ValueError(f"{collection_name!r} unexpectedly uses named vectors")
    return int(vectors.size)


def _prepare_collection(client: Any, name: str, vector_dim: int, recreate: bool) -> None:
    from qdrant_client.http import models

    exists = client.collection_exists(name)
    if exists and recreate:
        client.delete_collection(name)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=vector_dim,
                distance=models.Distance.COSINE,
                on_disk=True,
            ),
            on_disk_payload=True,
        )
    elif _collection_size(client, name) != vector_dim:
        actual = _collection_size(client, name)
        raise ValueError(f"collection {name!r} has dimension {actual}, expected {vector_dim}")


def _source_signature(config: ImportConfig, rows: int) -> dict[str, Any]:
    stat = config.parquet.stat()
    return {
        "schema_version": 1,
        "source": str(config.parquet.resolve()),
        "source_bytes": stat.st_size,
        "source_sha256": _sha256(config.parquet),
        "source_rows": rows,
        "model": config.model,
        "vector_dim": config.vector_dim,
        "query_collection": config.query_collection,
        "answer_collection": config.answer_collection,
        "include_text_payload": config.include_text_payload,
        "nan_fallback_strategy": f"chunk_mean_{NAN_FALLBACK_CHARS}_chars",
    }


def _validate_manifest(existing: dict[str, Any], expected: dict[str, Any]) -> None:
    mismatches = [
        key for key, value in expected.items() if key in existing and existing[key] != value
    ]
    if mismatches:
        details = ", ".join(
            f"{key}: existing={existing.get(key)!r}, requested={expected[key]!r}" for key in mismatches
        )
        raise ValueError(f"manifest does not match this import ({details}); use a new store path")


def _iter_rows(parquet_file: Any, start: int, stop: int, batch_size: int) -> Iterable[tuple[int, list[dict[str, Any]]]]:
    columns = ["question", "answer", *PAYLOAD_COLUMNS]
    offset = 0
    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=columns):
        batch_end = offset + batch.num_rows
        if batch_end <= start:
            offset = batch_end
            continue
        if offset >= stop:
            break
        rows = batch.to_pylist()
        lo = max(0, start - offset)
        hi = min(len(rows), stop - offset)
        if lo < hi:
            yield offset + lo, rows[lo:hi]
        offset = batch_end


def import_embeddings(config: ImportConfig, embedder: Any | None = None) -> dict[str, Any]:
    """Run or resume the parquet-to-Qdrant import and return its manifest."""
    import pyarrow.parquet as pq
    from qdrant_client import QdrantClient
    from qdrant_client.http import models

    if config.batch_size < 1:
        raise ValueError("batch_size must be positive")
    if config.retries < 0:
        raise ValueError("retries cannot be negative")
    if config.max_rows is not None and config.max_rows < 1:
        raise ValueError("max_rows must be positive")
    if not config.parquet.is_file():
        raise FileNotFoundError(config.parquet)
    if config.query_collection == config.answer_collection:
        raise ValueError("query and answer collection names must differ")

    parquet_file = pq.ParquetFile(config.parquet)
    total_rows = int(parquet_file.metadata.num_rows)
    expected = _source_signature(config, total_rows)

    existing_manifest: dict[str, Any] | None = None
    if config.manifest_path.exists() and not config.recreate:
        existing_manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
        _validate_manifest(existing_manifest, expected)

    if config.qdrant_url:
        client = QdrantClient(url=config.qdrant_url, timeout=120)
        storage_description = config.qdrant_url
    else:
        config.qdrant_path.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(config.qdrant_path))
        storage_description = str(config.qdrant_path.resolve())

    try:
        collections_existed = {
            config.query_collection: client.collection_exists(config.query_collection),
            config.answer_collection: client.collection_exists(config.answer_collection),
        }
        if existing_manifest is None and any(collections_existed.values()) and not config.recreate:
            raise ValueError(
                "target collections already exist but no matching manifest was found; "
                "use a new store path or explicitly pass --recreate"
            )

        _prepare_collection(client, config.query_collection, config.vector_dim, config.recreate)
        _prepare_collection(client, config.answer_collection, config.vector_dim, config.recreate)

        query_count = int(client.count(config.query_collection, exact=True).count)
        answer_count = int(client.count(config.answer_collection, exact=True).count)
        if query_count > total_rows or answer_count > total_rows:
            raise ValueError(
                f"collection counts exceed source rows: query={query_count}, answer={answer_count}, "
                f"source={total_rows}"
            )
        start = min(query_count, answer_count)
        stop = total_rows
        if config.max_rows is not None:
            stop = min(stop, start + config.max_rows)

        manifest = {
            **expected,
            "status": "running",
            "storage": storage_description,
            "started_at": (existing_manifest or {}).get("started_at", _utc_now()),
            "updated_at": _utc_now(),
            "completed_rows": start,
            "query_points": query_count,
            "answer_points": answer_count,
        }
        _atomic_json(config.manifest_path, manifest)

        if embedder is None:
            from attrsc.encoders.ollama_embedder import OllamaEmbedder

            embedder = OllamaEmbedder(
                model=config.model,
                base_url=config.base_url,
                dim=config.vector_dim,
                batch_size=config.batch_size,
                normalize=True,
                timeout=600.0,
            )
            embedder = NaNResilientOllamaEmbedder(embedder, config.model)

        run_started = time.monotonic()
        for row_index, rows in _iter_rows(parquet_file, start, stop, config.batch_size):
            questions = [str(row["question"]) for row in rows]
            answers = [str(row["answer"]) for row in rows]
            query_vectors, query_fallbacks = _encode_with_retry(
                embedder, questions, config.retries, "query"
            )
            answer_vectors, answer_fallbacks = _encode_with_retry(
                embedder, answers, config.retries, "answer"
            )
            if query_vectors.shape[1] != config.vector_dim:
                raise ValueError(
                    f"query vector dimension is {query_vectors.shape[1]}, expected {config.vector_dim}"
                )
            if answer_vectors.shape[1] != config.vector_dim:
                raise ValueError(
                    f"answer vector dimension is {answer_vectors.shape[1]}, expected {config.vector_dim}"
                )

            ids = list(range(row_index, row_index + len(rows)))
            client.upsert(
                collection_name=config.query_collection,
                points=models.Batch(
                    ids=ids,
                    vectors=query_vectors.tolist(),
                    payloads=[
                        _payload(
                            row,
                            point_id,
                            "query",
                            config.include_text_payload,
                            batch_index in query_fallbacks,
                        )
                        for batch_index, (point_id, row) in enumerate(zip(ids, rows))
                    ],
                ),
                wait=True,
            )
            client.upsert(
                collection_name=config.answer_collection,
                points=models.Batch(
                    ids=ids,
                    vectors=answer_vectors.tolist(),
                    payloads=[
                        _payload(
                            row,
                            point_id,
                            "answer",
                            config.include_text_payload,
                            batch_index in answer_fallbacks,
                        )
                        for batch_index, (point_id, row) in enumerate(zip(ids, rows))
                    ],
                ),
                wait=True,
            )

            completed = row_index + len(rows)
            elapsed = max(time.monotonic() - run_started, 1e-9)
            rate = (completed - start) / elapsed
            remaining = max(stop - completed, 0)
            eta_seconds = remaining / rate if rate else math.inf
            manifest.update(
                {
                    "updated_at": _utc_now(),
                    "completed_rows": completed,
                    "query_points": completed,
                    "answer_points": completed,
                    "rows_per_second": round(rate, 4),
                }
            )
            _atomic_json(config.manifest_path, manifest)
            print(
                f"embedded {completed:,}/{total_rows:,} rows "
                f"({rate:.2f} rows/s, run ETA {eta_seconds / 3600:.2f}h)",
                flush=True,
            )

        query_count = int(client.count(config.query_collection, exact=True).count)
        answer_count = int(client.count(config.answer_collection, exact=True).count)
        completed = min(query_count, answer_count)
        fully_complete = completed == total_rows
        manifest.update(
            {
                "status": "complete" if fully_complete else "partial",
                "updated_at": _utc_now(),
                "completed_at": _utc_now() if fully_complete else None,
                "completed_rows": completed,
                "query_points": query_count,
                "answer_points": answer_count,
            }
        )
        _atomic_json(config.manifest_path, manifest)
        return manifest
    except BaseException as exc:
        if "manifest" in locals():
            manifest.update(
                {
                    "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                    "updated_at": _utc_now(),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            _atomic_json(config.manifest_path, manifest)
        raise
    finally:
        client.close()


def _base_url_default() -> str | None:
    # Let OllamaEmbedder derive the URL from OLLAMA_HOST when available.
    return None


def parse_args(argv: Sequence[str] | None = None) -> ImportConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--qdrant-path", type=Path, default=DEFAULT_QDRANT_PATH)
    target.add_argument("--qdrant-url", help="Use a running Qdrant service instead of embedded local mode")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=_base_url_default())
    parser.add_argument("--vector-dim", type=int, default=4096)
    parser.add_argument("--query-collection", default=DEFAULT_QUERY_COLLECTION)
    parser.add_argument("--answer-collection", default=DEFAULT_ANSWER_COLLECTION)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--max-rows", type=int, help="Process at most this many additional rows")
    parser.add_argument(
        "--without-text-payload",
        action="store_true",
        help="Store metadata but omit the original query/answer text from payloads",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate both target collections before importing",
    )
    args = parser.parse_args(argv)

    qdrant_path = args.qdrant_path or DEFAULT_QDRANT_PATH
    if args.manifest:
        manifest_path = args.manifest
    elif args.qdrant_url:
        safe_model = re.sub(r"[^a-zA-Z0-9_.-]+", "_", args.model)
        manifest_path = args.parquet.parent / f"qdrant_{safe_model}_import_manifest.json"
    else:
        manifest_path = qdrant_path / MANIFEST_NAME

    return ImportConfig(
        parquet=args.parquet,
        qdrant_path=qdrant_path,
        qdrant_url=args.qdrant_url,
        manifest_path=manifest_path,
        model=args.model,
        base_url=args.base_url,
        vector_dim=args.vector_dim,
        query_collection=args.query_collection,
        answer_collection=args.answer_collection,
        batch_size=args.batch_size,
        retries=args.retries,
        include_text_payload=not args.without_text_payload,
        max_rows=args.max_rows,
        recreate=args.recreate,
    )


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    result = import_embeddings(config)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
