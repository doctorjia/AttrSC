#!/usr/bin/env python3
"""Global, stateful Track-B evaluation for GenCache and verified vCache.

The evaluation universe is every AttrSC_LMArena query that is an endpoint of
``semantic_pairs.parquet``. Three fixed permutations are shared by both
methods. A cache starts empty at the beginning of a round and is never reset
inside that round: lookup happens before write-back, and native update policy
state accumulates across the complete query stream.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sqlite3
import sys
import time
from typing import Any, Iterable
import warnings

import httpx
import numpy as np
import pyarrow.parquet as pq


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from attrsc.llm.base import LLMResponse


DEFAULT_DATA_DIR = REPO_ROOT / "data" / "attrsc_LMArena"
DEFAULT_QUERY_PATH = DEFAULT_DATA_DIR / "train.parquet"
DEFAULT_PAIR_PATH = DEFAULT_DATA_DIR / "semantic_pairs.parquet"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "attrsc_lmarena_track_b_global"
DEFAULT_SHARED_DIR = DEFAULT_OUT_DIR / "shared"
DEFAULT_ISOLATED_SHARED = REPO_ROOT / "results" / "attrsc_lmarena_six_caches" / "shared"
DEFAULT_ANSWER_DB = (
    REPO_ROOT
    / "data"
    / "lmarena_arena_human_preference_140k_qa"
    / "qdrant_qwen3_embedding_8b"
    / "collection"
    / "lmarena_qa_answers_qwen3_embedding_8b"
    / "storage.sqlite"
)
DEFAULT_TOKENIZER_DIR = (
    REPO_ROOT
    / "cache"
    / "qwen3_5_tokenizer"
    / "models--Qwen--Qwen3.5-9B"
    / "snapshots"
    / "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
DEFAULT_SEEDS = (42, 43, 44)
ANSWER_EQUIVALENCE_THRESHOLD = 0.8
T95_DF2 = 4.302652729911275

warnings.filterwarnings(
    "ignore",
    message="'penalty' was deprecated.*",
    category=FutureWarning,
)


@dataclass(frozen=True)
class Query:
    query_id: int
    prompt: str
    answer: str
    source_row_id: int


@dataclass
class Confusion:
    tp: int = 0
    fn: int = 0
    fp: int = 0
    tn: int = 0

    def add(self, label: bool, hit: bool) -> str:
        if label and hit:
            self.tp += 1
            return "tp"
        if label:
            self.fn += 1
            return "fn"
        if hit:
            self.fp += 1
            return "fp"
        self.tn += 1
        return "tn"

    def add_operational(
        self,
        *,
        hit: bool,
        returned_answer_correct: bool | None,
        reusable_answer_available: bool,
    ) -> str:
        if hit:
            if returned_answer_correct is True:
                self.tp += 1
                return "tp"
            self.fp += 1
            return "fp"
        if reusable_answer_available:
            self.fn += 1
            return "fn"
        self.tn += 1
        return "tn"

    def summary(self) -> dict[str, int | float]:
        positives = self.tp + self.fn
        negatives = self.fp + self.tn
        total = positives + negatives
        hits = self.tp + self.fp
        recall = self.tp / positives if positives else 0.0
        specificity = self.tn / negatives if negatives else 0.0
        return {
            "decisions": total,
            "tp": self.tp,
            "fn": self.fn,
            "fp": self.fp,
            "tn": self.tn,
            "hits": hits,
            "misses": total - hits,
            "hit_rate": hits / total if total else 0.0,
            "precision": self.tp / hits if hits else 0.0,
            "recall_tpr": recall,
            "specificity_tnr": specificity,
            "fpr": self.fp / negatives if negatives else 0.0,
            "accuracy": (self.tp + self.tn) / total if total else 0.0,
            "balanced_accuracy": (
                (recall + specificity) / 2 if positives and negatives else 0.0
            ),
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_queries(path: Path) -> dict[int, Query]:
    table = pq.read_table(
        path,
        columns=["id", "prompt", "response_gpt-4.1-nano", "source_row_id"],
    )
    queries = {
        int(row["id"]): Query(
            query_id=int(row["id"]),
            prompt=str(row["prompt"]),
            answer=str(row["response_gpt-4.1-nano"]),
            source_row_id=int(row["source_row_id"]),
        )
        for row in table.to_pylist()
    }
    if sorted(queries) != list(range(len(queries))):
        raise ValueError("query IDs must be contiguous and zero-based")
    return queries


def endpoint_ids(pair_rows: Iterable[dict[str, Any]]) -> list[int]:
    result: set[int] = set()
    for row in pair_rows:
        result.add(int(row["query_id_1"]))
        result.add(int(row["query_id_2"]))
    return sorted(result)


def shuffled_orders(query_ids: list[int], seeds: Iterable[int]) -> dict[int, np.ndarray]:
    base = np.asarray(query_ids, dtype=np.int64)
    result: dict[int, np.ndarray] = {}
    for seed in seeds:
        order = np.random.default_rng(seed).permutation(base)
        if len(np.unique(order)) != len(base):
            raise AssertionError("shuffle is not a permutation")
        result[int(seed)] = order
    return result


def equivalent_neighbor_csr(
    selected_ids: list[int], pair_rows: Iterable[dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray, int]:
    selected = set(selected_ids)
    neighbors: dict[int, list[int]] = defaultdict(list)
    positive_edges = 0
    for row in pair_rows:
        if not bool(row["is_equivalent"]):
            continue
        left = int(row["query_id_1"])
        right = int(row["query_id_2"])
        if left in selected and right in selected:
            neighbors[left].append(right)
            neighbors[right].append(left)
            positive_edges += 1
    indptr = np.zeros(len(selected_ids) + 1, dtype=np.int64)
    flat: list[int] = []
    for index, query_id in enumerate(selected_ids):
        flat.extend(sorted(neighbors.get(query_id, ())))
        indptr[index + 1] = len(flat)
    return indptr, np.asarray(flat, dtype=np.int64), positive_edges


def _decode_point_vector(blob: bytes) -> np.ndarray:
    point = pickle.loads(blob)
    vector = point.vector
    if isinstance(vector, dict):
        vector = vector[""]
    values = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(values))
    if not np.isfinite(values).all() or norm <= 0:
        raise ValueError(f"invalid Qdrant vector for point {point.id}")
    return values / norm


def load_selected_qdrant_vectors(database: Path, source_ids: list[int]) -> np.ndarray:
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    vectors: list[np.ndarray] = []
    try:
        connection.execute("PRAGMA query_only = ON")
        for source_id in source_ids:
            encoded_id = base64.b64encode(pickle.dumps(source_id)).decode("ascii")
            row = connection.execute(
                "SELECT point FROM points WHERE id = ?", (encoded_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Qdrant point not found: {source_id}")
            vectors.append(_decode_point_vector(row[0]))
    finally:
        connection.close()
    return np.stack(vectors)


def generation_token_counts(
    queries: dict[int, Query],
    query_ids: Iterable[int],
    *,
    tokenizer_dir: Path,
    max_new_tokens: int,
) -> dict[int, int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    counts: dict[int, int] = {}
    for query_id in query_ids:
        query = queries[int(query_id)]
        prompt_tokens = len(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": query.prompt}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        answer_tokens = min(
            len(tokenizer.encode(query.answer, add_special_tokens=False)),
            max_new_tokens,
        )
        counts[int(query_id)] = prompt_tokens + answer_tokens
    return counts


def prepare(args: argparse.Namespace) -> None:
    if args.shared_dir.exists() and any(args.shared_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"shared directory is not empty: {args.shared_dir}")
    args.shared_dir.mkdir(parents=True, exist_ok=True)
    queries = load_queries(args.query_path)
    pair_table = pq.read_table(
        args.pair_path,
        columns=["query_id_1", "query_id_2", "is_equivalent"],
    )
    pair_rows = pair_table.to_pylist()
    selected_ids = endpoint_ids(pair_rows)
    if any(query_id not in queries for query_id in selected_ids):
        raise ValueError("semantic pair endpoint is absent from train.parquet")

    isolated_manifest = json.loads(
        (args.isolated_shared_dir / "manifest.json").read_text(encoding="utf-8")
    )
    isolated_texts = json.loads(
        (args.isolated_shared_dir / "texts.json").read_text(encoding="utf-8")
    )
    isolated_vectors = np.load(
        args.isolated_shared_dir / "vectors.npy", mmap_mode="r", allow_pickle=False
    )
    text_to_index = {text: index for index, text in enumerate(isolated_texts)}
    query_vectors = np.stack(
        [isolated_vectors[text_to_index[queries[qid].prompt]] for qid in selected_ids]
    ).astype(np.float32)
    answer_vectors = load_selected_qdrant_vectors(
        args.answer_database,
        [queries[qid].source_row_id for qid in selected_ids],
    ).astype(np.float32)
    if query_vectors.shape != answer_vectors.shape:
        raise ValueError(
            f"prompt/answer vector shapes differ: {query_vectors.shape} != {answer_vectors.shape}"
        )

    indptr, indices, positive_edges = equivalent_neighbor_csr(selected_ids, pair_rows)
    orders = shuffled_orders(selected_ids, args.seeds)
    token_counts = generation_token_counts(
        queries,
        selected_ids,
        tokenizer_dir=args.tokenizer_dir,
        max_new_tokens=args.generation_max_new_tokens,
    )

    output_paths = [
        args.shared_dir / "query_ids.npy",
        args.shared_dir / "query_vectors.npy",
        args.shared_dir / "answer_vectors.npy",
        args.shared_dir / "equivalent_indptr.npy",
        args.shared_dir / "equivalent_indices.npy",
        args.shared_dir / "generation_token_counts.npy",
    ]
    values = [
        np.asarray(selected_ids, dtype=np.int64),
        query_vectors,
        answer_vectors,
        indptr,
        indices,
        np.asarray([token_counts[qid] for qid in selected_ids], dtype=np.int64),
    ]
    for path, value in zip(output_paths, values, strict=True):
        np.save(path, value, allow_pickle=False)
    order_paths: list[Path] = []
    for seed, order in orders.items():
        path = args.shared_dir / f"order_seed_{seed}.npy"
        np.save(path, order, allow_pickle=False)
        order_paths.append(path)

    all_paths = [*output_paths, *order_paths]
    manifest = {
        "schema_version": 2,
        "created_at": _utc_now(),
        "benchmark": "attrsc_LMArena-track-b-global-stateful",
        "protocol": (
            "all semantic-pair endpoint queries; three shared global random "
            "permutations; fresh cache per round; no within-round reset; "
            "lookup-before-native-write-back"
        ),
        "query_path": str(args.query_path),
        "query_sha256": _sha256(args.query_path),
        "pair_path": str(args.pair_path),
        "pair_sha256": _sha256(args.pair_path),
        "selection": {
            "all_query_count": len(queries),
            "semantic_pair_endpoint_query_count": len(selected_ids),
            "excluded_zero_neighbor_query_count": len(queries) - len(selected_ids),
            "semantic_pair_count": len(pair_rows),
            "equivalent_pair_count": positive_edges,
            "seeds": list(args.seeds),
        },
        "embedding": {
            "model": isolated_manifest["embedding"]["model"],
            "dimension": int(query_vectors.shape[1]),
            "prompt_vector_source": str(args.isolated_shared_dir),
            "answer_vector_source": str(args.answer_database),
        },
        "answer_equivalence_threshold": ANSWER_EQUIVALENCE_THRESHOLD,
        "generation_token_accounting": {
            "tokenizer_dir": str(args.tokenizer_dir),
            "max_new_tokens": args.generation_max_new_tokens,
            "definition": "Qwen chat prompt tokens + capped canonical-answer tokens",
        },
        "files": {
            path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in all_paths
        },
    }
    _write_json(args.shared_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


class SelectedEncoder:
    def __init__(
        self,
        queries: dict[int, Query],
        query_ids: np.ndarray,
        query_vectors: np.ndarray,
        answer_vectors: np.ndarray,
    ) -> None:
        self._vectors: dict[str, np.ndarray] = {}
        for query_id, query_vector, answer_vector in zip(
            query_ids.tolist(), query_vectors, answer_vectors, strict=True
        ):
            query = queries[int(query_id)]
            self._vectors[query.prompt] = np.asarray(query_vector, dtype=np.float32)
            self._vectors[query.answer] = np.asarray(answer_vector, dtype=np.float32)
        self.dim = int(query_vectors.shape[1])

    def get(self, text: str) -> np.ndarray | None:
        return self._vectors.get(text)

    def encode(self, texts: str | Iterable[str], **_: Any) -> np.ndarray:
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        try:
            result = np.stack([self._vectors[text] for text in items])
        except KeyError as exc:
            raise KeyError(f"text absent from selected embeddings: {exc}") from exc
        return result[0] if single else result


class PairwiseAnswerOracle:
    def __init__(self, answer_by_id: dict[int, np.ndarray], threshold: float) -> None:
        self.answer_by_id = answer_by_id
        self.threshold = threshold
        self.calls = 0

    def similarity(self, left_id: int, right_id: int) -> float:
        return float(np.dot(self.answer_by_id[left_id], self.answer_by_id[right_id]))

    def answers_similar(
        self, *, a: str, b: str, id_set_a: int, id_set_b: int
    ) -> bool:
        del a, b
        self.calls += 1
        return self.similarity(int(id_set_a), int(id_set_b)) >= self.threshold


class EquivalenceGraph:
    def __init__(
        self,
        query_ids: np.ndarray,
        indptr: np.ndarray,
        indices: np.ndarray,
        query_vectors: np.ndarray,
    ) -> None:
        self.position = {int(qid): i for i, qid in enumerate(query_ids.tolist())}
        self.indptr = indptr
        self.indices = indices
        self.query_vectors = query_vectors

    def best_available(
        self, query_id: int, active_query_ids: set[int]
    ) -> tuple[int | None, float | None]:
        position = self.position[query_id]
        neighbors = self.indices[self.indptr[position] : self.indptr[position + 1]]
        candidates = [int(qid) for qid in neighbors if int(qid) in active_query_ids]
        if not candidates:
            return None, None
        query_vector = self.query_vectors[position]
        best = max(
            candidates,
            key=lambda qid: float(
                np.dot(query_vector, self.query_vectors[self.position[qid]])
            ),
        )
        similarity = float(
            np.dot(query_vector, self.query_vectors[self.position[best]])
        )
        return best, similarity


class RetryingOllamaLLM:
    def __init__(
        self, *, base_url: str, model: str, max_new_tokens: int, retries: int
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3]
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.retries = retries
        self.client = httpx.Client(timeout=900.0, trust_env=False)
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.wall_seconds = 0.0

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        **kwargs: Any,
    ) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": "30m",
            "options": {
                "temperature": float(kwargs.get("temperature", 0.0)),
                "num_predict": int(kwargs.get("max_new_tokens", self.max_new_tokens)),
                "seed": 42,
            },
        }
        if json_mode:
            request["format"] = "json"
        last_error = ""
        for attempt in range(self.retries):
            started = time.perf_counter()
            try:
                response = self.client.post(f"{self.base_url}/api/chat", json=request)
                response.raise_for_status()
                payload = response.json()
                text = str((payload.get("message") or {}).get("content") or "").strip()
                if not text:
                    raise RuntimeError("Ollama returned an empty response")
                prompt_tokens = int(payload.get("prompt_eval_count", 0) or 0)
                completion_tokens = int(payload.get("eval_count", 0) or 0)
                self.calls += 1
                self.prompt_tokens += prompt_tokens
                self.completion_tokens += completion_tokens
                self.wall_seconds += time.perf_counter() - started
                return LLMResponse(
                    text=text,
                    usage={
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                    raw=payload,
                )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < self.retries:
                    time.sleep(2**attempt)
        raise RuntimeError(f"Ollama failed after {self.retries} attempts: {last_error}")

    def summary(self) -> dict[str, Any]:
        return {
            "source": "local_ollama",
            "model": self.model,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "wall_seconds": self.wall_seconds,
        }

    def close(self) -> None:
        self.client.close()


class OutputEmbeddingScorer:
    def __init__(
        self, *, base_url: str, model: str, selected_encoder: SelectedEncoder
    ) -> None:
        from attrsc.encoders.ollama_embedder import OllamaEmbedder

        url = base_url.rstrip("/")
        if not url.endswith("/v1"):
            url += "/v1"
        self.encoder = OllamaEmbedder(
            model=model,
            base_url=url,
            batch_size=1,
            timeout=900.0,
            max_retries=3,
        )
        self.selected_encoder = selected_encoder
        self.calls = 0
        self.precomputed_hits = 0

    def similarity(self, output: str, reference: np.ndarray) -> float:
        vector = self.selected_encoder.get(output)
        if vector is None:
            self.calls += 1
            vector = self.encoder.encode(output)
        else:
            self.precomputed_hits += 1
        return float(np.dot(vector, reference))


def load_shared(shared_dir: Path) -> dict[str, Any]:
    manifest = json.loads((shared_dir / "manifest.json").read_text(encoding="utf-8"))
    for filename, info in manifest["files"].items():
        if _sha256(shared_dir / filename) != info["sha256"]:
            raise ValueError(f"shared checksum mismatch: {filename}")
    return {
        "manifest": manifest,
        "query_ids": np.load(shared_dir / "query_ids.npy", mmap_mode="r", allow_pickle=False),
        "query_vectors": np.load(shared_dir / "query_vectors.npy", mmap_mode="r", allow_pickle=False),
        "answer_vectors": np.load(shared_dir / "answer_vectors.npy", mmap_mode="r", allow_pickle=False),
        "equivalent_indptr": np.load(shared_dir / "equivalent_indptr.npy", mmap_mode="r", allow_pickle=False),
        "equivalent_indices": np.load(shared_dir / "equivalent_indices.npy", mmap_mode="r", allow_pickle=False),
        "generation_token_counts": np.load(shared_dir / "generation_token_counts.npy", mmap_mode="r", allow_pickle=False),
    }


def _candidate_from_gencache(
    cache: Any,
    query: Query,
    prompt_to_id: dict[str, int],
    encoder: SelectedEncoder,
    oracle: PairwiseAnswerOracle,
) -> tuple[int | None, float | None, float | None, bool]:
    entries = cache.last_lookup_entries
    if not entries:
        return None, None, None, False
    query_vector = encoder.encode(query.prompt)
    nearest_prompt = max(
        entries,
        key=lambda prompt: float(np.dot(query_vector, encoder.encode(prompt))),
    )
    nearest_id = prompt_to_id[nearest_prompt]
    prompt_similarity = float(np.dot(query_vector, encoder.encode(nearest_prompt)))
    answer_similarity = oracle.similarity(query.query_id, nearest_id)
    return (
        nearest_id,
        prompt_similarity,
        answer_similarity,
        answer_similarity >= ANSWER_EQUIVALENCE_THRESHOLD,
    )


def _candidate_for_vcache(
    cache: Any, query: Query, oracle: PairwiseAnswerOracle
) -> tuple[int | None, float | None, float | None, bool, int]:
    cache._emb_engine.set_next_embedding(cache._encode(query.prompt))
    policy = cache._vcache.vcache_policy
    knn = policy.cache.get_knn(prompt=query.prompt, k=1)
    if not knn:
        return None, None, None, False, 0
    prompt_similarity, embedding_id = knn[0]
    metadata = policy.cache.get_metadata(embedding_id=embedding_id)
    candidate_id = int(metadata.id_set)
    answer_similarity = oracle.similarity(query.query_id, candidate_id)
    observations = len(getattr(metadata, "observations", ()))
    return (
        candidate_id,
        float(prompt_similarity),
        answer_similarity,
        answer_similarity >= ANSWER_EQUIVALENCE_THRESHOLD,
        observations,
    )


def _temporal_deciles(
    records: list[dict[str, Any]], token_counts: dict[int, int]
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for decile in range(1, 11):
        rows = [row for row in records if row["stream_decile"] == decile]
        confusion = Confusion()
        for row in rows:
            outcome = row["operational_outcome"]
            setattr(confusion, outcome, getattr(confusion, outcome) + 1)
        avoided = sum(
            token_counts[int(row["query_id"])]
            for row in rows
            if row["predicted_hit"]
        )
        construction_before = int(rows[0].get("construction_tokens_before", 0)) if rows else 0
        construction_after = int(rows[-1].get("construction_tokens_after", 0)) if rows else 0
        construction = construction_after - construction_before
        net = avoided - construction
        result.append(
            {
                "decile": decile,
                "start_event": rows[0]["event_index"] if rows else None,
                "end_event": rows[-1]["event_index"] if rows else None,
                "operational_confusion": confusion.summary(),
                "generation_avoided_tokens": avoided,
                "cache_construction_tokens": construction,
                "net_saved_tokens": net,
                "net_tokens_saved_per_evaluated_query": net / len(rows) if rows else 0.0,
            }
        )
    return result


def _round_summary(
    *,
    records: list[dict[str, Any]],
    operational: Confusion,
    candidate: Confusion,
    token_counts: dict[int, int],
    construction_tokens: int,
) -> dict[str, Any]:
    avoided = sum(
        token_counts[int(row["query_id"])]
        for row in records
        if row["predicted_hit"]
    )
    net = avoided - construction_tokens
    events = len(records)
    operational_metrics = operational.summary()
    return {
        "operational_confusion": operational_metrics,
        "actual_candidate_confusion": candidate.summary(),
        "response_quality": {
            "correct_hits": sum(row["returned_answer_correct"] is True for row in records),
            "incorrect_hits": sum(row["returned_answer_correct"] is False for row in records),
        },
        "high_level_metrics": {
            "generation_avoided_tokens": avoided,
            "judge_tokens": 0,
            "cache_construction_tokens": construction_tokens,
            "net_saved_tokens": net,
            "evaluated_query_events": events,
            "net_tokens_saved_per_evaluated_query": net / events if events else 0.0,
            "fpr": operational_metrics["fpr"],
        },
        "temporal_deciles": _temporal_deciles(records, token_counts),
    }


def run_gencache_round(
    args: argparse.Namespace,
    *,
    seed: int,
    order: np.ndarray,
    queries: dict[int, Query],
    encoder: SelectedEncoder,
    oracle: PairwiseAnswerOracle,
    graph: EquivalenceGraph,
    token_counts: dict[int, int],
) -> dict[str, Any]:
    from baseline.gencache import GenCacheWrapper

    llm = RetryingOllamaLLM(
        base_url=args.ollama_url,
        model=args.generation_model,
        max_new_tokens=args.gencache_max_new_tokens,
        retries=args.ollama_retries,
    )
    scorer = OutputEmbeddingScorer(
        base_url=args.embedding_url,
        model=args.embedding_model,
        selected_encoder=encoder,
    )
    cache = GenCacheWrapper(
        capacity=0,
        prompt_sim=args.gencache_prompt_sim,
        output_sim=args.gencache_output_sim,
        sentence_model=encoder,
        codegen_llm=llm,
        valid_llm=llm,
        min_examples=args.gencache_min_examples,
        validation_threshold=args.gencache_validation_threshold,
        max_reflections=args.gencache_max_reflections,
        upstream_guard_semantics=args.gencache_upstream_guard_semantics,
        embed_outputs=True,
    )
    prompt_to_id = {query.prompt: qid for qid, query in queries.items()}
    round_dir = args.out_dir / "gencache" / f"seed_{seed}"
    round_dir.mkdir(parents=True, exist_ok=True)
    trace_path = round_dir / "trace.jsonl"
    summary_path = round_dir / "summary.json"
    if trace_path.exists() or summary_path.exists():
        raise FileExistsError(f"GenCache round output already exists: {round_dir}")

    active_ids: set[int] = set()
    operational = Confusion()
    candidate_confusion = Confusion()
    records: list[dict[str, Any]] = []
    started = time.perf_counter()
    total = len(order)
    with trace_path.open("w", encoding="utf-8") as handle:
        for offset, raw_query_id in enumerate(order):
            query_id = int(raw_query_id)
            query = queries[query_id]
            event_index = offset + 1
            available_id, available_query_similarity = graph.best_available(query_id, active_ids)
            construction_before = int(llm.summary()["total_tokens"])
            lookup_started = time.perf_counter()
            result = cache.lookup(query.prompt)
            lookup_seconds = time.perf_counter() - lookup_started
            candidate_id, candidate_query_similarity, candidate_answer_similarity, candidate_label = (
                _candidate_from_gencache(cache, query, prompt_to_id, encoder, oracle)
            )
            hit = result is not None
            returned_similarity: float | None = None
            returned_correct: bool | None = None
            if hit:
                returned_similarity = scorer.similarity(result[0], oracle.answer_by_id[query_id])
                returned_correct = returned_similarity >= ANSWER_EQUIVALENCE_THRESHOLD
            else:
                size_before = cache.size
                cache.insert(query.prompt, query.answer)
                if cache.size > size_before:
                    active_ids.add(query_id)
            construction_after = int(llm.summary()["total_tokens"])
            operational_outcome = operational.add_operational(
                hit=hit,
                returned_answer_correct=returned_correct,
                reusable_answer_available=available_id is not None,
            )
            candidate_outcome = candidate_confusion.add(candidate_label, hit)
            record = {
                "seed": seed,
                "event_index": event_index,
                "stream_decile": min(10, math.floor(offset * 10 / total) + 1),
                "query_id": query_id,
                "predicted_hit": hit,
                "operational_outcome": operational_outcome,
                "reusable_answer_available": available_id is not None,
                "best_available_query_id": available_id,
                "best_available_query_similarity": available_query_similarity,
                "candidate_query_id": candidate_id,
                "candidate_query_similarity": candidate_query_similarity,
                "candidate_answer_similarity": candidate_answer_similarity,
                "candidate_label": candidate_label,
                "candidate_outcome": candidate_outcome,
                "returned_answer_similarity": returned_similarity,
                "returned_answer_correct": returned_correct,
                "lookup_latency_seconds": lookup_seconds,
                "cache_size_after": cache.size,
                "clusters_after": cache._db.n_clusters,
                "programs_after": cache.n_programs,
                "codegen_calls_after": cache.codegen_calls,
                "validation_calls_after": cache.validation_calls,
                "construction_tokens_before": construction_before,
                "construction_tokens_after": construction_after,
            }
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if event_index % args.checkpoint_every == 0:
                print(
                    f"gencache seed={seed} {event_index}/{total} entries={cache.size} "
                    f"programs={cache.n_programs} codegen={cache.codegen_calls} "
                    f"validation={cache.validation_calls}",
                    flush=True,
                )
    elapsed = time.perf_counter() - started
    llm_summary = llm.summary()
    summary = {
        "system": "gencache",
        "seed": seed,
        "complete": True,
        "settings": {
            "capacity": 0,
            "prompt_similarity": args.gencache_prompt_sim,
            "output_similarity": args.gencache_output_sim,
            "min_examples": args.gencache_min_examples,
            "validation_threshold": args.gencache_validation_threshold,
            "max_reflections": args.gencache_max_reflections,
            "upstream_guard_semantics": args.gencache_upstream_guard_semantics,
            "embed_outputs": True,
        },
        **_round_summary(
            records=records,
            operational=operational,
            candidate=candidate_confusion,
            token_counts=token_counts,
            construction_tokens=int(llm_summary["total_tokens"]),
        ),
        "native_diagnostics": {
            "cache_size": cache.size,
            "active_query_ids": len(active_ids),
            "clusters": cache._db.n_clusters,
            "programs": cache.n_programs,
            "non_bootstrap_programs": sum(not p.bootstrap for p in cache._programs.values()),
            "generation_failures": sum(cache._generation_failures.values()),
            "codegen_calls": cache.codegen_calls,
            "validation_calls": cache.validation_calls,
            "program_executions": cache.program_executions,
            "program_execution_failures": cache.program_execution_failures,
            "remote_output_embedding_calls": scorer.calls,
            "precomputed_output_embeddings": scorer.precomputed_hits,
        },
        "internal_llm": llm_summary,
        "wall_seconds": elapsed,
    }
    llm.close()
    _write_json(summary_path, summary)
    return summary


def run_vcache_round(
    args: argparse.Namespace,
    *,
    seed: int,
    order: np.ndarray,
    queries: dict[int, Query],
    oracle: PairwiseAnswerOracle,
    graph: EquivalenceGraph,
    token_counts: dict[int, int],
) -> dict[str, Any]:
    from baseline.vcache import VCacheWrapper

    cache = VCacheWrapper(
        capacity=0,
        policy="verified",
        delta=args.vcache_delta,
        threshold=args.vcache_threshold,
        comparison="benchmark",
        model_name="precomputed:qwen3-embedding:8b",
        minimum_observations_to_exploit=args.vcache_min_observations,
    )
    cache._text_enc = args.encoder
    cache._vcache.vcache_policy.similarity_evaluator = oracle
    round_dir = args.out_dir / "vcache" / f"seed_{seed}"
    round_dir.mkdir(parents=True, exist_ok=True)
    trace_path = round_dir / "trace.jsonl"
    summary_path = round_dir / "summary.json"
    if trace_path.exists() or summary_path.exists():
        raise FileExistsError(f"vCache round output already exists: {round_dir}")

    active_ids: set[int] = set()
    operational = Confusion()
    candidate_confusion = Confusion()
    phase_counts: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    started = time.perf_counter()
    total = len(order)
    with trace_path.open("w", encoding="utf-8") as handle:
        for offset, raw_query_id in enumerate(order):
            query_id = int(raw_query_id)
            query = queries[query_id]
            event_index = offset + 1
            available_id, available_query_similarity = graph.best_available(query_id, active_ids)
            candidate_id, candidate_query_similarity, candidate_answer_similarity, candidate_label, observations = (
                _candidate_for_vcache(cache, query, oracle)
            )
            lookup_started = time.perf_counter()
            result = cache.lookup_verified_readonly(query.prompt)
            lookup_seconds = time.perf_counter() - lookup_started
            hit = result is not None
            if hit:
                returned_similarity = candidate_answer_similarity
                returned_correct = candidate_label
                action = "EXPLOIT"
            else:
                returned_similarity = None
                returned_correct = None
                size_before = cache.size
                cache.write_back_verified_feedback(query.prompt, query.answer, id_set=query_id)
                if cache.size > size_before:
                    active_ids.add(query_id)
                action = "EXPLORE_FEEDBACK"
            if candidate_id is None:
                phase = "no_neighbor"
            elif observations < args.vcache_min_observations:
                phase = "cold_start"
            else:
                phase = "post_cold_start"
            phase_counts[phase] += 1
            operational_outcome = operational.add_operational(
                hit=hit,
                returned_answer_correct=returned_correct,
                reusable_answer_available=available_id is not None,
            )
            candidate_outcome = candidate_confusion.add(candidate_label, hit)
            record = {
                "seed": seed,
                "event_index": event_index,
                "stream_decile": min(10, math.floor(offset * 10 / total) + 1),
                "query_id": query_id,
                "predicted_hit": hit,
                "action": action,
                "adaptation_phase": phase,
                "observations_before": observations,
                "operational_outcome": operational_outcome,
                "reusable_answer_available": available_id is not None,
                "best_available_query_id": available_id,
                "best_available_query_similarity": available_query_similarity,
                "candidate_query_id": candidate_id,
                "candidate_query_similarity": candidate_query_similarity,
                "candidate_answer_similarity": candidate_answer_similarity,
                "candidate_label": candidate_label,
                "candidate_outcome": candidate_outcome,
                "returned_answer_similarity": returned_similarity,
                "returned_answer_correct": returned_correct,
                "lookup_latency_seconds": lookup_seconds,
                "cache_size_after": cache.size,
                "construction_tokens_before": 0,
                "construction_tokens_after": 0,
            }
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if event_index % args.checkpoint_every == 0:
                print(
                    f"vcache seed={seed} {event_index}/{total} entries={cache.size} "
                    f"oracle_feedback={oracle.calls} phase={phase}",
                    flush=True,
                )
    elapsed = time.perf_counter() - started
    summary = {
        "system": "vcache",
        "seed": seed,
        "complete": True,
        "settings": {
            "capacity": 0,
            "policy": "verified",
            "delta": args.vcache_delta,
            "threshold": args.vcache_threshold,
            "minimum_observations_to_exploit": args.vcache_min_observations,
            "feedback": "pairwise Qwen answer-cosine oracle",
            "answer_equivalence_threshold": ANSWER_EQUIVALENCE_THRESHOLD,
        },
        **_round_summary(
            records=records,
            operational=operational,
            candidate=candidate_confusion,
            token_counts=token_counts,
            construction_tokens=0,
        ),
        "native_diagnostics": {
            "cache_size": cache.size,
            "active_query_ids": len(active_ids),
            "oracle_feedback_calls": oracle.calls,
            "adaptation_phase_counts": dict(sorted(phase_counts.items())),
        },
        "internal_llm": {
            "source": "offline_pairwise_answer_cosine_oracle",
            "calls": 0,
            "total_tokens": 0,
        },
        "wall_seconds": elapsed,
    }
    cache.close()
    _write_json(summary_path, summary)
    return summary


def run_system(args: argparse.Namespace) -> None:
    shared = load_shared(args.shared_dir)
    manifest = shared["manifest"]
    prepared_seeds = set(manifest["selection"]["seeds"])
    if any(seed not in prepared_seeds for seed in args.seeds):
        raise ValueError("requested seed was not materialized during prepare")
    queries = load_queries(args.query_path)
    query_ids = shared["query_ids"]
    encoder = SelectedEncoder(
        queries, query_ids, shared["query_vectors"], shared["answer_vectors"]
    )
    args.encoder = encoder
    answer_by_id = {
        int(query_id): np.asarray(vector, dtype=np.float32)
        for query_id, vector in zip(query_ids.tolist(), shared["answer_vectors"], strict=True)
    }
    token_counts = {
        int(query_id): int(count)
        for query_id, count in zip(query_ids.tolist(), shared["generation_token_counts"], strict=True)
    }
    graph = EquivalenceGraph(
        query_ids,
        shared["equivalent_indptr"],
        shared["equivalent_indices"],
        shared["query_vectors"],
    )
    system_dir = args.out_dir / args.system
    system_dir.mkdir(parents=True, exist_ok=True)
    run_manifest_path = system_dir / "run_manifest.json"
    if run_manifest_path.exists():
        raise FileExistsError(f"run manifest already exists: {run_manifest_path}")
    _write_json(
        run_manifest_path,
        {
            "created_at": _utc_now(),
            "system": args.system,
            "seeds": args.seeds,
            "shared_manifest_sha256": _sha256(args.shared_dir / "manifest.json"),
            "shared_benchmark": manifest["benchmark"],
            "query_events_per_round": (
                min(args.max_events, len(query_ids)) if args.max_events else len(query_ids)
            ),
            "debug_max_events": args.max_events,
            "round_reset_policy": "fresh empty cache before each seed only",
            "within_round_reset_count": 0,
        },
    )

    completed: list[int] = []
    for seed in args.seeds:
        order = np.load(
            args.shared_dir / f"order_seed_{seed}.npy", mmap_mode="r", allow_pickle=False
        )
        if args.max_events:
            order = order[: args.max_events]
        oracle = PairwiseAnswerOracle(answer_by_id, ANSWER_EQUIVALENCE_THRESHOLD)
        if args.system == "gencache":
            run_gencache_round(
                args,
                seed=seed,
                order=order,
                queries=queries,
                encoder=encoder,
                oracle=oracle,
                graph=graph,
                token_counts=token_counts,
            )
        else:
            run_vcache_round(
                args,
                seed=seed,
                order=order,
                queries=queries,
                oracle=oracle,
                graph=graph,
                token_counts=token_counts,
            )
        completed.append(seed)
        print(f"{args.system} completed seed={seed}", flush=True)
    _write_json(system_dir / "completed.json", {"seeds": completed, "completed_at": _utc_now()})


def _mean_summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(array))
    std = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
    half_width = T95_DF2 * std / math.sqrt(len(array)) if len(array) == 3 else 0.0
    return {
        "mean": mean,
        "sample_std": std,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def aggregate(args: argparse.Namespace) -> None:
    raw: dict[str, list[dict[str, Any]]] = {}
    for system in ("gencache", "vcache"):
        raw[system] = []
        for seed in args.seeds:
            path = args.out_dir / system / f"seed_{seed}" / "summary.json"
            if not path.exists():
                raise FileNotFoundError(path)
            raw[system].append(json.loads(path.read_text(encoding="utf-8")))

    metric_paths = {
        "fpr": ("high_level_metrics", "fpr"),
        "net_tokens_saved_per_evaluated_query": (
            "high_level_metrics",
            "net_tokens_saved_per_evaluated_query",
        ),
        "net_saved_tokens": ("high_level_metrics", "net_saved_tokens"),
        "generation_avoided_tokens": ("high_level_metrics", "generation_avoided_tokens"),
        "cache_construction_tokens": ("high_level_metrics", "cache_construction_tokens"),
        "hit_rate": ("operational_confusion", "hit_rate"),
        "precision": ("operational_confusion", "precision"),
        "recall_tpr": ("operational_confusion", "recall_tpr"),
    }
    aggregate_metrics: dict[str, Any] = {}
    for system, rounds in raw.items():
        aggregate_metrics[system] = {
            name: _mean_summary([float(round_[section][key]) for round_ in rounds])
            for name, (section, key) in metric_paths.items()
        }
    paired: dict[str, Any] = {}
    for name, (section, key) in metric_paths.items():
        differences = [
            float(gencache[section][key]) - float(vcache[section][key])
            for gencache, vcache in zip(raw["gencache"], raw["vcache"], strict=True)
        ]
        paired[name] = {"gencache_minus_vcache": _mean_summary(differences)}
    result = {
        "created_at": _utc_now(),
        "benchmark": "attrsc_LMArena-track-b-global-stateful",
        "seeds": args.seeds,
        "aggregation": (
            "macro arithmetic mean over three independent fresh-cache rounds; "
            "sample standard deviation and t(2) 95% confidence interval"
        ),
        "metrics": aggregate_metrics,
        "paired_seed_differences": paired,
        "rounds": raw,
    }
    _write_json(args.out_dir / "summary_three_rounds.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prep = subparsers.add_parser("prepare")
    prep.add_argument("--query-path", type=Path, default=DEFAULT_QUERY_PATH)
    prep.add_argument("--pair-path", type=Path, default=DEFAULT_PAIR_PATH)
    prep.add_argument("--shared-dir", type=Path, default=DEFAULT_SHARED_DIR)
    prep.add_argument("--isolated-shared-dir", type=Path, default=DEFAULT_ISOLATED_SHARED)
    prep.add_argument("--answer-database", type=Path, default=DEFAULT_ANSWER_DB)
    prep.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    prep.add_argument("--generation-max-new-tokens", type=int, default=1024)
    prep.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    prep.add_argument("--overwrite", action="store_true")
    prep.set_defaults(func=prepare)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--system", choices=("gencache", "vcache"), required=True)
    run_parser.add_argument("--query-path", type=Path, default=DEFAULT_QUERY_PATH)
    run_parser.add_argument("--shared-dir", type=Path, default=DEFAULT_SHARED_DIR)
    run_parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    run_parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    run_parser.add_argument("--ollama-url", default="http://127.0.0.1:6388")
    run_parser.add_argument("--embedding-url", default="http://127.0.0.1:6389")
    run_parser.add_argument("--generation-model", default="qwen3.5:9b")
    run_parser.add_argument("--embedding-model", default="qwen3-embedding:8b")
    run_parser.add_argument("--ollama-retries", type=int, default=3)
    run_parser.add_argument("--checkpoint-every", type=int, default=100)
    run_parser.add_argument(
        "--max-events",
        type=int,
        default=0,
        help="debug-only prefix length; 0 evaluates the complete permutation",
    )
    run_parser.add_argument("--gencache-prompt-sim", type=float, default=0.8)
    run_parser.add_argument("--gencache-output-sim", type=float, default=0.75)
    run_parser.add_argument("--gencache-min-examples", type=int, default=4)
    run_parser.add_argument("--gencache-validation-threshold", type=float, default=0.5)
    run_parser.add_argument("--gencache-max-reflections", type=int, default=3)
    run_parser.add_argument("--gencache-max-new-tokens", type=int, default=2048)
    run_parser.add_argument("--gencache-upstream-guard-semantics", action="store_true")
    run_parser.add_argument("--vcache-delta", type=float, default=0.02)
    run_parser.add_argument("--vcache-threshold", type=float, default=0.85)
    run_parser.add_argument("--vcache-min-observations", type=int, default=6)
    run_parser.set_defaults(func=run_system)

    agg = subparsers.add_parser("aggregate")
    agg.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    agg.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    agg.set_defaults(func=aggregate)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must be unique")
    if hasattr(args, "max_events") and args.max_events < 0:
        raise ValueError("max-events must be non-negative")
    for name in (
        "generation_max_new_tokens",
        "checkpoint_every",
        "ollama_retries",
        "gencache_min_examples",
        "gencache_max_reflections",
        "gencache_max_new_tokens",
        "vcache_min_observations",
    ):
        if hasattr(args, name) and getattr(args, name) < 1:
            raise ValueError(f"{name.replace('_', '-')} must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
