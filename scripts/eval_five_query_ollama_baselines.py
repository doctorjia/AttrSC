"""Replay five SemBenchmarkLmArena queries through four warm caches.

Round 1 generates answers for five deterministic real benchmark queries and
inserts the query-answer pairs. Round 2 keeps each cache warm and submits the
EXACT SAME five query strings, with every baseline-native LLM judge enabled
(including vCache's optional upstream LLM comparator). Native Ollama counters
provide per-query token and call accounting for Qwen generation, judging, and
embeddings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import httpx
import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from attrsc.llm.base import LLMResponse


ANSWER_SYSTEM = "Answer accurately and concisely in at most 120 words."


class TrackingOllamaLLM:
    """Small native-Ollama adapter with per-call phase and token records."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        max_new_tokens: int,
        role: str,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.role = role
        self.phase = ""
        self.query_index = -1
        self.records: list[dict[str, Any]] = []
        self.client = httpx.Client(timeout=900.0, trust_env=False)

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
        num_predict = int(kwargs.get("max_new_tokens", self.max_new_tokens))
        started = time.perf_counter()
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": "15m",
            "options": {
                "temperature": float(kwargs.get("temperature", 0.0)),
                "num_predict": num_predict,
                "seed": 42,
            },
        }
        if json_mode:
            request["format"] = "json"
        response = self.client.post(f"{self.base_url}/api/chat", json=request)
        response.raise_for_status()
        payload = response.json()
        message = payload.get("message") or {}
        text = str(message.get("content") or "").strip()
        if not text:
            raise RuntimeError(f"Ollama returned an empty response for {self.role}")
        prompt_tokens = int(payload.get("prompt_eval_count", 0) or 0)
        completion_tokens = int(payload.get("eval_count", 0) or 0)
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        self.records.append(
            {
                "phase": self.phase,
                "query_index": self.query_index,
                "role": self.role,
                "system": system,
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                **usage,
                "done_reason": payload.get("done_reason"),
                "wall_seconds": time.perf_counter() - started,
                "ollama_total_duration_seconds": int(
                    payload.get("total_duration", 0) or 0
                )
                / 1_000_000_000,
            }
        )
        return LLMResponse(text=text, usage=usage, raw=payload)

    def close(self) -> None:
        self.client.close()


class TrackingOllamaEmbedder:
    """SentenceTransformer-shaped Qwen embedder with native token accounting."""

    def __init__(self, *, base_url: str, model: str, batch_size: int = 16) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.batch_size = batch_size
        self.phase = ""
        self.query_index = -1
        self._dim = 4096
        self.records: list[dict[str, Any]] = []
        self.client = httpx.Client(timeout=900.0, trust_env=False)

    @staticmethod
    def _normalize(vector: Iterable[float]) -> np.ndarray:
        result = np.asarray(list(vector), dtype=np.float32)
        norm = float(np.linalg.norm(result))
        return result if norm == 0.0 else result / norm

    def encode(
        self,
        texts: str | Iterable[str],
        show_progress_bar: bool = False,
        **_: Any,
    ) -> np.ndarray:
        del show_progress_bar
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        encoded: list[np.ndarray] = []
        for start in range(0, len(items), self.batch_size):
            batch = items[start : start + self.batch_size]
            started = time.perf_counter()
            response = self.client.post(
                f"{self.base_url}/api/embed",
                json={
                    "model": self.model,
                    "input": batch,
                    "truncate": True,
                    "keep_alive": "15m",
                },
            )
            response.raise_for_status()
            payload = response.json()
            vectors = payload.get("embeddings", [])
            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"Ollama returned {len(vectors)} embeddings for {len(batch)} texts"
                )
            batch_vectors = [self._normalize(vector) for vector in vectors]
            if batch_vectors:
                self._dim = len(batch_vectors[0])
            encoded.extend(batch_vectors)
            self.records.append(
                {
                    "phase": self.phase,
                    "query_index": self.query_index,
                    "requests": 1,
                    "texts": len(batch),
                    "inputs": batch,
                    "prompt_tokens": int(payload.get("prompt_eval_count", 0) or 0),
                    "wall_seconds": time.perf_counter() - started,
                    "ollama_total_duration_seconds": int(
                        payload.get("total_duration", 0) or 0
                    )
                    / 1_000_000_000,
                }
            )
        matrix = np.asarray(encoded, dtype=np.float32)
        return matrix[0] if single else matrix

    @property
    def dim(self) -> int:
        return self._dim

    def close(self) -> None:
        self.client.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet", default="data/vCache_SemBenchmarkLmArena/train.parquet"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--queries", type=int, default=5)
    parser.add_argument("--capacity", type=int, default=50)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--cortex-threshold", type=float, default=0.9)
    parser.add_argument("--gencache-prompt-sim", type=float, default=0.8)
    parser.add_argument("--gencache-output-sim", type=float, default=0.75)
    parser.add_argument("--gencache-min-examples", type=int, default=1)
    parser.add_argument("--vcache-delta", type=float, default=0.02)
    parser.add_argument(
        "--ollama-url", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    )
    parser.add_argument("--generation-model", default="qwen3.5:9b")
    parser.add_argument("--embedding-model", default="qwen3-embedding:8b")
    parser.add_argument("--answer-max-tokens", type=int, default=512)
    parser.add_argument("--internal-max-tokens", type=int, default=1024)
    parser.add_argument(
        "--out", default="results/five_query_ollama_baselines"
    )
    return parser.parse_args()


def select_queries(path: str, *, count: int, seed: int) -> list[dict[str, Any]]:
    """Select deterministic, bounded-length prompts from distinct classes."""
    representatives: dict[int, dict[str, Any]] = {}
    row_index = 0
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(
        batch_size=4096, columns=["id", "prompt", "ID_Set"]
    ):
        for row in batch.to_pylist():
            query = str(row["prompt"] or "").strip()
            class_id = int(row["ID_Set"])
            if (
                20 <= len(query) <= 220
                and "?" in query
                and class_id not in representatives
            ):
                representatives[class_id] = {
                    "row_index": row_index,
                    "row_id": int(row["id"]),
                    "class_id": class_id,
                    "query": query,
                }
            row_index += 1
    if len(representatives) < count:
        raise ValueError(f"needed {count} eligible classes, found {len(representatives)}")
    chosen_ids = random.Random(seed).sample(sorted(representatives), count)
    return sorted((representatives[class_id] for class_id in chosen_ids), key=lambda x: x["row_index"])


def phase_llm_summary(
    llms: Iterable[TrackingOllamaLLM], phase: str
) -> dict[str, Any]:
    rows = [row for llm in llms for row in llm.records if row["phase"] == phase]
    roles = Counter(row["role"] for row in rows)
    prompt = sum(int(row["prompt_tokens"]) for row in rows)
    completion = sum(int(row["completion_tokens"]) for row in rows)
    return {
        "calls": len(rows),
        "calls_by_role": dict(sorted(roles.items())),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "tokens_per_call": (prompt + completion) / len(rows) if rows else 0.0,
        "wall_seconds": sum(float(row["wall_seconds"]) for row in rows),
        "ollama_total_duration_seconds": sum(
            float(row["ollama_total_duration_seconds"]) for row in rows
        ),
        "truncated_calls": sum(row["done_reason"] == "length" for row in rows),
        "estimated_api_cost_usd": 0.0,
    }


def phase_embedding_summary(
    embedder: TrackingOllamaEmbedder, phase: str
) -> dict[str, Any]:
    rows = [row for row in embedder.records if row["phase"] == phase]
    return {
        "requests": sum(int(row["requests"]) for row in rows),
        "texts": sum(int(row["texts"]) for row in rows),
        "prompt_tokens": sum(int(row["prompt_tokens"]) for row in rows),
        "wall_seconds": sum(float(row["wall_seconds"]) for row in rows),
        "ollama_total_duration_seconds": sum(
            float(row["ollama_total_duration_seconds"]) for row in rows
        ),
    }


def build_cache(
    system: str,
    args: argparse.Namespace,
    embedder: TrackingOllamaEmbedder,
    internal_llm: TrackingOllamaLLM,
) -> Any:
    if system == "cortex":
        from baseline.cortex import CortexWrapper

        return CortexWrapper(
            capacity=args.capacity,
            sim_threshold=args.cortex_threshold,
            judge_llm=internal_llm,
            sentence_model=embedder,
        )
    if system == "gencache":
        from baseline.gencache import GenCacheWrapper

        return GenCacheWrapper(
            capacity=args.capacity,
            prompt_sim=args.gencache_prompt_sim,
            output_sim=args.gencache_output_sim,
            codegen_llm=internal_llm,
            valid_llm=internal_llm,
            min_examples=args.gencache_min_examples,
            validation_threshold=0.5,
            max_reflections=1,
            sentence_model=embedder,
        )
    if system == "krites":
        from baseline.krites import KritesWrapper

        return KritesWrapper(
            capacity=args.capacity,
            threshold=args.threshold,
            sigma_min=0.0,
            sentence_model=embedder,
        )
    if system == "vcache":
        from baseline.vcache import VCacheWrapper

        cache = VCacheWrapper(
            capacity=args.capacity,
            policy="verified",
            delta=args.vcache_delta,
            threshold=args.threshold,
            comparison="llm",
            judge_llm=internal_llm,
            model_name=f"ollama:{args.embedding_model}",
        )
        cache._text_enc = embedder
        return cache
    raise ValueError(f"unknown system: {system}")


def insert_seed(cache: Any, system: str, row: dict[str, Any], answer: str) -> None:
    if system == "krites":
        cache.insert_static(row["query"], answer)
    elif system == "vcache":
        cache.force_insert(row["query"], answer, id_set=row["class_id"])
    else:
        cache.insert(row["query"], answer)


def lookup_modified(cache: Any, system: str, query: str) -> tuple[bool, str, float | None, str]:
    if system == "cortex":
        result = cache.lookup(query)
        if result is None:
            return False, "", None, "stage_1_miss"
        answer, similarity, _ = result
        return bool(answer), answer, float(similarity), "hit" if answer else "judge_reject"
    if system == "krites":
        result = cache.lookup(query)
        return result.hit, result.answer, float(result.sim), result.tier
    result = cache.lookup(query) if system == "gencache" else cache.lookup_verified_readonly(query)
    if result is None:
        return False, "", None, "miss"
    return True, str(result[0]), float(result[1]), "hit"


def insert_after_round_2_miss(
    cache: Any,
    system: str,
    query: str,
    answer: str,
    *,
    id_set: int,
    lookup_state: Any,
    internal_llm: TrackingOllamaLLM,
) -> None:
    if system == "cortex" or system == "gencache":
        cache.insert(query, answer)
    elif system == "krites":
        cache.insert_dynamic(query, answer)
        if lookup_state.grey_zone and lookup_state.static_candidate is not None:
            cached_query, cached_answer = lookup_state.static_candidate
            cache.verify_and_promote(
                query, cached_query, cached_answer, internal_llm
            )
    else:
        cache.write_back_verified_feedback(query, answer, id_set=id_set)


def run_system(
    system: str, args: argparse.Namespace, sample: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    embedder = TrackingOllamaEmbedder(
        base_url=args.ollama_url, model=args.embedding_model
    )
    answer_llm = TrackingOllamaLLM(
        base_url=args.ollama_url,
        model=args.generation_model,
        max_new_tokens=args.answer_max_tokens,
        role="answer_generation",
    )
    internal_llm = TrackingOllamaLLM(
        base_url=args.ollama_url,
        model=args.generation_model,
        max_new_tokens=args.internal_max_tokens,
        role="baseline_internal",
    )
    cache = build_cache(system, args, embedder, internal_llm)
    rows: list[dict[str, Any]] = []
    cached_answers: list[str] = []

    round_1 = "round_1_original_queries"
    round_2 = "round_2_same_queries"
    answer_llm.phase = embedder.phase = internal_llm.phase = round_1
    for index, source in enumerate(sample):
        answer_llm.query_index = embedder.query_index = internal_llm.query_index = index
        llm_record_start = (len(answer_llm.records), len(internal_llm.records))
        embedding_record_start = len(embedder.records)
        response = answer_llm.generate(source["query"], system=ANSWER_SYSTEM)
        cached_answers.append(response.text)
        insert_seed(cache, system, source, response.text)
        usage = response.usage or {}
        query_llm_records = (
            answer_llm.records[llm_record_start[0] :]
            + internal_llm.records[llm_record_start[1] :]
        )
        query_embedding_records = embedder.records[embedding_record_start:]
        rows.append(
            {
                "system": system,
                "round": round_1,
                "query_index": index,
                **source,
                "answer": response.text,
                "hit": False,
                "lookup_state": "seed_insert",
                "llm_calls": query_llm_records,
                "llm_call_count": len(query_llm_records),
                "llm_total_tokens": sum(r["total_tokens"] for r in query_llm_records),
                "embedding_calls": query_embedding_records,
                "embedding_request_count": sum(r["requests"] for r in query_embedding_records),
                "embedding_prompt_tokens": sum(r["prompt_tokens"] for r in query_embedding_records),
                **usage,
            }
        )

    answer_llm.phase = embedder.phase = internal_llm.phase = round_2
    round_2_hits = 0
    for index, (source, cached_answer) in enumerate(zip(sample, cached_answers)):
        answer_llm.query_index = embedder.query_index = internal_llm.query_index = index
        query = source["query"]
        llm_record_start = (len(answer_llm.records), len(internal_llm.records))
        embedding_record_start = len(embedder.records)
        raw_lookup = cache.lookup(query) if system == "krites" else None
        if system == "krites":
            hit = raw_lookup.hit
            returned = raw_lookup.answer
            similarity = float(raw_lookup.sim)
            state = raw_lookup.tier
        else:
            hit, returned, similarity, state = lookup_modified(cache, system, query)
        usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        if hit:
            round_2_hits += 1
            final_answer = returned
        else:
            response = answer_llm.generate(query, system=ANSWER_SYSTEM)
            final_answer = response.text
            usage = response.usage or usage
            insert_after_round_2_miss(
                cache,
                system,
                query,
                final_answer,
                id_set=source["class_id"],
                lookup_state=raw_lookup,
                internal_llm=internal_llm,
            )
        query_llm_records = (
            answer_llm.records[llm_record_start[0] :]
            + internal_llm.records[llm_record_start[1] :]
        )
        query_embedding_records = embedder.records[embedding_record_start:]
        rows.append(
            {
                "system": system,
                "round": round_2,
                "query_index": index,
                **source,
                "exact_prompt_replayed": True,
                "answer": final_answer,
                "hit": hit,
                "lookup_state": state,
                "similarity": similarity,
                "llm_calls": query_llm_records,
                "llm_call_count": len(query_llm_records),
                "llm_total_tokens": sum(r["total_tokens"] for r in query_llm_records),
                "embedding_calls": query_embedding_records,
                "embedding_request_count": sum(r["requests"] for r in query_embedding_records),
                "embedding_prompt_tokens": sum(r["prompt_tokens"] for r in query_embedding_records),
                **usage,
            }
        )

    llms = [answer_llm, internal_llm]
    rounds: dict[str, Any] = {}
    for phase in (round_1, round_2):
        llm_summary = phase_llm_summary(llms, phase)
        embedding_summary = phase_embedding_summary(embedder, phase)
        rounds[phase] = {
            "llm": llm_summary,
            "embedding": embedding_summary,
            "combined_model_tokens": (
                llm_summary["total_tokens"] + embedding_summary["prompt_tokens"]
            ),
        }
    c1 = rounds[round_1]["llm"]
    c2 = rounds[round_2]["llm"]
    summary: dict[str, Any] = {
        "rounds": rounds,
        "round_2_hits": round_2_hits,
        "round_2_misses": len(sample) - round_2_hits,
        "round_2_hit_rate": round_2_hits / len(sample),
        "llm_call_delta_round_2_minus_1": c2["calls"] - c1["calls"],
        "llm_token_delta_round_2_minus_1": c2["total_tokens"] - c1["total_tokens"],
        "llm_token_ratio_round_2_over_1": (
            c2["total_tokens"] / c1["total_tokens"] if c1["total_tokens"] else math.nan
        ),
        "cache_size": int(cache.size),
    }
    if system == "gencache":
        summary["gencache"] = {
            "clusters": cache._db.n_clusters,
            "validated_programs": cache.n_programs,
            "codegen_calls": cache.codegen_calls,
            "validation_calls": cache.validation_calls,
        }
    elif system == "krites":
        summary["krites"] = {"promotions": cache.promotions}
    elif system == "vcache":
        summary["vcache"] = {
            "judge_calls": cache.judge_calls,
            "judge_usage": cache.judge_usage,
            "comparison": cache.comparison,
        }

    if hasattr(cache, "close"):
        cache.close()
    embedder.close()
    answer_llm.close()
    internal_llm.close()
    return summary, rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = select_queries(args.parquet, count=args.queries, seed=args.seed)
    print(f"selected {len(sample)} SemBenchmarkLmArena queries")
    write_jsonl(out_dir / "sample.jsonl", sample)

    systems: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    for system in ("cortex", "gencache", "krites", "vcache"):
        print(f"running {system}", flush=True)
        systems[system], rows = run_system(system, args, sample)
        all_rows.extend(rows)
        write_jsonl(out_dir / f"{system}_per_query.jsonl", rows)

    summary = {
        "experiment": "five_query_ollama_baseline_comparison",
        "dataset": args.parquet,
        "protocol": {
            "round_1": "Generate answers for five real benchmark queries and insert each query-answer pair.",
            "round_2": "With the cache warm and native judges enabled, replay the exact same five input query strings; generate and write back on a native miss.",
            "cache_reset_between_rounds": False,
            "exact_same_query_strings_between_rounds": True,
            "same_source_queries_across_systems": True,
            "answer_system_prompt": ANSWER_SYSTEM,
        },
        "sample": {"seed": args.seed, "queries": len(sample)},
        "models": {
            "llm": args.generation_model,
            "embedding": args.embedding_model,
            "source": "local_ollama",
            "thinking": False,
            "monetary_api_cost_usd": 0.0,
        },
        "config": {
            "capacity": args.capacity,
            "threshold": args.threshold,
            "cortex_threshold": args.cortex_threshold,
            "gencache_prompt_similarity": args.gencache_prompt_sim,
            "gencache_output_similarity": args.gencache_output_sim,
            "gencache_min_examples": args.gencache_min_examples,
            "vcache_delta": args.vcache_delta,
        },
        "systems": systems,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_jsonl(out_dir / "all_per_query.jsonl", all_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
