"""Rerun the SemBenchmarkLmArena vCache pilot with local Ollama models.

The revised vCache wrapper is evaluated in ``comparison="benchmark"`` mode so
that online feedback uses the benchmark's ``ID_Set`` equivalence labels.  Local
Qwen embeddings drive lookup, and local Qwen generation supplies a real answer
for every cache miss before vCache receives feedback.  The existing DeepSeek
admission judge remains a shadow observer so its token cost cannot alter the
cache trajectory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baseline.vcache import VCacheWrapper
from scripts.eval_cache_update_judge_lmarena import (
    JUDGE_SYSTEM,
    JUDGE_TEMPLATE,
    UpdateEvent,
    load_class_balanced_slice,
    run_shadow_judges,
    write_jsonl,
)


class OllamaEmbeddingEncoder:
    """Sentence-transformers-compatible encoder backed by Ollama ``/api/embed``."""

    def __init__(self, *, base_url: str, model: str, batch_size: int = 16) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.batch_size = batch_size
        self.client = httpx.Client(timeout=600.0, trust_env=False)
        self.cache: dict[str, list[float]] = {}
        self.requests = 0
        self.texts_embedded = 0
        self.prompt_eval_tokens = 0
        self.total_duration_ns = 0

    @staticmethod
    def _normalize(vector: list[float]) -> list[float]:
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]

    def encode(self, texts: list[str]) -> list[list[float]]:
        missing = list(dict.fromkeys(text for text in texts if text not in self.cache))
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            response = self.client.post(
                f"{self.base_url}/api/embed",
                json={
                    "model": self.model,
                    "input": batch,
                    "truncate": True,
                    "keep_alive": "10m",
                },
            )
            response.raise_for_status()
            payload = response.json()
            embeddings = payload.get("embeddings", [])
            if len(embeddings) != len(batch):
                raise RuntimeError(
                    f"Ollama returned {len(embeddings)} embeddings for {len(batch)} texts"
                )
            for text, embedding in zip(batch, embeddings):
                self.cache[text] = self._normalize([float(value) for value in embedding])
            self.requests += 1
            self.texts_embedded += len(batch)
            self.prompt_eval_tokens += int(payload.get("prompt_eval_count", 0) or 0)
            self.total_duration_ns += int(payload.get("total_duration", 0) or 0)
        return [self.cache[text] for text in texts]

    def summary(self) -> dict[str, Any]:
        dimension = len(next(iter(self.cache.values()))) if self.cache else 0
        return {
            "requests": self.requests,
            "unique_texts_embedded": self.texts_embedded,
            "prompt_eval_tokens": self.prompt_eval_tokens,
            "embedding_dimension": dimension,
            "total_duration_seconds": self.total_duration_ns / 1_000_000_000,
        }

    def close(self) -> None:
        self.client.close()


class OllamaGenerator:
    """Non-thinking Ollama chat generator with native token accounting."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        max_new_tokens: int,
        retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.retries = retries
        self.client = httpx.Client(timeout=900.0, trust_env=False)
        self.rows: list[dict[str, Any]] = []

    def generate(self, query: str, *, event_index: int, row_id: int) -> str:
        last_error = ""
        for attempt in range(self.retries):
            started = time.perf_counter()
            try:
                response = self.client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": query}],
                        "stream": False,
                        "think": False,
                        "keep_alive": "10m",
                        "options": {
                            "temperature": 0,
                            "num_predict": self.max_new_tokens,
                        },
                    },
                )
                response.raise_for_status()
                payload = response.json()
                message = payload.get("message") or {}
                answer = str(message.get("content") or "").strip()
                if not answer:
                    raise RuntimeError("Ollama returned an empty answer")
                prompt_tokens = int(payload.get("prompt_eval_count", 0) or 0)
                completion_tokens = int(payload.get("eval_count", 0) or 0)
                self.rows.append(
                    {
                        "event_index": event_index,
                        "row_id": row_id,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "done_reason": payload.get("done_reason"),
                        "thinking_present": bool(message.get("thinking")),
                        "wall_seconds": time.perf_counter() - started,
                        "total_duration_seconds": int(
                            payload.get("total_duration", 0) or 0
                        )
                        / 1_000_000_000,
                    }
                )
                return answer
            except Exception as exc:  # noqa: BLE001 - persist retry context
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < self.retries:
                    time.sleep(2**attempt)
        raise RuntimeError(f"Ollama generation failed after {self.retries} attempts: {last_error}")

    def summary(self) -> dict[str, Any]:
        prompt_tokens = sum(row["prompt_tokens"] for row in self.rows)
        completion_tokens = sum(row["completion_tokens"] for row in self.rows)
        return {
            "calls": len(self.rows),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "thinking_responses": sum(bool(row["thinking_present"]) for row in self.rows),
            "output_truncated_calls": sum(
                row["done_reason"] == "length" for row in self.rows
            ),
            "wall_seconds": sum(row["wall_seconds"] for row in self.rows),
            "ollama_total_duration_seconds": sum(
                row["total_duration_seconds"] for row in self.rows
            ),
            "estimated_api_cost_usd": 0.0,
        }

    def close(self) -> None:
        self.client.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet",
        default="data/vCache_SemBenchmarkLmArena/train.parquet",
    )
    parser.add_argument("--response-col", default="response_gpt-4o-mini")
    parser.add_argument("--classes", type=int, default=25)
    parser.add_argument("--warmup-per-class", type=int, default=4)
    parser.add_argument("--test-per-class", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--capacity", type=int, default=500)
    parser.add_argument("--vcache-delta", type=float, default=0.02)
    parser.add_argument(
        "--ollama-url",
        default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
    )
    parser.add_argument("--embedding-model", default="qwen3-embedding:8b")
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--generation-model", default="qwen3.5:9b")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--judge-model", default="deepseek-v4-flash")
    parser.add_argument("--judge-workers", type=int, default=24)
    parser.add_argument("--judge-retries", type=int, default=3)
    parser.add_argument("--skip-admission-judge", action="store_true")
    parser.add_argument(
        "--out",
        default="results/vcache_update_judge_lmarena_ollama_pilot",
    )
    return parser.parse_args()


def retrieved_id_set(cache: VCacheWrapper, query: str) -> int | None:
    """Read the ID_Set of the nearest entry after a successful lookup."""
    policy_cache = cache._vcache.vcache_policy.cache
    knn = policy_cache.get_knn(prompt=query, k=1)
    if not knn:
        return None
    _, embedding_id = knn[0]
    try:
        return int(policy_cache.get_metadata(embedding_id=embedding_id).id_set)
    except (KeyError, TypeError, ValueError):
        return None


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    slice_args = SimpleNamespace(**vars(args))
    warmup, test = load_class_balanced_slice(slice_args)
    print(f"slice: {len(warmup)} warmup, {len(test)} test, {args.classes} classes")

    encoder = OllamaEmbeddingEncoder(
        base_url=args.ollama_url,
        model=args.embedding_model,
        batch_size=args.embedding_batch_size,
    )
    generator = OllamaGenerator(
        base_url=args.ollama_url,
        model=args.generation_model,
        max_new_tokens=args.max_new_tokens,
    )
    cache = VCacheWrapper(
        capacity=args.capacity,
        policy="verified",
        delta=args.vcache_delta,
        comparison="benchmark",
        model_name=f"ollama:{args.embedding_model}",
    )
    cache._text_enc = encoder

    print(f"precomputing {len(warmup) + len(test)} local Ollama embeddings")
    encoder.encode([example.query for example in warmup + test])
    for example in warmup:
        cache.insert(
            example.query,
            example.answer,
            id_set=example.class_id,
        )

    events: list[UpdateEvent] = []
    hits = 0
    correct_hits = 0
    incorrect_hits = 0
    hit_rows: list[dict[str, Any]] = []
    print("running revised vCache test stream")
    for example in test:
        result = cache.lookup_verified_readonly(example.query)
        if result is not None:
            hits += 1
            returned_id_set = retrieved_id_set(cache, example.query)
            correct = returned_id_set == example.class_id
            correct_hits += int(correct)
            incorrect_hits += int(not correct)
            hit_rows.append(
                {
                    "row_id": example.row_id,
                    "class_id": example.class_id,
                    "returned_id_set": returned_id_set,
                    "correct": correct,
                    "similarity": result[1],
                }
            )
            continue

        event_index = len(events)
        answer = generator.generate(
            example.query,
            event_index=event_index,
            row_id=example.row_id,
        )
        events.append(
            UpdateEvent(
                event_index=event_index,
                system="vcache",
                row_id=example.row_id,
                class_id=example.class_id,
                query=example.query,
                answer=answer,
            )
        )
        cache.write_back_verified_feedback(
            example.query,
            answer,
            id_set=example.class_id,
        )

    write_jsonl(out_dir / "vcache_update_events.jsonl", [asdict(event) for event in events])
    write_jsonl(out_dir / "vcache_generation_usage.jsonl", generator.rows)
    write_jsonl(out_dir / "vcache_hits.jsonl", hit_rows)

    admission: dict[str, dict[str, Any]] = {}
    if not args.skip_admission_judge:
        api_key = os.environ.get("OPENAI_API_KEY", "")
        base_url = os.environ.get("OPENAI_BASE_URL", "")
        if not api_key or not base_url:
            raise SystemExit("OPENAI_API_KEY and OPENAI_BASE_URL must be set for the judge")
        print(f"running {len(events)} DeepSeek shadow admission judges")
        judge_args = SimpleNamespace(
            judge_workers=args.judge_workers,
            judge_retries=args.judge_retries,
            model=args.judge_model,
        )
        admission = run_shadow_judges(
            judge_args,
            {"vcache": events},
            api_key=api_key,
            base_url=base_url,
            out_dir=out_dir,
        )

    generation_summary = generator.summary()
    embedding_summary = encoder.summary()
    summary = {
        "experiment": "vcache_update_admission_judge_lmarena_ollama_pilot",
        "dataset": str(Path(args.parquet)),
        "warmup_response_column": args.response_col,
        "embedding": {
            "source": "local_ollama",
            "model": args.embedding_model,
            **embedding_summary,
        },
        "fallback_generation": {
            "source": "local_ollama",
            "model": args.generation_model,
            "thinking": False,
            "max_new_tokens": args.max_new_tokens,
            **generation_summary,
        },
        "admission_judge": {
            "source": "deepseek_openai_compatible",
            "model": args.judge_model,
            "thinking": {"type": "disabled"},
            "reasoning_effort": None,
            "mode": "shadow",
            "prompt": {
                "system": JUDGE_SYSTEM,
                "user_template": JUDGE_TEMPLATE,
            },
        },
        "sample": {
            "seed": args.seed,
            "classes": args.classes,
            "warmup_per_class": args.warmup_per_class,
            "test_per_class": args.test_per_class,
            "warmup_rows": len(warmup),
            "test_rows": len(test),
        },
        "baseline": {
            "vcache": {
                "policy": "verified",
                "comparison": "benchmark",
                "delta": args.vcache_delta,
                "capacity": args.capacity,
                "hits": hits,
                "misses": len(events),
                "hit_rate": hits / len(test),
                "correct_hits": correct_hits,
                "incorrect_hits": incorrect_hits,
                "hit_precision": correct_hits / hits if hits else None,
                "correct_cache_coverage": correct_hits / len(test),
                "cache_size": cache.size,
                "fallback_generation_usage": generation_summary,
            }
        },
        "added_admission_judge": admission,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    cache.close()
    encoder.close()
    generator.close()


if __name__ == "__main__":
    main()
