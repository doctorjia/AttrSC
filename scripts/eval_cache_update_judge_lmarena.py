"""Pilot the token cost of an added cache-update judge on SemBenchmarkLmArena.

The admission judge runs in shadow mode: it observes every test-time update
attempt but does not change the baseline cache state. This isolates added token
cost from any hit-rate changes caused by judge rejections.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import statistics
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from attrsc.llm.base import LLMResponse
import pyarrow.parquet as pq


JUDGE_SYSTEM = (
    "You are a strict semantic-cache admission judge. Return only YES or NO."
)
JUDGE_TEMPLATE = """User query:
{query}

Candidate answer:
{answer}

Should this query-answer pair be admitted to a semantic cache? Return YES only
if the answer is correct, complete, self-contained, non-refusal, and safe to
reuse for semantically equivalent queries. Otherwise return NO."""

DEEPSEEK_INPUT_CACHE_HIT_PER_M = 0.0028
DEEPSEEK_INPUT_CACHE_MISS_PER_M = 0.14
DEEPSEEK_OUTPUT_PER_M = 0.28


@dataclass(frozen=True)
class Example:
    row_index: int
    row_id: int
    class_id: int
    query: str
    answer: str


@dataclass(frozen=True)
class UpdateEvent:
    event_index: int
    system: str
    row_id: int
    class_id: int
    query: str
    answer: str


class DeepSeekNonThinkingLLM:
    """Small adapter for GenCache and Krites with measured token accounting."""

    def __init__(
        self,
        *,
        model: str,
        max_tokens: int,
        api_key: str,
        base_url: str,
    ) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.max_tokens = max_tokens
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.prompt_cache_hit_tokens = 0
        self.prompt_cache_miss_tokens = 0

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
        params: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", 0),
            "max_tokens": kwargs.get("max_new_tokens", self.max_tokens),
            "extra_body": {"thinking": {"type": "disabled"}},
        }
        if json_mode:
            params["response_format"] = {"type": "json_object"}
        response = self.client.chat.completions.create(**params)
        usage = usage_dict(response.usage)
        self.calls += 1
        self.prompt_tokens += usage["prompt_tokens"]
        self.completion_tokens += usage["completion_tokens"]
        self.prompt_cache_hit_tokens += usage["prompt_cache_hit_tokens"]
        self.prompt_cache_miss_tokens += usage["prompt_cache_miss_tokens"]
        return LLMResponse(
            text=response.choices[0].message.content or "",
            usage=usage,
            raw=response,
        )

    def summary(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "prompt_cache_hit_tokens": self.prompt_cache_hit_tokens,
            "prompt_cache_miss_tokens": self.prompt_cache_miss_tokens,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet",
        default="data/vCache_SemBenchmarkLmArena/train.parquet",
    )
    parser.add_argument("--response-col", default="response_gpt-4o-mini")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--bge-model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--classes", type=int, default=25)
    parser.add_argument("--warmup-per-class", type=int, default=4)
    parser.add_argument("--test-per-class", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--capacity", type=int, default=500)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--gencache-prompt-sim", type=float, default=0.8)
    parser.add_argument("--gencache-output-sim", type=float, default=0.75)
    parser.add_argument("--gencache-min-examples", type=int, default=4)
    parser.add_argument("--gencache-max-reflections", type=int, default=1)
    parser.add_argument("--vcache-delta", type=float, default=0.02)
    parser.add_argument("--judge-workers", type=int, default=24)
    parser.add_argument("--judge-retries", type=int, default=3)
    parser.add_argument("--skip-admission-judge", action="store_true")
    parser.add_argument("--skip-gencache-codegen", action="store_true")
    parser.add_argument(
        "--out",
        default="results/cache_update_judge_lmarena_pilot",
    )
    return parser.parse_args()


def usage_dict(usage: Any) -> dict[str, int]:
    if usage is None:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 0,
        }
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    cache_hit = int(getattr(usage, "prompt_cache_hit_tokens", 0) or 0)
    cache_miss = int(getattr(usage, "prompt_cache_miss_tokens", 0) or 0)
    if cache_hit + cache_miss == 0:
        details = getattr(usage, "prompt_tokens_details", None)
        cache_hit = int(getattr(details, "cached_tokens", 0) or 0)
        cache_miss = max(0, prompt - cache_hit)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_cache_hit_tokens": cache_hit,
        "prompt_cache_miss_tokens": cache_miss,
    }


def load_class_balanced_slice(args: argparse.Namespace) -> tuple[list[Example], list[Example]]:
    needed = args.warmup_per_class + args.test_per_class
    table = pq.read_table(
        args.parquet,
        columns=["id", "prompt", "ID_Set", args.response_col],
    )
    grouped: dict[int, list[Example]] = defaultdict(list)
    columns = table.to_pydict()
    for row_index, (row_id, query, class_id, answer) in enumerate(
        zip(
            columns["id"],
            columns["prompt"],
            columns["ID_Set"],
            columns[args.response_col],
        )
    ):
        if query and answer and len(grouped[int(class_id)]) < needed:
            grouped[int(class_id)].append(
                Example(
                    row_index=row_index,
                    row_id=int(row_id),
                    class_id=int(class_id),
                    query=str(query),
                    answer=str(answer),
                )
            )
    eligible = sorted(class_id for class_id, rows in grouped.items() if len(rows) >= needed)
    if len(eligible) < args.classes:
        raise ValueError(f"need {args.classes} eligible classes, found {len(eligible)}")
    selected = set(random.Random(args.seed).sample(eligible, args.classes))
    warmup: list[Example] = []
    test: list[Example] = []
    for class_id in selected:
        rows = grouped[class_id]
        warmup.extend(rows[: args.warmup_per_class])
        test.extend(rows[args.warmup_per_class : needed])
    warmup.sort(key=lambda row: row.row_index)
    test.sort(key=lambda row: row.row_index)
    return warmup, test


def make_event(system: str, example: Example, index: int) -> UpdateEvent:
    return UpdateEvent(
        event_index=index,
        system=system,
        row_id=example.row_id,
        class_id=example.class_id,
        query=example.query,
        answer=example.answer,
    )


def run_krites(
    args: argparse.Namespace,
    warmup: list[Example],
    test: list[Example],
    api_key: str,
    base_url: str,
) -> tuple[dict[str, Any], list[UpdateEvent]]:
    from baseline.krites import KritesWrapper

    verifier = DeepSeekNonThinkingLLM(
        model=args.model,
        max_tokens=3,
        api_key=api_key,
        base_url=base_url,
    )
    cache = KritesWrapper(
        capacity=args.capacity,
        threshold=args.threshold,
        sigma_min=0.0,
        model_name=args.bge_model,
    )
    for example in warmup:
        cache.insert_static(example.query, example.answer)
    events: list[UpdateEvent] = []
    hits = 0
    correct_hits = 0
    for example in test:
        lookup = cache.lookup(example.query)
        if lookup.hit:
            hits += 1
            correct_hits += int(lookup.answer in {
                row.answer for row in warmup + test if row.class_id == example.class_id
            })
            continue
        events.append(make_event("krites", example, len(events)))
        cache.insert_dynamic(example.query, example.answer)
        if lookup.grey_zone and lookup.static_candidate is not None:
            cached_query, cached_answer = lookup.static_candidate
            cache.verify_and_promote(
                example.query,
                cached_query,
                cached_answer,
                verifier,
            )
    summary = {
        "hits": hits,
        "misses": len(events),
        "hit_rate": hits / len(test),
        "class_correct_hits": correct_hits,
        "class_correct_hit_rate": correct_hits / hits if hits else 0.0,
        "cache_size": cache.size,
        "promotions": cache.promotions,
        "existing_verifier_usage": verifier.summary(),
    }
    del cache
    gc.collect()
    return summary, events


def run_gencache(
    args: argparse.Namespace,
    warmup: list[Example],
    test: list[Example],
    api_key: str,
    base_url: str,
) -> tuple[dict[str, Any], list[UpdateEvent]]:
    from baseline.gencache import GenCacheWrapper

    synthesis_llm = None
    if not args.skip_gencache_codegen:
        synthesis_llm = DeepSeekNonThinkingLLM(
            model=args.model,
            max_tokens=2048,
            api_key=api_key,
            base_url=base_url,
        )
    cache = GenCacheWrapper(
        capacity=args.capacity,
        model_name=args.bge_model,
        prompt_sim=args.gencache_prompt_sim,
        output_sim=args.gencache_output_sim,
        codegen_llm=synthesis_llm,
        valid_llm=synthesis_llm,
        min_examples=args.gencache_min_examples,
        validation_threshold=0.5,
        max_reflections=args.gencache_max_reflections,
    )
    for example in warmup:
        cache.insert(example.query, example.answer)
    events: list[UpdateEvent] = []
    hits = 0
    for example in test:
        result = cache.lookup(example.query)
        if result is not None:
            hits += 1
            continue
        events.append(make_event("gencache", example, len(events)))
        cache.insert(example.query, example.answer)
    summary = {
        "hits": hits,
        "misses": len(events),
        "hit_rate": hits / len(test),
        "cache_size": cache.size,
        "clusters": cache._db.n_clusters,
        "validated_programs": cache.n_programs,
        "codegen_calls": cache.codegen_calls,
        "validation_calls": cache.validation_calls,
        "built_in_generation_usage": cache.generation_usage,
    }
    del cache
    gc.collect()
    return summary, events


def run_vcache(
    args: argparse.Namespace,
    warmup: list[Example],
    test: list[Example],
) -> tuple[dict[str, Any], list[UpdateEvent]]:
    from baseline.vcache import VCacheWrapper

    cache = VCacheWrapper(
        capacity=args.capacity,
        policy="verified",
        delta=args.vcache_delta,
        threshold=args.threshold,
        model_name=args.bge_model,
        comparison="benchmark",
    )
    for example in warmup:
        cache.insert(example.query, example.answer, id_set=example.class_id)
    events: list[UpdateEvent] = []
    hits = 0
    for example in test:
        result = cache.lookup_verified_readonly(example.query)
        if result is not None:
            hits += 1
            continue
        events.append(make_event("vcache", example, len(events)))
        cache.write_back_verified_feedback(
            example.query,
            example.answer,
            id_set=example.class_id,
        )
    summary = {
        "hits": hits,
        "misses": len(events),
        "hit_rate": hits / len(test),
        "cache_size": cache.size,
    }
    cache.close()
    del cache
    gc.collect()
    return summary, events


_thread_local = threading.local()


def judge_event(
    event: UpdateEvent,
    *,
    model: str,
    api_key: str,
    base_url: str,
    retries: int,
) -> dict[str, Any]:
    from openai import OpenAI

    client = getattr(_thread_local, "deepseek_client", None)
    if client is None:
        client = OpenAI(api_key=api_key, base_url=base_url)
        _thread_local.deepseek_client = client
    prompt = JUDGE_TEMPLATE.format(query=event.query, answer=event.answer)
    error = ""
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=3,
                extra_body={"thinking": {"type": "disabled"}},
            )
            text = (response.choices[0].message.content or "").strip()
            usage = usage_dict(response.usage)
            return {
                "event_index": event.event_index,
                "system": event.system,
                "row_id": event.row_id,
                "class_id": event.class_id,
                "decision": text,
                "approved": text.upper().startswith("YES"),
                **usage,
            }
        except Exception as exc:  # noqa: BLE001 - persist API failure for audit
            error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < retries:
                time.sleep(2**attempt)
    return {
        "event_index": event.event_index,
        "system": event.system,
        "row_id": event.row_id,
        "class_id": event.class_id,
        "error": error,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def run_shadow_judges(
    args: argparse.Namespace,
    events_by_system: dict[str, list[UpdateEvent]],
    *,
    api_key: str,
    base_url: str,
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for system, events in events_by_system.items():
        rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.judge_workers) as executor:
            futures = [
                executor.submit(
                    judge_event,
                    event,
                    model=args.model,
                    api_key=api_key,
                    base_url=base_url,
                    retries=args.judge_retries,
                )
                for event in events
            ]
            for future in as_completed(futures):
                rows.append(future.result())
        rows.sort(key=lambda row: row["event_index"])
        write_jsonl(out_dir / f"{system}_admission_judge.jsonl", rows)
        valid = [row for row in rows if "error" not in row]
        prompt_tokens = sum(row["prompt_tokens"] for row in valid)
        completion_tokens = sum(row["completion_tokens"] for row in valid)
        cache_hit_tokens = sum(row["prompt_cache_hit_tokens"] for row in valid)
        cache_miss_tokens = sum(row["prompt_cache_miss_tokens"] for row in valid)
        total_tokens = prompt_tokens + completion_tokens
        output[system] = {
            "calls_attempted": len(events),
            "calls_succeeded": len(valid),
            "calls_failed": len(rows) - len(valid),
            "approved": sum(bool(row["approved"]) for row in valid),
            "rejected": sum(not bool(row["approved"]) for row in valid),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "prompt_cache_hit_tokens": cache_hit_tokens,
            "prompt_cache_miss_tokens": cache_miss_tokens,
            "tokens_per_update_mean": total_tokens / len(valid) if valid else 0.0,
            "tokens_per_update_p50": statistics.median(
                row["total_tokens"] for row in valid
            ) if valid else 0.0,
            "tokens_per_update_p95": sorted(
                row["total_tokens"] for row in valid
            )[int(0.95 * (len(valid) - 1))] if valid else 0.0,
            "estimated_cost_usd": (
                cache_hit_tokens / 1_000_000 * DEEPSEEK_INPUT_CACHE_HIT_PER_M
                + cache_miss_tokens / 1_000_000 * DEEPSEEK_INPUT_CACHE_MISS_PER_M
                + completion_tokens / 1_000_000 * DEEPSEEK_OUTPUT_PER_M
            ),
            "estimated_cost_usd_cold_cache": (
                prompt_tokens / 1_000_000 * DEEPSEEK_INPUT_CACHE_MISS_PER_M
                + completion_tokens / 1_000_000 * DEEPSEEK_OUTPUT_PER_M
            ),
        }
    return output


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("OPENAI_BASE_URL", "")
    if not api_key or not base_url:
        raise SystemExit("OPENAI_API_KEY and OPENAI_BASE_URL must be set")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    warmup, test = load_class_balanced_slice(args)
    print(f"slice: {len(warmup)} warmup, {len(test)} test, {args.classes} classes")

    baseline: dict[str, dict[str, Any]] = {}
    events_by_system: dict[str, list[UpdateEvent]] = {}

    print("running Krites")
    baseline["krites"], events_by_system["krites"] = run_krites(
        args, warmup, test, api_key, base_url
    )
    print("running GenCache")
    baseline["gencache"], events_by_system["gencache"] = run_gencache(
        args, warmup, test, api_key, base_url
    )
    print("running vCache")
    baseline["vcache"], events_by_system["vcache"] = run_vcache(args, warmup, test)

    for system, events in events_by_system.items():
        write_jsonl(out_dir / f"{system}_update_events.jsonl", [asdict(event) for event in events])

    admission: dict[str, dict[str, Any]] = {}
    if not args.skip_admission_judge:
        print("running added admission judges")
        admission = run_shadow_judges(
            args,
            events_by_system,
            api_key=api_key,
            base_url=base_url,
            out_dir=out_dir,
        )

    summary = {
        "experiment": "cache_update_admission_judge_lmarena_pilot",
        "dataset": str(Path(args.parquet)),
        "response_column": args.response_col,
        "model": args.model,
        "thinking": {"type": "disabled"},
        "reasoning_effort": None,
        "embedding_model": args.bge_model,
        "embedding_source": "local_huggingface_cache",
        "judge_mode": "shadow",
        "judge_prompt": {
            "system": JUDGE_SYSTEM,
            "user_template": JUDGE_TEMPLATE,
        },
        "sample": {
            "seed": args.seed,
            "classes": args.classes,
            "warmup_per_class": args.warmup_per_class,
            "test_per_class": args.test_per_class,
            "warmup_rows": len(warmup),
            "test_rows": len(test),
        },
        "config": {
            "capacity": args.capacity,
            "threshold": args.threshold,
            "gencache_prompt_similarity": args.gencache_prompt_sim,
            "gencache_output_similarity": args.gencache_output_sim,
            "gencache_min_examples": args.gencache_min_examples,
            "gencache_max_reflections": args.gencache_max_reflections,
            "vcache_delta": args.vcache_delta,
        },
        "baseline": baseline,
        "added_admission_judge": admission,
        "pricing_usd_per_million_tokens": {
            "input_cache_hit": DEEPSEEK_INPUT_CACHE_HIT_PER_M,
            "input_cache_miss": DEEPSEEK_INPUT_CACHE_MISS_PER_M,
            "output": DEEPSEEK_OUTPUT_PER_M,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
