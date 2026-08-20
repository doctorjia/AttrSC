#!/usr/bin/env python
"""Prepare and run semantic-cache baselines on SemBenchmarkLmArena.

The shared preparation phase embeds every selected query and warmup answer once
with local Ollama ``qwen3-embedding:8b``. Baseline workers then load immutable
vectors, allowing fixed-cache experiments as well as an explicit native online
feedback protocol for verified vCache.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Iterable

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from attrsc.llm.base import LLMResponse


BASELINES = ("cortex", "gencache", "krites", "vcache", "gptcache")


class PrecomputedEncoder:
    """SentenceTransformer-shaped exact-text encoder over shared Qwen vectors."""

    def __init__(self, texts: list[str], vectors: np.ndarray) -> None:
        self._vectors = {
            text: np.asarray(vector, dtype=np.float32)
            for text, vector in zip(texts, vectors)
        }
        self._dim = int(vectors.shape[1])

    @property
    def dim(self) -> int:
        return self._dim

    def encode(
        self,
        texts: str | Iterable[str],
        show_progress_bar: bool = False,
        **_: Any,
    ) -> np.ndarray:
        del show_progress_bar
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        try:
            matrix = np.stack([self._vectors[text] for text in items])
        except KeyError as exc:
            raise KeyError(f"text was not included in shared Qwen embeddings: {exc}") from exc
        return matrix[0] if single else matrix


class CountingOllamaLLM:
    """AttrSC-compatible local Qwen adapter with aggregate usage accounting."""

    def __init__(self, *, base_url: str, model: str, max_new_tokens: int) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_new_tokens = max_new_tokens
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
            "keep_alive": "20m",
            "options": {
                "temperature": float(kwargs.get("temperature", 0.0)),
                "num_predict": int(kwargs.get("max_new_tokens", self.max_new_tokens)),
                "seed": 42,
            },
        }
        if json_mode:
            request["format"] = "json"
        started = time.perf_counter()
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


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def prepare(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq

    out = args.shared_dir
    out.mkdir(parents=True, exist_ok=True)
    columns = pq.read_table(
        args.parquet,
        columns=["id", "prompt", "ID_Set", args.response_column],
    ).to_pydict()
    needed = args.warmup_per_class + args.test_per_class
    grouped: dict[int, list[int]] = defaultdict(list)
    for index, (query, class_id, answer) in enumerate(zip(
        columns["prompt"], columns["ID_Set"], columns[args.response_column]
    )):
        if query and answer and len(grouped[int(class_id)]) < needed:
            grouped[int(class_id)].append(index)
    eligible = sorted(cid for cid, indices in grouped.items() if len(indices) >= needed)
    if len(eligible) < args.classes:
        raise ValueError(f"requested {args.classes} classes; only {len(eligible)} eligible")
    selection: dict[str, Any] = {"mode": "seeded_sample"}
    if args.selected_classes_from is None:
        selected = sorted(random.Random(args.seed).sample(eligible, args.classes))
    else:
        source = args.selected_classes_from
        if source.is_dir():
            source = source / "rows.jsonl"
        preferred = sorted({
            int(json.loads(line)["class_id"])
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip()
        })
        if len(preferred) != args.classes:
            raise ValueError(
                f"selected-class source contains {len(preferred)} classes; "
                f"expected {args.classes}"
            )
        eligible_set = set(eligible)
        retained = [class_id for class_id in preferred if class_id in eligible_set]
        ineligible = [class_id for class_id in preferred if class_id not in eligible_set]
        if ineligible and not args.replace_ineligible_selected_classes:
            raise ValueError(
                f"{len(ineligible)} selected classes lack {needed} usable rows: {ineligible}"
            )
        replacement_pool = [class_id for class_id in eligible if class_id not in preferred]
        replacements = sorted(random.Random(args.seed).sample(replacement_pool, len(ineligible)))
        selected = sorted(retained + replacements)
        selection = {
            "mode": "preserve_prior_selection",
            "source": str(source),
            "preferred_classes": len(preferred),
            "retained_classes": len(retained),
            "replaced_classes": len(ineligible),
            "ineligible_class_ids": ineligible,
            "replacement_class_ids": replacements,
        }

    rows: list[dict[str, Any]] = []
    for class_id in selected:
        indices = grouped[class_id]
        for offset, index in enumerate(indices):
            rows.append({
                "row_index": index,
                "row_id": int(columns["id"][index]),
                "class_id": class_id,
                "query": str(columns["prompt"][index]),
                "answer": str(columns[args.response_column][index]),
                "split": "warmup" if offset < args.warmup_per_class else "test",
            })
    rows.sort(key=lambda row: row["row_index"])

    texts = list(dict.fromkeys(
        [row["query"] for row in rows]
        + [row["answer"] for row in rows if row["split"] == "warmup"]
    ))
    from attrsc.encoders.ollama_embedder import OllamaEmbedder

    base_url = args.ollama_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url += "/v1"
    embedder = OllamaEmbedder(
        model=args.embedding_model,
        base_url=base_url,
        batch_size=args.embedding_batch_size,
        timeout=900.0,
    )
    started = time.perf_counter()
    vectors = np.asarray(embedder.encode(texts), dtype=np.float32)
    embedding_seconds = time.perf_counter() - started

    _write_jsonl(out / "rows.jsonl", rows)
    _write_json(out / "texts.json", texts)
    np.save(out / "vectors.npy", vectors, allow_pickle=False)
    _write_json(out / "manifest.json", {
        "dataset": str(args.parquet),
        "dataset_rows": len(columns["id"]),
        "total_classes": len(grouped),
        "eligible_classes": len(eligible),
        "selected_classes": len(selected),
        "selected_class_ids": selected,
        "class_selection": selection,
        "warmup_queries": sum(row["split"] == "warmup" for row in rows),
        "test_queries": sum(row["split"] == "test" for row in rows),
        "seed": args.seed,
        "warmup_per_class": args.warmup_per_class,
        "test_per_class": args.test_per_class,
        "threshold": args.threshold,
        "capacity": args.classes * args.warmup_per_class,
        "response_column": args.response_column,
        "embedding": {
            "source": "local_ollama",
            "model": args.embedding_model,
            "dimension": int(vectors.shape[1]),
            "unique_texts": len(texts),
            "seconds": embedding_seconds,
        },
        "primary_llm": {
            "source": "local_ollama",
            "model": args.generation_model,
        },
    })
    print(f"prepared {len(rows)} rows and {len(texts)} unique texts in {embedding_seconds:.2f}s")


def _load_shared(shared_dir: Path) -> tuple[list[dict[str, Any]], PrecomputedEncoder, dict]:
    rows = [json.loads(line) for line in (shared_dir / "rows.jsonl").read_text().splitlines()]
    texts = json.loads((shared_dir / "texts.json").read_text())
    vectors = np.load(shared_dir / "vectors.npy", allow_pickle=False)
    manifest = json.loads((shared_dir / "manifest.json").read_text())
    return rows, PrecomputedEncoder(texts, vectors), manifest


def _metrics(hits: int, correct: int, total: int) -> dict[str, Any]:
    incorrect = hits - correct
    return {
        "queries": total,
        "hits": hits,
        "misses": total - hits,
        "correct_hits": correct,
        "incorrect_hits": incorrect,
        "hit_rate": hits / total if total else 0.0,
        "hit_precision": correct / hits if hits else 0.0,
        "correct_hit_rate": correct / total if total else 0.0,
        "false_hit_rate": incorrect / total if total else 0.0,
    }


def _build_baseline(
    name: str,
    *,
    capacity: int,
    threshold: float,
    encoder: PrecomputedEncoder,
    llm: CountingOllamaLLM,
    gencache_min_examples: int = 4,
    gencache_max_reflections: int = 1,
    gencache_upstream_guard_semantics: bool = False,
) -> Any:
    if name == "cortex":
        from baseline.cortex import CortexWrapper
        return CortexWrapper(
            capacity=capacity,
            sim_threshold=threshold,
            sentence_model=encoder,
            judge_llm=llm,
        )
    if name == "gencache":
        from baseline.gencache import GenCacheWrapper
        return GenCacheWrapper(
            capacity=capacity,
            prompt_sim=threshold,
            output_sim=0.75,
            sentence_model=encoder,
            codegen_llm=llm,
            valid_llm=llm,
            min_examples=gencache_min_examples,
            validation_threshold=0.5,
            max_reflections=gencache_max_reflections,
            upstream_guard_semantics=gencache_upstream_guard_semantics,
        )
    if name == "krites":
        from baseline.krites import KritesWrapper
        return KritesWrapper(
            capacity=capacity,
            threshold=threshold,
            sigma_min=0.0,
            sentence_model=encoder,
        )
    if name == "vcache":
        from baseline.vcache import VCacheWrapper
        cache = VCacheWrapper(
            capacity=capacity,
            policy="verified",
            delta=0.02,
            threshold=threshold,
            comparison="benchmark",
            model_name="precomputed:qwen3-embedding:8b",
        )
        cache._text_enc = encoder
        return cache
    if name == "gptcache":
        from baseline.cache.semantic import SemanticCache
        return SemanticCache(capacity=capacity, threshold=threshold)
    raise ValueError(name)


def run_baseline(args: argparse.Namespace) -> None:
    if args.vcache_online_feedback and args.baseline != "vcache":
        raise ValueError("--vcache-online-feedback is valid only for the vcache baseline")
    rows, encoder, manifest = _load_shared(args.shared_dir)
    warmup = [row for row in rows if row["split"] == "warmup"]
    test = [row for row in rows if row["split"] == "test"]
    threshold = float(manifest["threshold"])
    capacity = int(manifest["capacity"])
    if args.max_new_tokens is None:
        max_new_tokens = 3 if args.baseline == "cortex" else 1024
    else:
        max_new_tokens = args.max_new_tokens
    llm = CountingOllamaLLM(
        base_url=args.ollama_url,
        model=args.generation_model,
        max_new_tokens=max_new_tokens,
    )
    cache = _build_baseline(
        args.baseline,
        capacity=capacity,
        threshold=threshold,
        encoder=encoder,
        llm=llm,
        gencache_min_examples=args.gencache_min_examples,
        gencache_max_reflections=args.gencache_max_reflections,
        gencache_upstream_guard_semantics=args.gencache_upstream_guard_semantics,
    )
    query_class = {row["query"]: row["class_id"] for row in warmup}
    answer_classes: dict[str, set[int]] = defaultdict(set)
    for row in warmup:
        answer_classes[row["answer"]].add(row["class_id"])

    started = time.perf_counter()
    for row in warmup:
        if args.baseline == "krites":
            cache.insert_static(row["query"], row["answer"])
        elif args.baseline == "vcache":
            cache.force_insert(row["query"], row["answer"], id_set=row["class_id"])
        elif args.baseline == "gptcache":
            cache.insert(row["query"], encoder.encode(row["query"]), row["answer"])
        else:
            cache.insert(row["query"], row["answer"])
    warmup_seconds = time.perf_counter() - started

    hits = correct = 0
    latencies: list[float] = []
    false_examples: list[dict[str, Any]] = []
    online_trace: list[dict[str, Any]] = []
    class_query_counts: dict[int, int] = defaultdict(int)
    ordinal_stats: dict[int, dict[str, int]] = defaultdict(
        lambda: {
            "queries": 0,
            "hits": 0,
            "correct_hits": 0,
            "explorations": 0,
            "cold_start_explorations": 0,
            "post_cold_start_explorations": 0,
        }
    )
    cold_start_explorations = 0
    post_cold_start_explorations = 0
    no_neighbor_explorations = 0
    started = time.perf_counter()
    for row in test:
        lookup_started = time.perf_counter()
        answer = ""
        score: float | None = None
        selected_class: int | None = None
        if args.baseline == "cortex":
            result = cache.lookup(row["query"])
            if result is not None and result[0]:
                answer, score, _ = result
        elif args.baseline == "gencache":
            result = cache.lookup(row["query"])
            if result is not None:
                answer, score = result
                cluster_id, entries = cache._db.get_db(row["query"])
                if cluster_id is not None and entries:
                    query_emb = encoder.encode(row["query"])
                    nearest = max(
                        entries,
                        key=lambda query: float(np.dot(query_emb, encoder.encode(query))),
                    )
                    selected_class = query_class.get(nearest)
        elif args.baseline == "krites":
            result = cache.lookup(row["query"])
            if result.hit:
                answer, score = result.answer, result.sim
        elif args.baseline == "vcache":
            selected_class_before: int | None = None
            observations_before = 0
            cache._emb_engine.set_next_embedding(cache._encode(row["query"]))
            policy = cache._vcache.vcache_policy
            knn = policy.cache.get_knn(prompt=row["query"], k=1)
            if knn:
                score_before, embedding_id = knn[0]
                try:
                    metadata_before = policy.cache.get_metadata(embedding_id=embedding_id)
                    selected_class_before = int(metadata_before.id_set)
                    observations_before = len(metadata_before.observations)
                    score = float(score_before)
                except (KeyError, TypeError, ValueError):
                    pass

            result = cache.lookup_verified_readonly(row["query"])
            if result is not None:
                answer, score = result
                selected_class = selected_class_before
                action = "EXPLOIT"
                exploration_phase = None
            elif args.vcache_online_feedback:
                action = "EXPLORE"
                if not knn:
                    exploration_phase = "no_neighbor"
                    no_neighbor_explorations += 1
                elif observations_before < 6:
                    exploration_phase = "cold_start"
                    cold_start_explorations += 1
                else:
                    exploration_phase = "post_cold_start"
                    post_cold_start_explorations += 1
                generated = llm.generate(row["query"], temperature=0.0)
                cache.write_back_verified_feedback(
                    row["query"],
                    generated.text,
                    id_set=row["class_id"],
                )
            else:
                action = "MISS"
                exploration_phase = None
        else:
            answer = cache.lookup(row["query"], encoder.encode(row["query"])) or ""
        latencies.append(time.perf_counter() - lookup_started)

        hit = bool(answer)
        if hit and selected_class is None:
            classes = answer_classes.get(answer, set())
            selected_class = next(iter(classes)) if len(classes) == 1 else None
        is_correct = hit and selected_class == row["class_id"]
        hits += int(hit)
        correct += int(is_correct)
        if args.baseline == "vcache" and args.vcache_online_feedback:
            class_query_counts[row["class_id"]] += 1
            ordinal = class_query_counts[row["class_id"]]
            per_ordinal = ordinal_stats[ordinal]
            per_ordinal["queries"] += 1
            per_ordinal["hits"] += int(hit)
            per_ordinal["correct_hits"] += int(is_correct)
            per_ordinal["explorations"] += int(action == "EXPLORE")
            per_ordinal["cold_start_explorations"] += int(
                exploration_phase == "cold_start"
            )
            per_ordinal["post_cold_start_explorations"] += int(
                exploration_phase == "post_cold_start"
            )
            online_trace.append({
                "row_id": row["row_id"],
                "class_id": row["class_id"],
                "query_ordinal_within_class": ordinal,
                "action": action,
                "exploration_phase": exploration_phase,
                "nearest_class_id": selected_class_before,
                "nearest_similarity": score,
                "nearest_observations_before": observations_before,
                "correct_hit": bool(is_correct),
            })
        if hit and not is_correct and len(false_examples) < 20:
            false_examples.append({
                "row_id": row["row_id"],
                "class_id": row["class_id"],
                "selected_class": selected_class,
                "score": score,
                "query": row["query"],
            })
    test_seconds = time.perf_counter() - started

    latencies_sorted = sorted(latencies)
    p95_index = int(0.95 * (len(latencies_sorted) - 1)) if latencies_sorted else 0
    protocol = (
        "native verified-vCache online feedback; Qwen generation on exploration"
        if args.baseline == "vcache" and args.vcache_online_feedback
        else "fixed class-balanced warm cache; no test-time write-back"
    )
    result = {
        "benchmark": "vCache_SemBenchmarkLmArena",
        "protocol": protocol,
        "baseline": args.baseline,
        "shared_manifest": manifest,
        "settings": {
            "threshold": threshold,
            "capacity": capacity,
            "seed": manifest["seed"],
            "selected_classes": manifest["selected_classes"],
            "warmup_per_class": manifest["warmup_per_class"],
            "test_per_class": manifest["test_per_class"],
            "embedding_model": manifest["embedding"]["model"],
            "generation_model": args.generation_model,
            "max_new_tokens": max_new_tokens,
        },
        "metrics": _metrics(hits, correct, len(test)),
        "timing_seconds": {
            "warmup": warmup_seconds,
            "test": test_seconds,
            "queries_per_second": len(test) / test_seconds if test_seconds else 0.0,
            "lookup_latency_mean": statistics.mean(latencies) if latencies else 0.0,
            "lookup_latency_p50": statistics.median(latencies) if latencies else 0.0,
            "lookup_latency_p95": latencies_sorted[p95_index] if latencies else 0.0,
        },
        "internal_llm": llm.summary(),
        "false_hit_examples": false_examples,
    }
    if args.baseline == "gencache":
        cluster_sizes = [len(entries) for entries in cache._db.clusters.values()]
        result["native_diagnostics"] = {
            "min_examples": args.gencache_min_examples,
            "max_reflections": args.gencache_max_reflections,
            "guard_semantics": (
                "upstream_bool_stdout"
                if args.gencache_upstream_guard_semantics
                else "strict_explicit_true"
            ),
            "clusters": cache._db.n_clusters,
            "max_cluster_size": max(cluster_sizes, default=0),
            "synthesis_eligible_clusters": sum(
                size >= args.gencache_min_examples for size in cluster_sizes
            ),
            "cluster_size_distribution": {
                str(size): cluster_sizes.count(size) for size in sorted(set(cluster_sizes))
            },
            "programs": cache.n_programs,
            "codegen_calls": cache.codegen_calls,
            "validation_calls": cache.validation_calls,
            "program_executions": cache.program_executions,
            "program_execution_failures": cache.program_execution_failures,
        }
    elif args.baseline == "vcache":
        if args.vcache_online_feedback:
            total_explorations = len(test) - hits
            result["native_diagnostics"] = {
                "policy": "verified",
                "delta": 0.02,
                "feedback": "online benchmark ID_Set labels after real local-Qwen generation",
                "minimum_observations_to_exploit": 6,
                "initial_anchor_observations_per_entry": 2,
                "exploit_hits": hits,
                "explorations": total_explorations,
                "cold_start_explorations": cold_start_explorations,
                "post_cold_start_explorations": post_cold_start_explorations,
                "no_neighbor_explorations": no_neighbor_explorations,
                "cold_start_exploration_rate": (
                    cold_start_explorations / len(test) if test else 0.0
                ),
                "by_query_ordinal_within_class": {
                    str(ordinal): values
                    for ordinal, values in sorted(ordinal_stats.items())
                },
                "final_cache_size": cache.size,
            }
        else:
            result["native_diagnostics"] = {
                "policy": "verified",
                "delta": 0.02,
                "note": "Read-only fixed-cache evaluation supplies no online feedback.",
            }
    output = args.out_dir / args.baseline / "summary.json"
    _write_json(output, result)
    if online_trace:
        _write_jsonl(args.out_dir / args.baseline / "online_trace.jsonl", online_trace)
    if args.baseline == "vcache":
        cache.close()
    llm.close()
    print(json.dumps(result, indent=2, ensure_ascii=False))


def aggregate(args: argparse.Namespace) -> None:
    summaries: dict[str, Any] = {}
    missing: list[str] = []
    selected_baselines = args.baselines or list(BASELINES)
    for baseline in selected_baselines:
        path = args.out_dir / baseline / "summary.json"
        if path.exists():
            summaries[baseline] = json.loads(path.read_text())
        else:
            missing.append(baseline)
    _write_json(args.out_dir / "summary_all.json", {
        "baselines": summaries,
        "missing": missing,
        "parallel_execution": len(selected_baselines) > 1,
        "timing_caveat": (
            "Wall-clock and latency measurements include contention between parallel workers; "
            "workers may share one local qwen3.5:9b Ollama service."
        ),
    })
    print(f"aggregated {len(summaries)} baselines; missing={missing}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--shared-dir", type=Path, required=True)
    common.add_argument("--out-dir", type=Path, required=True)
    common.add_argument(
        "--ollama-url", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    )
    common.add_argument("--generation-model", default="qwen3.5:9b")

    prep = sub.add_parser("prepare", parents=[common])
    prep.add_argument(
        "--parquet", type=Path, default=Path("data/vCache_SemBenchmarkLmArena/train.parquet")
    )
    prep.add_argument("--response-column", default="response_gpt-4o-mini")
    prep.add_argument("--embedding-model", default="qwen3-embedding:8b")
    prep.add_argument("--embedding-batch-size", type=int, default=16)
    prep.add_argument("--classes", type=int, default=250)
    prep.add_argument("--warmup-per-class", type=int, default=1)
    prep.add_argument("--test-per-class", type=int, default=8)
    prep.add_argument("--threshold", type=float, default=0.85)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--selected-classes-from", type=Path)
    prep.add_argument("--replace-ineligible-selected-classes", action="store_true")
    prep.set_defaults(func=prepare)

    run = sub.add_parser("run", parents=[common])
    run.add_argument("--baseline", choices=BASELINES, required=True)
    run.add_argument("--max-new-tokens", type=int)
    run.add_argument("--gencache-min-examples", type=int, default=4)
    run.add_argument("--gencache-max-reflections", type=int, default=1)
    run.add_argument("--gencache-upstream-guard-semantics", action="store_true")
    run.add_argument("--vcache-online-feedback", action="store_true")
    run.set_defaults(func=run_baseline)

    agg = sub.add_parser("aggregate", parents=[common])
    agg.add_argument("--baselines", nargs="+", choices=BASELINES)
    agg.set_defaults(func=aggregate)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
