"""Evaluate AttrSC on vCache's SemBenchmarkLmArena parquet file.

The protocol uses a fixed, class-balanced warm cache: one or more prompts per
selected semantic class are inserted, then held fixed while later variants are
queried. A hit is correct only when the selected cache entry has the query's
``ID_Set``. Lookup embeddings default to the local Ollama Qwen model; bundled
parquet embeddings are available as a secondary source. No external API is
called, and fixed-cache misses do not invoke the configured miss-path LLM.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from ..cache.attrsc import AttrSC, LookupState
from ..decompose.rule_based import RuleBasedDecomposer
from ..decompose.schema import HARD_GATE_ATTR_TYPES
from ..pipeline import build_cache_entry


@dataclass(frozen=True)
class Example:
    row_index: int
    row_id: int
    class_id: int
    query: str
    embedding: np.ndarray


def _parse_embedding(raw: object) -> np.ndarray:
    if isinstance(raw, str):
        vector = np.fromstring(raw.strip().strip("[]"), sep=",", dtype=np.float32)
    else:
        vector = np.asarray(raw, dtype=np.float32)
    if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError("invalid benchmark embedding")
    return vector / (np.linalg.norm(vector) + 1e-9)


def load_slice(
    parquet: Path,
    *,
    embedding_column: str,
    embedding_source: str,
    embedding_model: str,
    ollama_url: str,
    embedding_batch_size: int,
    classes: int,
    warmup_per_class: int,
    test_per_class: int,
    seed: int,
) -> tuple[list[Example], list[Example], dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError("LM Arena evaluation requires pyarrow") from exc

    parquet_columns = ["id", "prompt", "ID_Set"]
    if embedding_source == "parquet":
        parquet_columns.append(embedding_column)
    columns = pq.read_table(parquet, columns=parquet_columns).to_pydict()
    needed = warmup_per_class + test_per_class
    grouped_indices: dict[int, list[int]] = defaultdict(list)
    for index, (query, class_id) in enumerate(zip(columns["prompt"], columns["ID_Set"])):
        if query and len(grouped_indices[int(class_id)]) < needed:
            grouped_indices[int(class_id)].append(index)

    eligible = sorted(cid for cid, rows in grouped_indices.items() if len(rows) >= needed)
    if classes <= 0:
        selected = eligible
    else:
        if len(eligible) < classes:
            raise ValueError(f"requested {classes} eligible classes; only {len(eligible)} available")
        selected = sorted(random.Random(seed).sample(eligible, classes))

    warmup_indices: list[int] = []
    test_indices: list[int] = []
    for class_id in selected:
        indices = grouped_indices[class_id]
        warmup_indices.extend(indices[:warmup_per_class])
        test_indices.extend(indices[warmup_per_class:needed])
    warmup_indices.sort()
    test_indices.sort()

    embedding_started = time.perf_counter()
    selected_indices = warmup_indices + test_indices
    if embedding_source == "ollama":
        from ..encoders.ollama_embedder import OllamaEmbedder

        base_url = ollama_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url += "/v1"
        embedder = OllamaEmbedder(
            model=embedding_model,
            base_url=base_url,
            batch_size=embedding_batch_size,
            timeout=600.0,
        )
        vectors = embedder.encode([str(columns["prompt"][i]) for i in selected_indices])
        embedding_by_index = dict(zip(selected_indices, vectors))
    elif embedding_source == "parquet":
        embedding_by_index = {
            i: _parse_embedding(columns[embedding_column][i]) for i in selected_indices
        }
    else:  # pragma: no cover - argparse prevents this
        raise ValueError(f"unknown embedding source: {embedding_source}")
    embedding_seconds = time.perf_counter() - embedding_started

    def make(index: int) -> Example:
        return Example(
            row_index=index,
            row_id=int(columns["id"][index]),
            class_id=int(columns["ID_Set"][index]),
            query=str(columns["prompt"][index]),
            embedding=np.asarray(embedding_by_index[index], dtype=np.float32),
        )

    warmup = [make(i) for i in warmup_indices]
    test = [make(i) for i in test_indices]
    return warmup, test, {
        "rows": len(columns["id"]),
        "total_classes": len(grouped_indices),
        "eligible_classes": len(eligible),
        "selected_classes": len(selected),
        "embedding_source": embedding_source,
        "embedding_model": (
            embedding_model if embedding_source == "ollama" else embedding_column
        ),
        "embedding_dimension": int(warmup[0].embedding.size) if warmup else 0,
        "embedding_seconds": embedding_seconds,
    }


def _metrics(hits: int, correct: int, total: int) -> dict[str, float | int]:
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


def evaluate(
    warmup: list[Example],
    test: list[Example],
    *,
    threshold: float,
    missing_attribute_policy: str = "compatible",
    gate_profile: str = "typed",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    decomposer = RuleBasedDecomposer()
    cache = AttrSC(
        max_capacity=max(len(warmup), 1),
        missing_attribute_policy=missing_attribute_policy,
        gate_profile=gate_profile,
    )
    entry_classes: dict[str, int] = {}
    warm_matrix: list[np.ndarray] = []
    warm_classes: list[int] = []

    started = time.perf_counter()
    for example in warmup:
        decomp = decomposer(example.query)
        entry = build_cache_entry(
            example.query,
            decomp,
            answer=str(example.class_id),
            query_emb=example.embedding,
        )
        cache.insert(entry)
        entry_classes[entry.entry_id] = example.class_id
        warm_matrix.append(example.embedding)
        warm_classes.append(example.class_id)
    warmup_seconds = time.perf_counter() - started

    matrix = np.stack(warm_matrix)
    class_vector = np.asarray(warm_classes, dtype=np.int64)
    typed_hits = typed_correct = baseline_hits = baseline_correct = 0
    candidate_counts: list[int] = []
    active_type_counts: Counter[str] = Counter()
    events: list[dict[str, Any]] = []

    started = time.perf_counter()
    for example in test:
        decomp = decomposer(example.query)
        active = sorted({
            g.type.value for g in decomp.sub_goals if g.type in HARD_GATE_ATTR_TYPES
        })
        active_type_counts.update(active or ["untyped"])

        similarities = matrix @ example.embedding
        baseline_index = int(np.argmax(similarities))
        baseline_score = float(similarities[baseline_index])
        baseline_class = int(class_vector[baseline_index])
        baseline_hit = baseline_score >= threshold
        baseline_is_correct = baseline_hit and baseline_class == example.class_id
        baseline_hits += int(baseline_hit)
        baseline_correct += int(baseline_is_correct)

        result = cache.lookup_two_tier(
            decomp.sub_goals,
            example.embedding,
            cosine_threshold=threshold,
            test_content_tokens=decomp.content_tokens,
        )
        candidate_counts.append(int(result.debug.get("tier1_candidates", 0)))
        typed_hit = result.state == LookupState.ALL and bool(result.chosen_entries)
        typed_class = (
            entry_classes[result.chosen_entries[0].entry_id] if typed_hit else None
        )
        typed_is_correct = typed_hit and typed_class == example.class_id
        typed_hits += int(typed_hit)
        typed_correct += int(typed_is_correct)

        if (baseline_hit and not baseline_is_correct) or (typed_hit and not typed_is_correct):
            events.append({
                "row_id": example.row_id,
                "class_id": example.class_id,
                "query": example.query,
                "active_types": active,
                "baseline": {
                    "hit": baseline_hit,
                    "selected_class": baseline_class,
                    "score": baseline_score,
                },
                "attrsc": {
                    "hit": typed_hit,
                    "selected_class": typed_class,
                    "score": result.debug.get("score"),
                    "tier1_candidates": result.debug.get("tier1_candidates", 0),
                },
            })
    test_seconds = time.perf_counter() - started

    counts = np.asarray(candidate_counts, dtype=np.float64)
    summary = {
        "attrsc": _metrics(typed_hits, typed_correct, len(test)),
        "cosine_only": _metrics(baseline_hits, baseline_correct, len(test)),
        "tier1": {
            "attribute_types": sorted(t.value for t in HARD_GATE_ATTR_TYPES),
            "active_query_type_counts": dict(sorted(active_type_counts.items())),
            "candidate_count_mean": float(counts.mean()) if counts.size else 0.0,
            "candidate_count_p50": float(np.median(counts)) if counts.size else 0.0,
            "candidate_count_p95": float(np.quantile(counts, 0.95)) if counts.size else 0.0,
            "candidate_reduction_mean": (
                1.0 - float(counts.mean()) / len(warmup) if counts.size and warmup else 0.0
            ),
        },
        "timing_seconds": {
            "warmup": warmup_seconds,
            "test": test_seconds,
            "queries_per_second": len(test) / test_seconds if test_seconds else 0.0,
        },
    }
    return summary, events


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path("data/vCache_SemBenchmarkLmArena/train.parquet"),
    )
    parser.add_argument("--embedding-source", choices=("ollama", "parquet"), default="ollama")
    parser.add_argument("--embedding-model", default="qwen3-embedding:8b")
    parser.add_argument("--embedding-column", default="emb_text-embedding-3-small")
    parser.add_argument(
        "--ollama-url",
        default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
    )
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--generation-model", default="qwen3.5:9b")
    parser.add_argument(
        "--classes", type=int, default=250, help="0 selects all eligible classes"
    )
    parser.add_argument("--warmup-per-class", type=int, default=1)
    parser.add_argument("--test-per-class", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument(
        "--missing-attribute-policy",
        choices=("compatible", "strict"),
        default="compatible",
    )
    parser.add_argument("--gate-profile", choices=("typed", "extended"), default="typed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out", type=Path, default=Path("results/attrsc_lmarena/summary.json")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_started = time.perf_counter()
    warmup, test, dataset = load_slice(
        args.parquet,
        embedding_column=args.embedding_column,
        embedding_source=args.embedding_source,
        embedding_model=args.embedding_model,
        ollama_url=args.ollama_url,
        embedding_batch_size=args.embedding_batch_size,
        classes=args.classes,
        warmup_per_class=args.warmup_per_class,
        test_per_class=args.test_per_class,
        seed=args.seed,
    )
    load_seconds = time.perf_counter() - load_started
    summary, events = evaluate(
        warmup,
        test,
        threshold=args.threshold,
        missing_attribute_policy=args.missing_attribute_policy,
        gate_profile=args.gate_profile,
    )
    report = {
        "benchmark": "vCache_SemBenchmarkLmArena",
        "protocol": "fixed class-balanced warm cache",
        "dataset": dataset,
        "config": {
            "parquet": str(args.parquet),
            "embedding_column": args.embedding_column,
            "embedding_source": args.embedding_source,
            "embedding_model": args.embedding_model,
            "generation_model": args.generation_model,
            "classes": dataset["selected_classes"],
            "warmup_per_class": args.warmup_per_class,
            "test_per_class": args.test_per_class,
            "threshold": args.threshold,
            "missing_attribute_policy": args.missing_attribute_policy,
            "gate_profile": args.gate_profile,
            "seed": args.seed,
        },
        "warmup_queries": len(warmup),
        "test_queries": len(test),
        "load_seconds": load_seconds,
        "primary_models": {
            "embedding": {
                "source": (
                    "local_ollama" if args.embedding_source == "ollama" else "parquet"
                ),
                "model": (
                    args.embedding_model
                    if args.embedding_source == "ollama"
                    else args.embedding_column
                ),
                "used_for_lookup": True,
            },
            "llm": {
                "source": "local_ollama",
                "model": args.generation_model,
                "role": "miss_path_generation",
                "calls": 0,
                "note": "Fixed-cache class-label evaluation measures lookup only; misses are not generated.",
            },
        },
        **summary,
        "false_hit_examples": events[:20],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
