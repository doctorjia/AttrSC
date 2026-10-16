#!/usr/bin/env python3
"""Unified TP/FN/FP/TN evaluation for six caches on LM Arena query pairs.

The evaluator consumes the four tables produced by
``prepare_lmarena_hard_negative_evaluation.py``.  Its primary protocol is an
isolated pair episode: reset the cache, insert one endpoint and its canonical
answer, then query the other endpoint.  By default both directions are run.

Only unanimous, non-self rows from ``query_pair_consensus.parquet`` are scored.
Conflicting and self-pair evidence remains in the prepared data for audit and
never silently enters the confusion matrix.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Iterable, Iterator, Protocol

import httpx
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from attrsc.llm.base import LLMResponse


SYSTEMS = ("gencache", "cortex", "krites", "vcache", "gptcache", "attrsc")
DEFAULT_BENCHMARK = "vCache_LMArenaHardNegatives-query-pair-consensus"
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "vCache_LMArenaHardNegatives" / "evaluation"
DEFAULT_SHARED_DIR = REPO_ROOT / "results" / "lmarena_hard_negative_caches" / "shared"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "lmarena_hard_negative_caches"
DEFAULT_TOKENIZER_DIR = (
    REPO_ROOT
    / "cache"
    / "qwen3_5_tokenizer"
    / "models--Qwen--Qwen3.5-9B"
    / "snapshots"
    / "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
HIGH_LEVEL_METRIC_DEFINITIONS = {
    "net_saved_tokens": (
        "generation_avoided_tokens - judge_tokens - cache_construction_tokens"
    ),
    "net_tokens_saved_per_evaluated_query": (
        "net_saved_tokens / evaluated_query_events"
    ),
    "fpr": "fp / (fp + tn)",
}


@dataclass(frozen=True)
class QueryRecord:
    query_id: int
    prompt: str
    canonical_answer: str
    has_answer_ambiguity: bool


@dataclass(frozen=True)
class PairRecord:
    query_id_low: int
    query_id_high: int
    label: int
    evidence_pair_count: int


@dataclass(frozen=True)
class Trial:
    global_index: int
    pair_index: int
    direction: str
    warm_query_id: int
    test_query_id: int
    label: int
    evidence_pair_count: int

    @property
    def trial_id(self) -> str:
        return (
            f"{self.warm_query_id}:{self.test_query_id}:"
            f"{self.label}:{self.direction}"
        )


@dataclass(frozen=True)
class Decision:
    hit: bool
    score: float | None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class Confusion:
    tp: int = 0
    fn: int = 0
    fp: int = 0
    tn: int = 0

    def add(self, *, label: int, hit: bool) -> str:
        if label == 1 and hit:
            self.tp += 1
            return "tp"
        if label == 1:
            self.fn += 1
            return "fn"
        if hit:
            self.fp += 1
            return "fp"
        self.tn += 1
        return "tn"

    def merge(self, other: "Confusion") -> None:
        self.tp += other.tp
        self.fn += other.fn
        self.fp += other.fp
        self.tn += other.tn

    @property
    def total(self) -> int:
        return self.tp + self.fn + self.fp + self.tn

    def summary(self) -> dict[str, int | float]:
        positive = self.tp + self.fn
        negative = self.fp + self.tn
        predicted_hit = self.tp + self.fp
        predicted_miss = self.fn + self.tn
        tpr = self.tp / positive if positive else 0.0
        tnr = self.tn / negative if negative else 0.0
        return {
            "decisions": self.total,
            "tp": self.tp,
            "fn": self.fn,
            "fp": self.fp,
            "tn": self.tn,
            "positive_decisions": positive,
            "negative_decisions": negative,
            "hits": predicted_hit,
            "misses": predicted_miss,
            "hit_rate": predicted_hit / self.total if self.total else 0.0,
            "accuracy": (self.tp + self.tn) / self.total if self.total else 0.0,
            "precision": self.tp / predicted_hit if predicted_hit else 0.0,
            "recall_tpr": tpr,
            "specificity_tnr": tnr,
            "false_positive_rate": self.fp / negative if negative else 0.0,
            "false_negative_rate": self.fn / positive if positive else 0.0,
            "balanced_accuracy": (tpr + tnr) / 2 if positive and negative else 0.0,
        }


class PrecomputedEncoder:
    """SentenceTransformer-shaped exact-text encoder over shared vectors."""

    def __init__(self, texts: list[str], vectors: np.ndarray) -> None:
        if vectors.ndim != 2 or len(texts) != vectors.shape[0]:
            raise ValueError("shared texts and vectors have incompatible shapes")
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
            raise KeyError(f"text was not embedded during shared preparation: {exc}") from exc
        return matrix[0] if single else matrix


class CountingOllamaLLM:
    """Local deterministic Ollama chat adapter with usage accounting."""

    def __init__(self, *, base_url: str, model: str, max_new_tokens: int) -> None:
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3]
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


class PairSystem(Protocol):
    def decide(self, warm: QueryRecord, test: QueryRecord) -> Decision: ...

    def diagnostics(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


def _cosine(encoder: PrecomputedEncoder, left: str, right: str) -> float:
    left_vector = np.asarray(encoder.encode(left), dtype=np.float32)
    right_vector = np.asarray(encoder.encode(right), dtype=np.float32)
    left_vector /= np.linalg.norm(left_vector) + 1e-9
    right_vector /= np.linalg.norm(right_vector) + 1e-9
    return float(np.dot(left_vector, right_vector))


class GPTCachePairSystem:
    def __init__(self, *, encoder: PrecomputedEncoder, threshold: float) -> None:
        self.encoder = encoder
        self.threshold = threshold

    def decide(self, warm: QueryRecord, test: QueryRecord) -> Decision:
        from baseline.cache.semantic import SemanticCache

        cache = SemanticCache(capacity=1, threshold=self.threshold)
        cache.insert(warm.prompt, self.encoder.encode(warm.prompt), warm.canonical_answer)
        score = _cosine(self.encoder, warm.prompt, test.prompt)
        answer = cache.lookup(test.prompt, self.encoder.encode(test.prompt))
        return Decision(hit=answer is not None, score=score)

    def diagnostics(self) -> dict[str, Any]:
        return {"implementation": "baseline.cache.semantic.SemanticCache"}

    def close(self) -> None:
        return None


class CortexPairSystem:
    def __init__(
        self,
        *,
        encoder: PrecomputedEncoder,
        threshold: float,
        llm: Any,
    ) -> None:
        from baseline.cortex import CortexWrapper

        self.encoder = encoder
        self.cache = CortexWrapper(
            capacity=1,
            sim_threshold=threshold,
            sentence_model=encoder,
            judge_llm=llm,
        )
        self.stage1_passes = 0
        self.judge_accepts = 0
        self.judge_rejects = 0

    def decide(self, warm: QueryRecord, test: QueryRecord) -> Decision:
        self.cache.reset()
        self.cache.insert(warm.prompt, warm.canonical_answer)
        score = _cosine(self.encoder, warm.prompt, test.prompt)
        result = self.cache.lookup(test.prompt)
        if result is None:
            return Decision(False, score, {"stage": "cosine_reject"})
        self.stage1_passes += 1
        answer, returned_score, _ = result
        if answer:
            self.judge_accepts += 1
            return Decision(True, float(returned_score), {"stage": "judge_accept"})
        self.judge_rejects += 1
        return Decision(False, float(returned_score), {"stage": "judge_reject"})

    def diagnostics(self) -> dict[str, Any]:
        return {
            "stage1_passes": self.stage1_passes,
            "judge_accepts": self.judge_accepts,
            "judge_rejects": self.judge_rejects,
        }

    def close(self) -> None:
        return None


class KritesPairSystem:
    def __init__(
        self,
        *,
        encoder: PrecomputedEncoder,
        threshold: float,
        sigma_min: float,
        llm: Any,
    ) -> None:
        from baseline.krites import KritesWrapper

        self.cache = KritesWrapper(
            capacity=1,
            threshold=threshold,
            sigma_min=sigma_min,
            sentence_model=encoder,
        )
        self.llm = llm
        self.threshold_hits = 0
        self.grey_zone_verifications = 0
        self.judge_accepts = 0
        self.judge_rejects = 0
        self.below_sigma_misses = 0

    def decide(self, warm: QueryRecord, test: QueryRecord) -> Decision:
        self.cache.reset()
        self.cache.insert_static(warm.prompt, warm.canonical_answer)
        result = self.cache.lookup(test.prompt)
        if result.hit:
            self.threshold_hits += 1
            return Decision(
                hit=True,
                score=float(result.sim),
                details={"tier": result.tier, "stage": "threshold_hit"},
            )
        if not result.grey_zone or result.static_candidate is None:
            self.below_sigma_misses += 1
            return Decision(
                hit=False,
                score=float(result.sim),
                details={"tier": result.tier, "stage": "below_sigma_min"},
            )

        cached_q, cached_a = result.static_candidate
        accepted, _ = self.cache.verify_candidate(
            query=test.prompt,
            cached_q=cached_q,
            cached_a=cached_a,
            judge_llm=self.llm,
            promote=True,
        )
        self.grey_zone_verifications += 1
        self.judge_accepts += int(accepted)
        self.judge_rejects += int(not accepted)
        return Decision(
            hit=accepted,
            score=float(result.sim),
            details={
                "tier": "verified_grey_zone",
                "grey_zone": True,
                "stage": "judge_accept" if accepted else "judge_reject",
            },
        )

    def diagnostics(self) -> dict[str, Any]:
        return {
            "threshold": self.cache.threshold,
            "sigma_min": self.cache.sigma_min,
            "threshold_hits": self.threshold_hits,
            "grey_zone_verifications": self.grey_zone_verifications,
            "judge_accepts": self.judge_accepts,
            "judge_rejects": self.judge_rejects,
            "below_sigma_misses": self.below_sigma_misses,
            "note": (
                "Pair benchmark scores an accepted grey-zone verification as "
                "verified reuse; production Krites applies the promotion asynchronously."
            ),
        }

    def close(self) -> None:
        return None


class GenCachePairSystem:
    def __init__(
        self,
        *,
        encoder: PrecomputedEncoder,
        threshold: float,
        llm: Any,
        min_examples: int,
        max_reflections: int,
        upstream_guard_semantics: bool,
    ) -> None:
        from baseline.gencache import GenCacheWrapper

        self.min_examples = min_examples
        self.encoder = encoder
        self.cache = GenCacheWrapper(
            capacity=max(1, min_examples),
            prompt_sim=threshold,
            output_sim=0.75,
            sentence_model=encoder,
            codegen_llm=llm,
            valid_llm=llm,
            min_examples=min_examples,
            validation_threshold=0.5,
            max_reflections=max_reflections,
            upstream_guard_semantics=upstream_guard_semantics,
            embed_outputs=False,
        )
        self.programs_created = 0
        self.codegen_calls = 0
        self.validation_calls = 0

    def decide(self, warm: QueryRecord, test: QueryRecord) -> Decision:
        self.cache.reset()
        self.cache.insert(warm.prompt, warm.canonical_answer)
        result = self.cache.lookup(test.prompt)
        score = _cosine(self.encoder, warm.prompt, test.prompt)
        self.programs_created += self.cache.n_programs
        self.codegen_calls += self.cache.codegen_calls
        self.validation_calls += self.cache.validation_calls
        if result is None:
            return Decision(False, score, {"program_available": bool(self.cache.n_programs)})
        answer, score = result
        return Decision(True, float(score), {"program_available": True, "answer": bool(answer)})

    def diagnostics(self) -> dict[str, Any]:
        return {
            "min_examples": self.min_examples,
            "single_example_bootstrap": self.min_examples == 1,
            "programs_created_across_episodes": self.programs_created,
            "codegen_calls": self.codegen_calls,
            "validation_calls": self.validation_calls,
            "cold_start_note": (
                "With min_examples=1, each isolated episode stores a deterministic "
                "single-example bootstrap program behind GenCache's cluster guard."
            ),
        }

    def close(self) -> None:
        return None


class VCachePairSystem:
    def __init__(
        self,
        *,
        encoder: PrecomputedEncoder,
        threshold: float,
        policy: str,
        delta: float,
        minimum_observations_to_exploit: int,
    ) -> None:
        from baseline.vcache import VCacheWrapper

        self.policy = policy
        self.cache = VCacheWrapper(
            capacity=1,
            policy=policy,
            delta=delta,
            threshold=threshold,
            comparison="benchmark",
            model_name="precomputed:qwen3-embedding:8b",
            minimum_observations_to_exploit=minimum_observations_to_exploit,
        )
        self.minimum_observations_to_exploit = minimum_observations_to_exploit
        self.cache._text_enc = encoder
        self.neighbor_found = 0
        self.cold_start_misses = 0

    def decide(self, warm: QueryRecord, test: QueryRecord) -> Decision:
        self.cache.reset()
        self.cache._text_enc = self.cache._text_enc or None
        # reset() rebuilds vCache but intentionally retains the precomputed encoder.
        self.cache.force_insert(
            warm.prompt,
            warm.canonical_answer,
            id_set=warm.query_id,
        )
        nearest = self.cache.best_match(test.prompt)
        score = float(nearest[1]) if nearest is not None else None
        self.neighbor_found += int(nearest is not None)
        result = (
            self.cache.lookup_verified_readonly(test.prompt)
            if self.policy == "verified"
            else self.cache.lookup_clean(test.prompt)
        )
        if self.policy == "verified" and result is None and nearest is not None:
            self.cold_start_misses += 1
        return Decision(
            hit=result is not None,
            score=score if result is None else float(result[1]),
            details={"neighbor_found": nearest is not None, "policy": self.policy},
        )

    def diagnostics(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "minimum_observations_to_exploit": self.minimum_observations_to_exploit,
            "neighbor_found": self.neighbor_found,
            "verified_non_exploit_with_neighbor": self.cold_start_misses,
            "cold_start_note": (
                "Verified vCache uses the similarity threshold before the native "
                "Bayesian model has six observations; no ground-truth observations "
                "are injected."
            ),
        }

    def close(self) -> None:
        self.cache.close()


class AttrSCPairSystem:
    def __init__(
        self,
        *,
        encoder: PrecomputedEncoder,
        threshold: float,
        missing_attribute_policy: str,
        gate_profile: str,
    ) -> None:
        from attrsc.cache.attrsc import AttrSC
        from attrsc.decompose.rule_based import RuleBasedDecomposer

        self.encoder = encoder
        self.threshold = threshold
        self.cache = AttrSC(
            max_capacity=1,
            missing_attribute_policy=missing_attribute_policy,
            gate_profile=gate_profile,
        )
        self.decomposer = RuleBasedDecomposer()
        self._decompositions: dict[int, Any] = {}
        self.tier1_rejects = 0

    def _decompose(self, query: QueryRecord) -> Any:
        value = self._decompositions.get(query.query_id)
        if value is None:
            value = self.decomposer(query.prompt)
            self._decompositions[query.query_id] = value
        return value

    def decide(self, warm: QueryRecord, test: QueryRecord) -> Decision:
        from attrsc.cache.attrsc import LookupState
        from attrsc.pipeline import build_cache_entry

        self.cache.entries.clear()
        self.cache._lookup_count = 0
        warm_decomposition = self._decompose(warm)
        test_decomposition = self._decompose(test)
        entry = build_cache_entry(
            warm.prompt,
            warm_decomposition,
            answer=warm.canonical_answer,
            query_emb=self.encoder.encode(warm.prompt),
        )
        self.cache.insert(entry)
        result = self.cache.lookup_two_tier(
            test_decomposition.sub_goals,
            self.encoder.encode(test.prompt),
            cosine_threshold=self.threshold,
            test_content_tokens=test_decomposition.content_tokens,
        )
        tier1_candidates = int(result.debug.get("tier1_candidates", 0))
        self.tier1_rejects += int(tier1_candidates == 0)
        return Decision(
            hit=result.state == LookupState.ALL and bool(result.chosen_entries),
            score=(
                float(result.debug["score"])
                if result.debug.get("score") is not None
                else None
            ),
            details={"tier1_candidates": tier1_candidates},
        )

    def diagnostics(self) -> dict[str, Any]:
        return {
            "tier1_rejects": self.tier1_rejects,
            "unique_queries_decomposed": len(self._decompositions),
        }

    def close(self) -> None:
        return None


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _compact_embedding_text(text: str, max_chars: int) -> str:
    """Bound pathological inputs while preserving both instructions and tail context."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    marker = "\n... [embedding input middle truncated] ...\n"
    available = max_chars - len(marker)
    if available <= 1:
        return text[:max_chars]
    head = int(available * 0.7)
    return text[:head] + marker + text[-(available - head) :]


def _prepare_embedding_text(
    text: str,
    *,
    max_chars: int,
    stability_prefix_chars: int,
) -> tuple[str, bool]:
    """Bound inputs known to destabilise qwen3-embedding's Ollama runner.

    Long code-heavy inputs can make the local runner emit NaN and remain
    numerically poisoned for later requests.  The singleton recovery path
    below already uses this retrieval instruction successfully.  Applying
    the same transform proactively to long inputs avoids repeated 60-second
    failures while keeping the transform explicit in the shared manifest.
    """
    compacted = _compact_embedding_text(text, max_chars)
    if stability_prefix_chars > 0 and len(compacted) > stability_prefix_chars:
        bounded = _compact_embedding_text(compacted, stability_prefix_chars)
        return f"Represent this text for retrieval:\n{bounded}", True
    return compacted, False


def _embed_batch_with_isolation(
    embedder: Any,
    texts: list[str],
    indices: list[int],
    recovery_events: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Retry failed batches recursively so a terminal error identifies one text."""
    try:
        vectors = np.asarray(embedder.encode(texts), dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape[0] != len(texts):
            raise ValueError(
                f"embedding service returned {vectors.shape[0]} rows "
                f"for {len(texts)} texts"
            )
        if not np.all(np.isfinite(vectors)):
            bad = int(np.flatnonzero(~np.all(np.isfinite(vectors), axis=1))[0])
            raise ValueError(
                f"embedding contains non-finite values for text_index={indices[bad]}"
            )
    except Exception as exc:
        if len(texts) == 1:
            original = texts[0]
            # The original singleton request has already failed above, so do
            # not submit it a second time before trying bounded fallbacks.
            limits = [2048, 1024, 512, 256]
            attempted: set[int] = set()
            candidates: list[tuple[str, str]] = []
            for limit in limits:
                effective_limit = min(limit, len(original))
                if effective_limit in attempted:
                    continue
                attempted.add(effective_limit)
                candidates.append(
                    (_compact_embedding_text(original, effective_limit), "truncated")
                )
            # Some qwen3-embedding runners return NaN for code-leading text
            # even after truncation.  Its standard retrieval instruction
            # prevents that numerical failure while retaining the content.
            candidates.extend(
                (
                    f"Represent this text for retrieval:\n{candidate}",
                    "retrieval_instruction_prefix",
                )
                for candidate, _ in list(candidates)
            )
            for candidate, transform in candidates:
                _reset_ollama_embedding_runner(embedder)
                try:
                    recovered = np.asarray(embedder.encode([candidate]), dtype=np.float32)
                except Exception:
                    continue
                if recovered.ndim == 1:
                    recovered = recovered.reshape(1, -1)
                if recovered.shape[0] == 1 and np.all(np.isfinite(recovered)):
                    if recovery_events is not None:
                        recovery_events.append(
                            {
                                "text_index": indices[0],
                                "original_chars": len(original),
                                "embedded_chars": len(candidate),
                                "runner_reset": True,
                                "transform": transform,
                            }
                        )
                    return recovered
            preview = original[:200].replace("\n", " ")
            raise RuntimeError(
                f"embedding failed after clean-runner retries for "
                f"text_index={indices[0]} chars={len(original)} preview={preview!r}"
            ) from exc
        # A non-finite result can leave the local Ollama runner numerically
        # poisoned.  Reset before trying either half so one bad item does not
        # make every subsequent isolation request fail as well.
        _reset_ollama_embedding_runner(embedder)
        midpoint = len(texts) // 2
        left = _embed_batch_with_isolation(
            embedder,
            texts[:midpoint],
            indices[:midpoint],
            recovery_events,
        )
        right = _embed_batch_with_isolation(
            embedder,
            texts[midpoint:],
            indices[midpoint:],
            recovery_events,
        )
        return np.concatenate((left, right), axis=0)
    return vectors


def _reset_ollama_embedding_runner(embedder: Any) -> None:
    """Unload a numerically poisoned local Ollama runner before retrying."""
    base_url = str(embedder.base_url).rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]
    try:
        response = httpx.post(
            f"{base_url}/api/generate",
            json={"model": embedder.model, "keep_alive": 0},
            timeout=10.0,
            trust_env=False,
        )
        response.raise_for_status()
    except Exception:
        # Preserve the original embedding error if the optional recovery action fails.
        return
    embedder._client = None


def validate_prepared_data(data_dir: Path) -> dict[str, Any]:
    """Verify all four prepared tables against their authoritative manifest."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_names = {
        "queries.parquet",
        "query_answer_variants.parquet",
        "pair_ground_truth.parquet",
        "query_pair_consensus.parquet",
    }
    outputs = manifest.get("outputs") or {}
    missing = sorted(expected_names.difference(outputs))
    if missing:
        raise ValueError(f"prepared manifest is missing table entries: {missing}")
    for filename in sorted(expected_names):
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(path)
        actual_rows = pq.ParquetFile(path).metadata.num_rows
        expected_rows = int(outputs[filename]["rows"])
        if actual_rows != expected_rows:
            raise ValueError(
                f"prepared table row count mismatch for {filename}: "
                f"{actual_rows} != {expected_rows}"
            )
        actual_checksum = _sha256_file(path)
        if actual_checksum != outputs[filename]["sha256"]:
            raise ValueError(f"prepared table checksum mismatch for {filename}")
    return manifest


def prepared_benchmark(data_dir: Path) -> str:
    """Return dataset provenance while retaining compatibility with old manifests."""
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    return str(manifest.get("benchmark") or DEFAULT_BENCHMARK)


def prepare_embeddings(args: argparse.Namespace) -> None:
    prepared_manifest = validate_prepared_data(args.data_dir)
    queries_path = args.data_dir / "queries.parquet"
    if not queries_path.exists():
        raise FileNotFoundError(queries_path)
    queries = pq.read_table(
        queries_path,
        columns=["query_id", "prompt", "canonical_answer"],
    ).to_pylist()
    query_ids = [int(row["query_id"]) for row in queries]
    if query_ids != list(range(len(query_ids))):
        raise ValueError("queries.parquet query_id must be contiguous and zero-based")
    total_query_count = len(queries)
    selected_pair_count = 0
    if args.max_pairs > 0:
        query_records = {
            int(row["query_id"]): QueryRecord(
                query_id=int(row["query_id"]),
                prompt=str(row["prompt"]),
                canonical_answer=str(row["canonical_answer"]),
                has_answer_ambiguity=bool(row.get("has_answer_ambiguity", False)),
            )
            for row in pq.read_table(
                queries_path,
                columns=[
                    "query_id",
                    "prompt",
                    "canonical_answer",
                    "has_answer_ambiguity",
                ],
            ).to_pylist()
        }
        pairs = select_pairs(
            load_primary_pairs(args.data_dir, answer_policy=args.answer_policy),
            queries=query_records,
            answer_policy=args.answer_policy,
            max_pairs=args.max_pairs,
            sampling=args.sampling,
            seed=args.seed,
        )
        selected_query_ids = {
            query_id
            for pair in pairs
            for query_id in (pair.query_id_low, pair.query_id_high)
        }
        queries = [row for row in queries if int(row["query_id"]) in selected_query_ids]
        selected_pair_count = len(pairs)
    # Every cache decision in this isolated single-anchor protocol is driven
    # by query-query similarity.  GenCache retains the canonical response for
    # its bootstrap program but deliberately skips its unused output centroid,
    # so answer embeddings would add cost without affecting any prediction.
    texts = list(dict.fromkeys(str(row["prompt"]) for row in queries))

    from attrsc.encoders.ollama_embedder import OllamaEmbedder

    raw_urls = args.ollama_urls or [args.ollama_url]
    base_urls = []
    for raw_url in raw_urls:
        base_url = raw_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url += "/v1"
        if base_url not in base_urls:
            base_urls.append(base_url)
    embedders = [
        OllamaEmbedder(
            model=args.embedding_model,
            base_url=base_url,
            batch_size=args.embedding_batch_size,
            timeout=60.0,
            max_retries=0,
        )
        for base_url in base_urls
    ]
    embedder = embedders[0]
    args.shared_dir.mkdir(parents=True, exist_ok=True)
    texts_path = args.shared_dir / "texts.json"
    vectors_path = args.shared_dir / "vectors.npy"
    partial_vectors_path = args.shared_dir / "vectors.partial.npy"
    progress_path = args.shared_dir / "embedding_progress.json"
    recovery_path = args.shared_dir / "embedding_recoveries.jsonl"
    if args.overwrite:
        for path in (
            texts_path,
            vectors_path,
            partial_vectors_path,
            progress_path,
            recovery_path,
            args.shared_dir / "manifest.json",
        ):
            if path.exists():
                path.unlink()
    if vectors_path.exists() or (args.shared_dir / "manifest.json").exists():
        raise FileExistsError(
            f"completed shared artifacts already exist in {args.shared_dir}; use --overwrite"
        )
    texts_path.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    texts_checksum = _sha256_file(texts_path)
    progress_config = {
        "texts_sha256": texts_checksum,
        "text_count": len(texts),
        "model": args.embedding_model,
        "dimension": embedder.dim,
        "max_embedding_chars": args.max_embedding_chars,
        "stability_prefix_chars": args.embedding_stability_prefix_chars,
    }
    next_index = 0
    elapsed_before = 0.0
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("config") != progress_config:
            raise ValueError("existing embedding checkpoint config differs; use --overwrite")
        next_index = int(progress["next_index"])
        elapsed_before = float(progress.get("elapsed_seconds", 0.0))
        if not partial_vectors_path.exists():
            raise FileNotFoundError(partial_vectors_path)
        vectors = np.lib.format.open_memmap(partial_vectors_path, mode="r+")
    else:
        vectors = np.lib.format.open_memmap(
            partial_vectors_path,
            mode="w+",
            dtype=np.float32,
            shape=(len(texts), embedder.dim),
        )
        _write_json(
            progress_path,
            {"config": progress_config, "next_index": 0, "elapsed_seconds": 0.0},
        )

    truncated_count = sum(len(text) > args.max_embedding_chars for text in texts)
    stability_prefixed_count = sum(
        len(_compact_embedding_text(text, args.max_embedding_chars))
        > args.embedding_stability_prefix_chars
        for text in texts
    ) if args.embedding_stability_prefix_chars > 0 else 0
    recovery_by_index: dict[int, dict[str, Any]] = {}
    if recovery_path.exists():
        for line in recovery_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                event = json.loads(line)
                recovery_by_index[int(event["text_index"])] = event
    started = time.perf_counter()
    stride = args.embedding_batch_size * len(embedders)
    with ThreadPoolExecutor(max_workers=len(embedders)) as executor:
        for start in range(next_index, len(texts), stride):
            stop = min(start + stride, len(texts))
            work: list[tuple[Any, list[dict[str, Any]]]] = []
            for worker_index, worker_embedder in enumerate(embedders):
                worker_start = start + worker_index * args.embedding_batch_size
                worker_stop = min(worker_start + args.embedding_batch_size, stop)
                if worker_start >= worker_stop:
                    continue
                embedding_inputs = [
                    _prepare_embedding_text(
                        texts[index],
                        max_chars=args.max_embedding_chars,
                        stability_prefix_chars=args.embedding_stability_prefix_chars,
                    )[0]
                    for index in range(worker_start, worker_stop)
                ]
                worker_recoveries: list[dict[str, Any]] = []
                future = executor.submit(
                    _embed_batch_with_isolation,
                    worker_embedder,
                    embedding_inputs,
                    list(range(worker_start, worker_stop)),
                    worker_recoveries,
                )
                work.append((future, worker_recoveries))
            batches = []
            recovery_events: list[dict[str, Any]] = []
            for future, worker_recoveries in work:
                batches.append(future.result())
                recovery_events.extend(worker_recoveries)
            batch = np.concatenate(batches, axis=0)
            if batch.shape[1] != embedder.dim:
                raise ValueError(
                    f"embedding dimension changed: {batch.shape[1]} != {embedder.dim}"
                )
            norms = np.linalg.norm(batch, axis=1)
            if np.any(norms <= 0):
                bad = int(np.flatnonzero(norms <= 0)[0])
                raise ValueError(f"zero-norm embedding for text_index={start + bad}")
            vectors[start:stop] = batch / norms[:, None]
            vectors.flush()
            if recovery_events:
                with recovery_path.open("a", encoding="utf-8") as recovery_handle:
                    for event in recovery_events:
                        recovery_handle.write(json.dumps(event, ensure_ascii=False) + "\n")
                        recovery_by_index[int(event["text_index"])] = event
                    recovery_handle.flush()
                    os.fsync(recovery_handle.fileno())
            elapsed = elapsed_before + time.perf_counter() - started
            _write_json(
                progress_path,
                {
                    "config": progress_config,
                    "next_index": stop,
                    "elapsed_seconds": elapsed,
                },
            )
            if stop % max(args.embedding_batch_size * 100, 1) == 0 or stop == len(texts):
                print(f"embedded {stop}/{len(texts)} ({stop / len(texts):.2%})", flush=True)
    seconds = elapsed_before + time.perf_counter() - started
    del vectors
    os.replace(partial_vectors_path, vectors_path)
    progress_path.unlink()
    manifest = {
        "protocol": "shared exact-query embeddings for isolated pair episodes",
        "queries": str(queries_path),
        "queries_sha256": _sha256_file(queries_path),
        "prepared_manifest_sha256": _sha256_file(args.data_dir / "manifest.json"),
        "prepared_counts": prepared_manifest["counts"],
        "query_count": len(queries),
        "total_prepared_query_count": total_query_count,
        "selection": {
            "max_pairs": args.max_pairs,
            "selected_pairs": selected_pair_count,
            "sampling": args.sampling,
            "answer_policy": args.answer_policy,
            "seed": args.seed,
        },
        "unique_text_count": len(texts),
        "embedding": {
            "source": "local_ollama",
            "model": args.embedding_model,
            "dimension": embedder.dim,
            "batch_size": args.embedding_batch_size,
            "worker_count": len(embedders),
            "seconds": seconds,
            "max_input_chars": args.max_embedding_chars,
            "truncated_texts": truncated_count,
            "stability_prefix_chars": args.embedding_stability_prefix_chars,
            "stability_prefixed_texts": stability_prefixed_count,
            "longest_original_text_chars": max(map(len, texts), default=0),
            "runner_recoveries": len(recovery_by_index),
            "shortened_after_recovery": sum(
                event["embedded_chars"] < event["original_chars"]
                for event in recovery_by_index.values()
            ),
        },
        "texts_sha256": texts_checksum,
        "vectors_sha256": _sha256_file(vectors_path),
    }
    _write_json(args.shared_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def load_queries(data_dir: Path) -> dict[int, QueryRecord]:
    path = data_dir / "queries.parquet"
    table = pq.read_table(
        path,
        columns=[
            "query_id",
            "prompt",
            "canonical_answer",
            "has_answer_ambiguity",
        ],
    )
    rows = {
        int(row["query_id"]): QueryRecord(
            query_id=int(row["query_id"]),
            prompt=str(row["prompt"]),
            canonical_answer=str(row["canonical_answer"]),
            has_answer_ambiguity=bool(row["has_answer_ambiguity"]),
        )
        for row in table.to_pylist()
    }
    if sorted(rows) != list(range(len(rows))):
        raise ValueError("queries.parquet query_id must be unique, contiguous, and zero-based")
    return rows


def load_primary_pairs(data_dir: Path, *, answer_policy: str) -> list[PairRecord]:
    path = data_dir / "query_pair_consensus.parquet"
    table = pq.read_table(
        path,
        columns=[
            "query_id_low",
            "query_id_high",
            "evidence_pair_count",
            "ground_truth_label",
            "is_self_pair",
            "is_primary_evaluable",
        ],
    )
    table = pc.filter(table, table["is_primary_evaluable"])
    pairs = [
        PairRecord(
            query_id_low=int(row["query_id_low"]),
            query_id_high=int(row["query_id_high"]),
            label=int(row["ground_truth_label"]),
            evidence_pair_count=int(row["evidence_pair_count"]),
        )
        for row in table.to_pylist()
    ]
    if any(pair.query_id_low == pair.query_id_high for pair in pairs):
        raise ValueError("primary pair table unexpectedly contains self-pairs")
    if any(pair.label not in (0, 1) for pair in pairs):
        raise ValueError("primary pair table contains a non-binary label")
    if answer_policy not in {"all", "unambiguous"}:
        raise ValueError(f"unknown answer policy: {answer_policy}")
    return pairs


def select_pairs(
    pairs: list[PairRecord],
    *,
    queries: dict[int, QueryRecord],
    answer_policy: str,
    max_pairs: int,
    sampling: str,
    seed: int,
) -> list[PairRecord]:
    selected = pairs
    if answer_policy == "unambiguous":
        selected = [
            pair
            for pair in selected
            if not queries[pair.query_id_low].has_answer_ambiguity
            and not queries[pair.query_id_high].has_answer_ambiguity
        ]
    if max_pairs <= 0 or max_pairs >= len(selected):
        return selected
    rng = random.Random(seed)
    if sampling == "natural":
        indices = sorted(rng.sample(range(len(selected)), max_pairs))
        return [selected[index] for index in indices]
    if sampling != "balanced":
        raise ValueError(f"unknown sampling mode: {sampling}")
    by_label = {
        label: [pair for pair in selected if pair.label == label]
        for label in (0, 1)
    }
    per_label = max_pairs // 2
    chosen = []
    for label in (0, 1):
        take = min(per_label, len(by_label[label]))
        chosen.extend(rng.sample(by_label[label], take))
    remaining = max_pairs - len(chosen)
    if remaining:
        chosen_set = set(chosen)
        pool = [pair for pair in selected if pair not in chosen_set]
        chosen.extend(rng.sample(pool, remaining))
    return sorted(chosen, key=lambda pair: (pair.query_id_low, pair.query_id_high))


def build_trials(
    pairs: list[PairRecord],
    *,
    direction: str,
    shard_index: int,
    num_shards: int,
) -> list[Trial]:
    if not 0 <= shard_index < num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    trials: list[Trial] = []
    global_index = 0
    for pair_index, pair in enumerate(pairs):
        orientations: list[tuple[str, int, int]] = []
        if direction in {"both", "low-to-high"}:
            orientations.append(("low-to-high", pair.query_id_low, pair.query_id_high))
        if direction in {"both", "high-to-low"}:
            orientations.append(("high-to-low", pair.query_id_high, pair.query_id_low))
        if not orientations:
            raise ValueError(f"unknown direction: {direction}")
        for name, warm_query_id, test_query_id in orientations:
            if global_index % num_shards == shard_index:
                trials.append(
                    Trial(
                        global_index=global_index,
                        pair_index=pair_index,
                        direction=name,
                        warm_query_id=warm_query_id,
                        test_query_id=test_query_id,
                        label=pair.label,
                        evidence_pair_count=pair.evidence_pair_count,
                    )
                )
            global_index += 1
    return trials


def load_shared(shared_dir: Path) -> tuple[PrecomputedEncoder, dict[str, Any]]:
    manifest = json.loads((shared_dir / "manifest.json").read_text(encoding="utf-8"))
    texts = json.loads((shared_dir / "texts.json").read_text(encoding="utf-8"))
    vectors = np.load(shared_dir / "vectors.npy", allow_pickle=False)
    if _sha256_file(shared_dir / "texts.json") != manifest["texts_sha256"]:
        raise ValueError("shared texts checksum does not match manifest")
    if _sha256_file(shared_dir / "vectors.npy") != manifest["vectors_sha256"]:
        raise ValueError("shared vectors checksum does not match manifest")
    return PrecomputedEncoder(texts, vectors), manifest


def build_system(
    args: argparse.Namespace,
    *,
    encoder: PrecomputedEncoder,
    llm: Any,
) -> PairSystem:
    threshold = args.threshold
    if args.system == "gptcache":
        return GPTCachePairSystem(encoder=encoder, threshold=threshold)
    if args.system == "cortex":
        return CortexPairSystem(encoder=encoder, threshold=threshold, llm=llm)
    if args.system == "krites":
        return KritesPairSystem(
            encoder=encoder,
            threshold=threshold,
            sigma_min=args.krites_sigma_min,
            llm=llm,
        )
    if args.system == "gencache":
        return GenCachePairSystem(
            encoder=encoder,
            threshold=threshold,
            llm=llm,
            min_examples=args.gencache_min_examples,
            max_reflections=args.gencache_max_reflections,
            upstream_guard_semantics=args.gencache_upstream_guard_semantics,
        )
    if args.system == "vcache":
        return VCachePairSystem(
            encoder=encoder,
            threshold=threshold,
            policy=args.vcache_policy,
            delta=args.vcache_delta,
            minimum_observations_to_exploit=args.vcache_min_observations,
        )
    if args.system == "attrsc":
        return AttrSCPairSystem(
            encoder=encoder,
            threshold=threshold,
            missing_attribute_policy=args.missing_attribute_policy,
            gate_profile=args.gate_profile,
        )
    raise ValueError(args.system)


def _config_for_run(
    args: argparse.Namespace,
    *,
    shared_manifest: dict[str, Any],
    prepared_manifest_sha256: str,
    selected_pairs: int,
    shard_trials: int,
) -> dict[str, Any]:
    return {
        "benchmark": prepared_benchmark(args.data_dir),
        "protocol": "isolated pair episode; reset, insert one endpoint, query the other",
        "system": args.system,
        "data_dir": str(args.data_dir),
        "shared_dir": str(args.shared_dir),
        "shared_vectors_sha256": shared_manifest["vectors_sha256"],
        "prepared_manifest_sha256": prepared_manifest_sha256,
        "embedding_model": shared_manifest["embedding"]["model"],
        "generation_model": args.generation_model,
        "threshold": args.threshold,
        "direction": args.direction,
        "answer_policy": args.answer_policy,
        "sampling": args.sampling,
        "max_pairs": args.max_pairs,
        "selected_pairs": selected_pairs,
        "seed": args.seed,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "shard_trials": shard_trials,
        "gencache_min_examples": args.gencache_min_examples,
        "gencache_max_reflections": args.gencache_max_reflections,
        "gencache_upstream_guard_semantics": args.gencache_upstream_guard_semantics,
        "krites_sigma_min": args.krites_sigma_min,
        "vcache_policy": args.vcache_policy,
        "vcache_delta": args.vcache_delta,
        "vcache_min_observations": args.vcache_min_observations,
        "missing_attribute_policy": args.missing_attribute_policy,
        "gate_profile": args.gate_profile,
    }


def _load_trace(path: Path) -> tuple[set[str], list[dict[str, Any]]]:
    completed: set[str] = set()
    records: list[dict[str, Any]] = []
    if not path.exists():
        return completed, records
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # A crash may leave one incomplete final append; ignore only that tail.
                if line_number > 1 and not line.endswith("\n"):
                    break
                raise
            trial_id = str(record["trial_id"])
            if trial_id in completed:
                raise ValueError(f"duplicate trial_id in trace: {trial_id}")
            completed.add(trial_id)
            records.append(record)
    return completed, records


def summarize_trace(records: list[dict[str, Any]]) -> dict[str, Any]:
    overall = Confusion()
    by_direction: dict[str, Confusion] = defaultdict(Confusion)
    by_ambiguity: dict[str, Confusion] = defaultdict(Confusion)
    latencies: list[float] = []
    scores: list[float] = []
    stage_counts: Counter[str] = Counter()
    llm_usage: Counter[str] = Counter()
    for record in records:
        label = int(record["ground_truth_label"])
        hit = bool(record["predicted_hit"])
        outcome = overall.add(label=label, hit=hit)
        if outcome != record["outcome"]:
            raise ValueError(f"trace outcome mismatch for {record['trial_id']}")
        by_direction[str(record["direction"])].add(label=label, hit=hit)
        ambiguity = "ambiguous_endpoint" if record["has_answer_ambiguity"] else "unambiguous"
        by_ambiguity[ambiguity].add(label=label, hit=hit)
        latencies.append(float(record["latency_seconds"]))
        if record.get("score") is not None:
            scores.append(float(record["score"]))
        details = record.get("details") or {}
        if details.get("stage"):
            stage_counts[str(details["stage"])] += 1
        for key, value in (record.get("llm_usage") or {}).items():
            llm_usage[str(key)] += int(value)
    sorted_latencies = sorted(latencies)
    p95_index = int(0.95 * (len(sorted_latencies) - 1)) if sorted_latencies else 0
    return {
        "metrics": overall.summary(),
        "by_direction": {
            key: value.summary() for key, value in sorted(by_direction.items())
        },
        "by_answer_ambiguity": {
            key: value.summary() for key, value in sorted(by_ambiguity.items())
        },
        "score_coverage": len(scores) / len(records) if records else 0.0,
        "score_mean": statistics.mean(scores) if scores else None,
        "timing_seconds": {
            "total_lookup": sum(latencies),
            "lookup_mean": statistics.mean(latencies) if latencies else 0.0,
            "lookup_p50": statistics.median(latencies) if latencies else 0.0,
            "lookup_p95": sorted_latencies[p95_index] if sorted_latencies else 0.0,
        },
        "stage_counts": dict(sorted(stage_counts.items())),
        "internal_llm": dict(sorted(llm_usage.items())),
    }


def load_generation_token_counts(
    data_dir: Path,
    *,
    tokenizer_dir: Path,
    max_new_tokens: int,
) -> tuple[dict[int, int], dict[str, Any]]:
    """Return generation tokens avoided by a cache HIT for every test query.

    This deliberately mirrors ``analysis/lmarena_hard_negative_pareto``:
    Qwen3.5 chat-template prompt tokens (thinking disabled) plus canonical-answer
    tokens capped by the generation limit.
    """
    from transformers import AutoTokenizer

    if max_new_tokens < 1:
        raise ValueError("max-new-tokens must be at least 1")
    if not tokenizer_dir.is_dir():
        raise FileNotFoundError(f"local tokenizer directory not found: {tokenizer_dir}")

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_dir,
        local_files_only=True,
    )
    queries = load_queries(data_dir)
    counts: dict[int, int] = {}
    for query_id, query in queries.items():
        prompt_tokens = len(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": query.prompt}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        answer_tokens = min(
            len(
                tokenizer.encode(
                    query.canonical_answer,
                    add_special_tokens=False,
                )
            ),
            max_new_tokens,
        )
        counts[query_id] = prompt_tokens + answer_tokens

    tokenizer_json = tokenizer_dir / "tokenizer.json"
    provenance = {
        "tokenizer_dir": str(tokenizer_dir),
        "tokenizer_json_sha256": (
            _sha256_file(tokenizer_json) if tokenizer_json.exists() else None
        ),
        "prompt_accounting": (
            "Qwen3.5 chat template with add_generation_prompt=true and "
            "enable_thinking=false"
        ),
        "completion_accounting": (
            "canonical answer token count capped by max_new_tokens"
        ),
        "max_new_tokens": max_new_tokens,
        "prepared_unique_queries": len(queries),
    }
    return counts, provenance


def compute_high_level_metrics(
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    generation_token_counts: dict[int, int],
    *,
    cache_construction_tokens: int = 0,
) -> dict[str, int | float]:
    """Compute the Pareto experiment's token-savings metric and FPR."""
    generation_avoided_tokens = 0
    for record in records:
        if not record["predicted_hit"]:
            continue
        query_id = int(record["test_query_id"])
        try:
            generation_avoided_tokens += generation_token_counts[query_id]
        except KeyError as exc:
            raise ValueError(
                f"trace references test_query_id absent from queries.parquet: {query_id}"
            ) from exc

    metrics = summary["metrics"]
    fp = int(metrics["fp"])
    tn = int(metrics["tn"])
    negative_decisions = fp + tn
    fpr = fp / negative_decisions if negative_decisions else 0.0
    recorded_fpr = float(metrics["false_positive_rate"])
    if abs(fpr - recorded_fpr) > 1e-12:
        raise ValueError(
            "FPR accounting disagrees with confusion summary: "
            f"{fpr} != {recorded_fpr}"
        )

    evaluated_query_events = len(records)
    if evaluated_query_events != int(metrics["decisions"]):
        raise ValueError("evaluated-query denominator disagrees with trace decisions")
    judge_tokens = int((summary.get("internal_llm") or {}).get("total_tokens", 0))
    net_saved_tokens = (
        generation_avoided_tokens - judge_tokens - cache_construction_tokens
    )
    return {
        "generation_avoided_tokens": generation_avoided_tokens,
        "judge_tokens": judge_tokens,
        "cache_construction_tokens": cache_construction_tokens,
        "net_saved_tokens": net_saved_tokens,
        "evaluated_query_events": evaluated_query_events,
        "net_tokens_saved_per_evaluated_query": (
            net_saved_tokens / evaluated_query_events
            if evaluated_query_events
            else 0.0
        ),
        "fpr": fpr,
    }


def _numeric_usage_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, int]:
    keys = {"calls", "prompt_tokens", "completion_tokens", "total_tokens"}
    return {
        key: int(after.get(key, 0) - before.get(key, 0))
        for key in sorted(keys)
        if after.get(key, 0) != before.get(key, 0)
    }


def run_system(args: argparse.Namespace) -> None:
    validate_prepared_data(args.data_dir)
    queries = load_queries(args.data_dir)
    pairs = load_primary_pairs(args.data_dir, answer_policy=args.answer_policy)
    pairs = select_pairs(
        pairs,
        queries=queries,
        answer_policy=args.answer_policy,
        max_pairs=args.max_pairs,
        sampling=args.sampling,
        seed=args.seed,
    )
    trials = build_trials(
        pairs,
        direction=args.direction,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    encoder, shared_manifest = load_shared(args.shared_dir)
    shared_selection = shared_manifest.get("selection") or {}
    expected_shared_selection = {
        "max_pairs": args.max_pairs,
        "sampling": args.sampling,
        "answer_policy": args.answer_policy,
        "seed": args.seed,
    }
    selection_mismatch = {
        key: (shared_selection.get(key), expected)
        for key, expected in expected_shared_selection.items()
        if shared_selection.get(key) != expected
    }
    if selection_mismatch:
        raise ValueError(
            f"shared embedding selection does not match run selection: {selection_mismatch}"
        )
    queries_checksum = _sha256_file(args.data_dir / "queries.parquet")
    if shared_manifest["queries_sha256"] != queries_checksum:
        raise ValueError("shared embeddings were prepared from a different queries.parquet")

    shard_name = (
        f"shard-{args.shard_index:03d}-of-{args.num_shards:03d}"
        if args.num_shards > 1
        else "full"
    )
    run_dir = args.out_dir / args.system / shard_name
    run_dir.mkdir(parents=True, exist_ok=True)
    trace_path = run_dir / "trace.jsonl"
    run_manifest_path = run_dir / "run_manifest.json"
    summary_path = run_dir / "summary.json"
    config = _config_for_run(
        args,
        shared_manifest=shared_manifest,
        prepared_manifest_sha256=_sha256_file(args.data_dir / "manifest.json"),
        selected_pairs=len(pairs),
        shard_trials=len(trials),
    )
    if args.overwrite:
        for path in (trace_path, run_manifest_path, summary_path):
            if path.exists():
                path.unlink()
    if run_manifest_path.exists():
        existing = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError(
                f"existing run config differs in {run_dir}; use --overwrite or another out-dir"
            )
    else:
        _write_json(run_manifest_path, config)

    completed, records = _load_trace(trace_path)
    valid_trial_ids = {trial.trial_id for trial in trials}
    unexpected = completed.difference(valid_trial_ids)
    if unexpected:
        raise ValueError(f"trace contains {len(unexpected)} trials outside this run config")

    llm = CountingOllamaLLM(
        base_url=args.ollama_url,
        model=args.generation_model,
        max_new_tokens=args.max_new_tokens,
    )
    system = build_system(args, encoder=encoder, llm=llm)
    started = time.perf_counter()
    new_records = 0
    with trace_path.open("a", encoding="utf-8") as handle:
        try:
            for trial in trials:
                if trial.trial_id in completed:
                    continue
                warm = queries[trial.warm_query_id]
                test = queries[trial.test_query_id]
                usage_before = llm.summary()
                lookup_started = time.perf_counter()
                decision = system.decide(warm, test)
                latency = time.perf_counter() - lookup_started
                usage_after = llm.summary()
                confusion = Confusion()
                outcome = confusion.add(label=trial.label, hit=decision.hit)
                record = {
                    "trial_id": trial.trial_id,
                    "global_index": trial.global_index,
                    "pair_index": trial.pair_index,
                    "direction": trial.direction,
                    "warm_query_id": trial.warm_query_id,
                    "test_query_id": trial.test_query_id,
                    "ground_truth_label": trial.label,
                    "evidence_pair_count": trial.evidence_pair_count,
                    "predicted_hit": decision.hit,
                    "outcome": outcome,
                    "score": decision.score,
                    "latency_seconds": latency,
                    "llm_usage": _numeric_usage_delta(usage_before, usage_after),
                    "has_answer_ambiguity": (
                        warm.has_answer_ambiguity or test.has_answer_ambiguity
                    ),
                    "details": decision.details,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                records.append(record)
                completed.add(trial.trial_id)
                new_records += 1
                if new_records % args.checkpoint_every == 0:
                    handle.flush()
                    os.fsync(handle.fileno())
                    print(
                        f"{args.system} {len(completed)}/{len(trials)} "
                        f"({len(completed) / len(trials):.2%})",
                        flush=True,
                    )
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            system.close()
            llm.close()
    wall_seconds = time.perf_counter() - started

    records.sort(key=lambda row: int(row["global_index"]))
    summary = {
        **config,
        "completed_trials": len(records),
        "expected_trials": len(trials),
        "complete": len(records) == len(trials),
        "resume": {
            "new_trials_this_invocation": new_records,
            "previously_completed_trials": len(records) - new_records,
        },
        **summarize_trace(records),
        "system_diagnostics_this_invocation": system.diagnostics(),
        "internal_llm_this_invocation": llm.summary(),
        "invocation_wall_seconds": wall_seconds,
    }
    _write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def aggregate(args: argparse.Namespace) -> None:
    records_by_system: dict[str, list[dict[str, Any]]] = {}
    trial_ids_by_system: dict[str, set[str]] = {}
    benchmarks: set[str] = set()
    manifest_data_dirs: set[Path] = set()
    for system_name in args.systems or SYSTEMS:
        system_dir = args.out_dir / system_name
        trace_paths = sorted(system_dir.glob("*/trace.jsonl"))
        all_records: list[dict[str, Any]] = []
        seen: set[str] = set()
        for trace_path in trace_paths:
            run_manifest_path = trace_path.parent / "run_manifest.json"
            if run_manifest_path.exists():
                run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
                benchmarks.add(str(run_manifest.get("benchmark") or DEFAULT_BENCHMARK))
                if run_manifest.get("data_dir"):
                    manifest_data_dirs.add(Path(run_manifest["data_dir"]).resolve())
            _, records = _load_trace(trace_path)
            for record in records:
                trial_id = str(record["trial_id"])
                if trial_id in seen:
                    raise ValueError(f"duplicate {system_name} trial across shards: {trial_id}")
                seen.add(trial_id)
                all_records.append(record)
        if not trace_paths and not args.allow_incomplete:
            raise FileNotFoundError(f"no trace files found for {system_name} under {system_dir}")
        trial_ids_by_system[system_name] = seen
        records_by_system[system_name] = all_records
    comparable = True
    mismatch: dict[str, dict[str, int]] = {}
    if trial_ids_by_system:
        reference_name = next(iter(trial_ids_by_system))
        reference = trial_ids_by_system[reference_name]
        for system_name, trial_ids in trial_ids_by_system.items():
            missing = len(reference.difference(trial_ids))
            extra = len(trial_ids.difference(reference))
            if missing or extra:
                comparable = False
                mismatch[system_name] = {"missing_vs_reference": missing, "extra": extra}
        if not comparable and not args.allow_incomplete:
            raise ValueError(
                f"systems do not contain the same trial set; reference={reference_name}, "
                f"mismatch={mismatch}"
            )

    requested_data_dir = getattr(args, "data_dir", None)
    if requested_data_dir is not None:
        accounting_data_dir = Path(requested_data_dir).resolve()
        mismatched_dirs = manifest_data_dirs.difference({accounting_data_dir})
        if mismatched_dirs:
            raise ValueError(
                "aggregate data-dir disagrees with run manifests: "
                f"{sorted(map(str, mismatched_dirs))}"
            )
    elif len(manifest_data_dirs) == 1:
        accounting_data_dir = next(iter(manifest_data_dirs))
    elif not manifest_data_dirs:
        raise ValueError(
            "cannot infer accounting data-dir; pass --data-dir or provide run manifests"
        )
    else:
        raise ValueError(
            "run manifests reference multiple data directories: "
            f"{sorted(map(str, manifest_data_dirs))}"
        )

    tokenizer_dir = Path(
        getattr(args, "tokenizer_dir", DEFAULT_TOKENIZER_DIR)
    ).resolve()
    max_new_tokens = int(getattr(args, "max_new_tokens", 1024))
    generation_token_counts, token_provenance = load_generation_token_counts(
        accounting_data_dir,
        tokenizer_dir=tokenizer_dir,
        max_new_tokens=max_new_tokens,
    )
    summaries: dict[str, Any] = {}
    for system_name, records in records_by_system.items():
        summary = summarize_trace(records)
        trace_paths = sorted((args.out_dir / system_name).glob("*/trace.jsonl"))
        summaries[system_name] = {
            "trace_files": [str(path) for path in trace_paths],
            **summary,
            "high_level_metrics": compute_high_level_metrics(
                records,
                summary,
                generation_token_counts,
                cache_construction_tokens=0,
            ),
        }

    token_accounting = {
        "definition": HIGH_LEVEL_METRIC_DEFINITIONS,
        "data_dir": str(accounting_data_dir),
        **token_provenance,
        "notes": [
            (
                "Generation-avoided totals count chat-template input tokens plus "
                "canonical-answer output tokens for every predicted cache hit (TP + FP)."
            ),
            (
                "Judge tokens are summed from trace llm_usage into each system's "
                "internal_llm.total_tokens."
            ),
            (
                "Cache-construction tokens are zero in this six-method protocol; "
                "no method makes an LLM cache-construction call."
            ),
            "Local embedding computation is excluded because it is not an LLM-token cost.",
            (
                "The denominator is directional evaluated query events, not prepared "
                "unique queries."
            ),
        ],
    }
    result = {
        "benchmark": (
            next(iter(benchmarks))
            if len(benchmarks) == 1
            else sorted(benchmarks) if benchmarks else DEFAULT_BENCHMARK
        ),
        "strictly_comparable_trial_sets": comparable,
        "trial_set_mismatch": mismatch,
        "token_accounting": token_accounting,
        "systems": summaries,
    }
    _write_json(args.out_dir / "summary_all.json", result)
    _write_json(
        args.out_dir / "high_level_metrics.json",
        {
            "benchmark": result["benchmark"],
            "strictly_comparable_trial_sets": comparable,
            "token_accounting": token_accounting,
            "systems": {
                name: summary["high_level_metrics"]
                for name, summary in summaries.items()
            },
        },
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    prepare.add_argument("--shared-dir", type=Path, default=DEFAULT_SHARED_DIR)
    prepare.add_argument(
        "--ollama-url",
        default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
    )
    prepare.add_argument(
        "--ollama-urls",
        nargs="+",
        help="optional list of independent Ollama endpoints used in parallel",
    )
    prepare.add_argument("--embedding-model", default="qwen3-embedding:8b")
    prepare.add_argument("--embedding-batch-size", type=int, default=16)
    prepare.add_argument("--max-embedding-chars", type=int, default=32000)
    prepare.add_argument(
        "--embedding-stability-prefix-chars",
        type=int,
        default=2048,
        help="proactively compact and instruction-prefix longer inputs; 0 disables",
    )
    prepare.add_argument("--max-pairs", type=int, default=0)
    prepare.add_argument("--sampling", choices=("natural", "balanced"), default="natural")
    prepare.add_argument("--answer-policy", choices=("all", "unambiguous"), default="all")
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--overwrite", action="store_true")
    prepare.set_defaults(func=prepare_embeddings)

    run = subparsers.add_parser("run")
    run.add_argument("--system", choices=SYSTEMS, required=True)
    run.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    run.add_argument("--shared-dir", type=Path, default=DEFAULT_SHARED_DIR)
    run.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    run.add_argument("--threshold", type=float, default=0.85)
    run.add_argument(
        "--direction",
        choices=("both", "low-to-high", "high-to-low"),
        default="both",
    )
    run.add_argument("--answer-policy", choices=("all", "unambiguous"), default="all")
    run.add_argument("--sampling", choices=("natural", "balanced"), default="natural")
    run.add_argument("--max-pairs", type=int, default=0, help="0 evaluates all pairs")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--shard-index", type=int, default=0)
    run.add_argument("--num-shards", type=int, default=1)
    run.add_argument("--checkpoint-every", type=int, default=100)
    run.add_argument("--overwrite", action="store_true")
    run.add_argument(
        "--ollama-url",
        default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
    )
    run.add_argument("--generation-model", default="qwen3.5:9b")
    run.add_argument("--max-new-tokens", type=int, default=1024)
    run.add_argument("--gencache-min-examples", type=int, default=1)
    run.add_argument("--gencache-max-reflections", type=int, default=3)
    run.add_argument("--gencache-upstream-guard-semantics", action="store_true")
    run.add_argument("--krites-sigma-min", type=float, default=0.82)
    run.add_argument("--vcache-policy", choices=("verified", "static"), default="verified")
    run.add_argument("--vcache-delta", type=float, default=0.02)
    run.add_argument("--vcache-min-observations", type=int, default=0)
    run.add_argument(
        "--missing-attribute-policy",
        choices=("compatible", "strict"),
        default="compatible",
    )
    run.add_argument("--gate-profile", choices=("typed", "extended"), default="typed")
    run.set_defaults(func=run_system)

    agg = subparsers.add_parser("aggregate")
    agg.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    agg.add_argument(
        "--data-dir",
        type=Path,
        help="prepared evaluation directory; inferred from run manifests by default",
    )
    agg.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    agg.add_argument("--max-new-tokens", type=int, default=1024)
    agg.add_argument("--systems", nargs="+", choices=SYSTEMS)
    agg.add_argument("--allow-incomplete", action="store_true")
    agg.set_defaults(func=aggregate)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if getattr(args, "checkpoint_every", 1) < 1:
        raise ValueError("checkpoint-every must be at least 1")
    if getattr(args, "max_pairs", 0) < 0:
        raise ValueError("max-pairs cannot be negative")
    if getattr(args, "max_embedding_chars", 1) < 1:
        raise ValueError("max-embedding-chars must be at least 1")
    if getattr(args, "gencache_min_examples", 1) < 1:
        raise ValueError("gencache-min-examples must be at least 1")
    if getattr(args, "vcache_min_observations", 0) < 0:
        raise ValueError("vcache-min-observations cannot be negative")
    if not 0.0 <= getattr(args, "krites_sigma_min", 0.82) <= 1.0:
        raise ValueError("krites-sigma-min must be in [0, 1]")
    if getattr(args, "krites_sigma_min", 0.82) > getattr(args, "threshold", 1.0):
        raise ValueError("krites-sigma-min cannot exceed threshold")
    args.func(args)


if __name__ == "__main__":
    main()
