"""vCache wrapper for use in AttrSC experiments.

VCache (Verified Cache) is an adaptive semantic cache with formal error-rate guarantees.
Unlike GPTCache's static cosine threshold, vCache maintains a per-entry logistic
regression model Pr(correct|sim) = σ(γ(s-t)) that is updated online from LLM feedback,
enabling formal bounds on the false-positive rate (user-specified δ).

Upstream implementation: https://github.com/vcache-project/vCache

This wrapper integrates vCache into the AttrSC experiment framework:
  - Uses a local sentence-transformers model (BAAI/bge-base-en-v1.5) for embeddings,
    matching our other experiment configs and avoiding OpenAI API costs.
  - Injects pre-computed embeddings and pre-set responses via BenchmarkEmbeddingEngine
    and BenchmarkInferenceEngine — no live LLM calls during warmup/test.
  - Exposes insert/lookup/reset interface mirroring GPTCacheWrapper.

Policy options:
  'verified' (default): VerifiedDecisionPolicy(delta) — true vCache.
      Per-entry sigmoid model updated online. During native Bayesian cold start,
      a fixed similarity threshold permits immediate use of a newly stored entry;
      after six observations the upstream verified decision rule takes over.
  'static': BenchmarkStaticDecisionPolicy(threshold) — vCache infrastructure
      (HNSW vector DB) with a fixed cosine threshold, equivalent to GPTCache.

Warmup/test protocol:
  1. Warmup: call insert(query, gold_answer) for each original question.
     vCache sees it as a miss, stores the embedding + gold_answer.
  2. Test: call lookup(query, gold_answer) for each paraphrase.
     - EXPLOIT (cache hit): vCache returns cached answer without calling "LLM".
     - EXPLORE / MISS: vCache calls the BenchmarkInferenceEngine (returning gold_answer),
       updates the per-entry model (for 'verified') and returns is_hit=False.

Note on 'verified' mode: upstream vCache always explores until an entry has six
observations. This wrapper removes that storage-to-use prerequisite by default:
before the Bayesian model is ready, entries whose cosine similarity reaches the
configured threshold can be exploited immediately. The formal delta guarantee
therefore applies only after the upstream Bayesian policy takes over.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from threading import Lock
from typing import Any

log = logging.getLogger(__name__)

_SENTINEL_MISS = "__VCACHE_MISS__"


@dataclass(frozen=True)
class _VerifiedProbe:
    """Snapshot needed to finish an upstream-style EXPLORE update."""

    similarity: float
    embedding_id: int
    cached_response: str
    cached_id_set: int


class _ThresholdColdStartBayesian:
    """Permit verified-policy exploitation before upstream's six observations.

    Upstream metadata starts with two synthetic anchor observations and its
    Bayesian algorithm hard-codes a six-observation minimum.  This adapter keeps
    the upstream algorithm unchanged once it is ready, but uses the configured
    cosine threshold during cold start.  Setting ``minimum_observations`` to six
    reproduces upstream behavior.
    """

    _UPSTREAM_MIN_OBSERVATIONS = 6

    def __init__(
        self,
        delegate: Any,
        *,
        threshold: float,
        minimum_observations: int,
    ) -> None:
        self._delegate = delegate
        self.threshold = threshold
        self.minimum_observations = minimum_observations

    def select_action(self, similarity_score: float, metadata: Any) -> Any:
        native_action = self._delegate.select_action(
            similarity_score=similarity_score,
            metadata=metadata,
        )
        observation_count = len(getattr(metadata, "observations", ()))
        if (
            observation_count < self._UPSTREAM_MIN_OBSERVATIONS
            and observation_count >= self.minimum_observations
            and similarity_score >= self.threshold
        ):
            return type(native_action).EXPLOIT
        return native_action

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)


class _LLMBackendInferenceEngine:
    """Adapt AttrSC's ``generate`` API to vCache's judge ``create`` API.

    The official ``LLMComparisonSimilarityEvaluator`` accepts an inference
    engine and issues a separate LLM request that compares the newly generated
    response with the nearest cached response.  Keeping the adapter here lets
    callers reuse any existing AttrSC-compatible LLM backend for that role.
    """

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self._lock = Lock()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.last_usage: dict[str, int] = {}

    def create(self, prompt: str, system_prompt: str | None = None) -> str:
        response = self.llm.generate(
            prompt,
            system=system_prompt,
            temperature=0.0,
        )
        text = getattr(response, "text", response)
        if not isinstance(text, str):
            raise TypeError("vCache judge LLM must return text or expose a string .text")

        raw_usage = getattr(response, "usage", None) or {}
        usage = {
            "prompt_tokens": int(raw_usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(raw_usage.get("completion_tokens", 0) or 0),
        }
        with self._lock:
            self.calls += 1
            self.prompt_tokens += usage["prompt_tokens"]
            self.completion_tokens += usage["completion_tokens"]
            self.last_usage = usage
        return text

    @property
    def usage(self) -> dict[str, int]:
        with self._lock:
            return {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
            }

    @property
    def latest_usage(self) -> dict[str, int]:
        with self._lock:
            return dict(self.last_usage)


class VCacheWrapper:
    """Semantic cache backed by vCache with a local sentence-transformers encoder.

    Args:
        capacity:   Maximum number of entries.  0 = unlimited (NoEvictionPolicy).
                    Positive value uses FIFOEvictionPolicy(max_size=capacity) to
                    match GPTCacheWrapper's capacity semantics.
        policy:     'verified' for VerifiedDecisionPolicy (default),
                    'static' for BenchmarkStaticDecisionPolicy.
        delta:      Error-rate bound for 'verified' policy (default 0.02 → ≤2% FP).
        threshold:  Cosine threshold for 'static' policy (default 0.85).
        model_name: Sentence-transformers model for local embeddings.
        comparison: 'string' compares normalized answers, matching upstream's
                    classification setup; 'benchmark' compares ``id_set`` labels,
                    matching upstream's SemBenchmark Arena/Search setup; 'llm'
                    uses upstream's official LLM-as-judge evaluator on EXPLORE.
        judge_llm:  AttrSC-compatible LLM backend used only when
                    ``comparison='llm'``. The judge receives the new and cached
                    answers in a separate request; it does not receive the input
                    query.
        minimum_observations_to_exploit: Number of per-entry observations needed
                    before the cold-start similarity fallback may exploit. The
                    default 0 removes the upstream six-observation prerequisite;
                    set 6 to reproduce upstream cold-start behavior.
    """

    def __init__(
        self,
        capacity: int = 500,
        policy: str = "verified",
        delta: float = 0.02,
        threshold: float = 0.85,
        model_name: str = "BAAI/bge-base-en-v1.5",
        comparison: str = "string",
        judge_llm: Any | None = None,
        minimum_observations_to_exploit: int = 0,
    ) -> None:
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        if policy not in {"verified", "static"}:
            raise ValueError("policy must be 'verified' or 'static'")
        if not 0.0 < delta < 1.0:
            raise ValueError("delta must be between 0 and 1")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if comparison not in {"string", "benchmark", "llm"}:
            raise ValueError("comparison must be 'string', 'benchmark', or 'llm'")
        if comparison == "llm" and judge_llm is None:
            raise ValueError("comparison='llm' requires judge_llm")
        if minimum_observations_to_exploit < 0:
            raise ValueError("minimum_observations_to_exploit must be non-negative")

        self.capacity = capacity
        self.policy_type = policy
        self.delta = delta
        self.threshold = threshold
        self.model_name = model_name
        self.comparison = comparison
        self.judge_llm = judge_llm
        self.minimum_observations_to_exploit = minimum_observations_to_exploit

        self._text_enc = None   # lazy-loaded sentence-transformers model
        self._vcache = None
        self._emb_engine = None
        self._inf_engine = None
        self._judge_engine: _LLMBackendInferenceEngine | None = None

        self.hits = 0
        self.misses = 0
        self.inserts = 0
        self._last_verified_probe: _VerifiedProbe | None = None

        self._build_vcache()

    # ── private ──────────────────────────────────────────────────────────────

    def _load_encoder(self):
        if self._text_enc is None:
            from attrsc.encoders.text_encoder import TextEncoder
            self._text_enc = TextEncoder(
                model_name=self.model_name,
                normalize=True,
                device="cpu",
            )
        return self._text_enc

    def _encode(self, text: str) -> list[float]:
        enc = self._load_encoder()
        emb = enc.encode([text])[0]
        return [float(value) for value in emb]

    def _build_vcache(self) -> None:
        # These are the public exports used by upstream's advanced configuration
        # example. Keeping all integration at this surface makes API drift visible.
        from vcache import (
            BenchmarkComparisonSimilarityEvaluator,
            BenchmarkEmbeddingEngine,
            BenchmarkInferenceEngine,
            BenchmarkStaticDecisionPolicy,
            FIFOEvictionPolicy,
            HNSWLibVectorDB,
            InMemoryEmbeddingMetadataStorage,
            LLMComparisonSimilarityEvaluator,
            NoEvictionPolicy,
            StringComparisonSimilarityEvaluator,
            VCache,
            VCacheConfig,
            VerifiedDecisionPolicy,
        )

        emb_engine = BenchmarkEmbeddingEngine()
        emb_engine.next_embedding = None
        inf_engine = BenchmarkInferenceEngine()
        inf_engine.next_response = None

        if self.capacity > 0:
            # vCache evicts when size >= int(max_size * watermark). Use
            # max_size=capacity+1 so the cache can hold exactly `capacity`
            # entries, and the next insert evicts one oldest entry back to budget.
            eviction_max_size = self.capacity + 1
            eviction = FIFOEvictionPolicy(
                max_size=eviction_max_size,
                watermark=1.0,
                eviction_percentage=1.0 / eviction_max_size,
            )
        else:
            eviction = NoEvictionPolicy()

        if self.comparison == "benchmark":
            similarity_evaluator = BenchmarkComparisonSimilarityEvaluator()
        elif self.comparison == "llm":
            self._judge_engine = _LLMBackendInferenceEngine(self.judge_llm)
            similarity_evaluator = LLMComparisonSimilarityEvaluator(
                inference_engine=self._judge_engine,
            )
        else:
            similarity_evaluator = StringComparisonSimilarityEvaluator()

        cfg = VCacheConfig(
            inference_engine=inf_engine,
            embedding_engine=emb_engine,
            vector_db=HNSWLibVectorDB(),
            embedding_metadata_storage=InMemoryEmbeddingMetadataStorage(),
            eviction_policy=eviction,
            similarity_evaluator=similarity_evaluator,
        )

        if self.policy_type == "verified":
            pol = VerifiedDecisionPolicy(delta=self.delta)
            pol.bayesian = _ThresholdColdStartBayesian(
                pol.bayesian,
                threshold=self.threshold,
                minimum_observations=self.minimum_observations_to_exploit,
            )
        else:
            pol = BenchmarkStaticDecisionPolicy(threshold=self.threshold)

        self._vcache = VCache(config=cfg, policy=pol)
        self._emb_engine = emb_engine
        self._inf_engine = inf_engine

    def _require_policy(self, expected: str) -> Any:
        if self.policy_type != expected:
            raise RuntimeError(f"operation requires the {expected!r} vCache policy")
        return self._vcache.vcache_policy

    def _set_inference_response(
        self,
        answer: str,
        generation_cost: float | None,
    ) -> None:
        if generation_cost is None:
            self._inf_engine.set_next_response(answer)
        else:
            self._inf_engine.set_next_response(answer, cost=generation_cost)

    @staticmethod
    def _add_to_cache(
        cache: Any,
        query: str,
        answer: str,
        id_set: int,
        generation_cost: float | None,
    ) -> None:
        kwargs = {
            "prompt": query,
            "response": answer,
            "id_set": id_set,
        }
        if generation_cost is not None:
            kwargs["cost"] = generation_cost
        cache.add(**kwargs)

    def _shutdown_vcache(self) -> None:
        """Release worker pools owned by upstream policy and eviction objects."""
        if self._vcache is None:
            return

        policy = self._vcache.vcache_policy
        shutdown_policy = getattr(policy, "shutdown", None)
        if callable(shutdown_policy):
            shutdown_policy()

        eviction = self._vcache.vcache_config.eviction_policy
        shutdown_eviction = getattr(eviction, "shutdown", None)
        # Upstream NoEvictionPolicy intentionally skips EvictionPolicy.__init__,
        # so it inherits shutdown() without owning the fields that method uses.
        if callable(shutdown_eviction) and hasattr(eviction, "_is_shutdown"):
            shutdown_eviction()

    # ── public interface ──────────────────────────────────────────────────────

    def insert(
        self,
        query: str,
        answer: str,
        *,
        id_set: int = -1,
        generation_cost: float | None = None,
    ) -> None:
        """Insert a query→answer pair.  Acts as a cache miss for new queries.

        For near-duplicate queries vCache may exploit the existing entry rather
        than inserting a new one, so size may not grow on every insert call.
        """
        emb = self._encode(query)
        self._emb_engine.set_next_embedding(emb)
        self._set_inference_response(answer, generation_cost)
        self._vcache.infer_with_cache_info(prompt=query, id_set=id_set)
        self.inserts += 1

    def force_insert(
        self,
        query: str,
        answer: str,
        *,
        id_set: int = -1,
        generation_cost: float | None = None,
    ) -> None:
        """Insert query→answer directly, bypassing vCache's hit/explore decision.

        Used by fair write-back experiments after the real RAG+LLM answer has
        been generated. This keeps vCache's lookup policy intact while ensuring
        test-time cache growth stores the same generated answer type as the other
        baselines.
        """
        emb = self._encode(query)
        self._emb_engine.set_next_embedding(emb)
        cache = self._vcache.vcache_policy.cache
        self._add_to_cache(cache, query, answer, id_set, generation_cost)
        eviction = self._vcache.vcache_config.eviction_policy
        if eviction.ready_to_evict(cache):
            eviction.evict(cache)
        self.inserts += 1

    def lookup(
        self,
        query: str,
        gold_answer: str = _SENTINEL_MISS,
        *,
        id_set: int = -1,
        generation_cost: float | None = None,
    ) -> tuple[str, float] | None:
        """Look up query in cache.

        Returns (cached_answer, 1.0) on cache hit (vCache chose to exploit).
        Returns None on miss or exploration (vCache called LLM).

        NOTE: This method calls infer_with_cache_info which stores the test
        query in the HNSW vector DB on miss (exploration). Use lookup_clean()
        for evaluation where the cache must not be mutated by test queries.

        Args:
            query:       The query to look up.
            gold_answer: The correct answer for this query.  Provided to the
                         BenchmarkInferenceEngine for vCache's online-learning
                         step when the policy decides to explore. If omitted,
                         the wrapper performs a read-only policy lookup and does
                         not train or insert on a miss.
            generation_cost: Optional backend generation cost retained in
                             upstream cache metadata.
            id_set: Ground-truth equivalence-class label used when
                    ``comparison='benchmark'``.
        """
        if gold_answer == _SENTINEL_MISS:
            return (
                self.lookup_verified_readonly(query)
                if self.policy_type == "verified"
                else self.lookup_clean(query)
            )
        emb = self._encode(query)
        self._emb_engine.set_next_embedding(emb)
        self._set_inference_response(gold_answer, generation_cost)

        is_hit, response, _, _ = self._vcache.infer_with_cache_info(
            prompt=query,
            id_set=id_set,
        )

        if is_hit:
            self.hits += 1
            return response, 1.0  # vCache does not expose match score; sentinel used
        else:
            self.misses += 1
            return None

    def lookup_verified_readonly(self, query: str) -> tuple[str, float] | None:
        """Run the verified policy decision without mutating the cache on miss.

        This avoids using benchmark gold labels as generated responses in fair
        write-back experiments. The caller should generate a real answer and
        call write_back_verified_feedback() on miss.
        """
        self._last_verified_probe = None
        emb = self._encode(query)
        self._emb_engine.set_next_embedding(emb)

        policy = self._require_policy("verified")
        knn = policy.cache.get_knn(prompt=query, k=1)
        if not knn:
            self.misses += 1
            return None

        similarity, embedding_id = knn[0]
        try:
            metadata = policy.cache.get_metadata(embedding_id=embedding_id)
        except (KeyError, ValueError):
            self.misses += 1
            return None

        action = policy.bayesian.select_action(
            similarity_score=similarity,
            metadata=metadata,
        )
        self._vcache.vcache_config.eviction_policy.update_eviction_metadata(metadata)

        if getattr(action, "name", "") == "EXPLOIT":
            self.hits += 1
            return metadata.response, float(similarity)

        self._last_verified_probe = _VerifiedProbe(
            similarity=float(similarity),
            embedding_id=embedding_id,
            cached_response=metadata.response,
            cached_id_set=metadata.id_set,
        )
        self.misses += 1
        return None

    def write_back_verified_feedback(
        self,
        query: str,
        answer: str,
        *,
        id_set: int = -1,
        generation_cost: float | None = None,
    ) -> None:
        """Apply verified-policy feedback after a real generated answer.

        Mirrors vCache's EXPLORE update rule without using benchmark gold labels:
        update the nearest entry's observation, and insert the generated answer
        only when the generated answer shows the nearest cached response should
        not have been exploited.
        """
        policy = self._require_policy("verified")
        probe = self._last_verified_probe
        self._last_verified_probe = None
        if not probe:
            self.force_insert(
                query,
                answer,
                id_set=id_set,
                generation_cost=generation_cost,
            )
            return

        # Upstream's background updater fetches the latest object immediately
        # before appending the observation. Do the same so concurrent feedback
        # cannot overwrite observations made after the read-only probe.
        try:
            metadata = policy.cache.get_metadata(embedding_id=probe.embedding_id)
        except (KeyError, ValueError):
            self.force_insert(
                query,
                answer,
                id_set=id_set,
                generation_cost=generation_cost,
            )
            return

        should_have_exploited = policy.similarity_evaluator.answers_similar(
            a=answer,
            b=probe.cached_response,
            id_set_a=id_set,
            id_set_b=probe.cached_id_set,
        )
        try:
            policy.bayesian.add_observation_to_metadata(
                similarity_score=probe.similarity,
                is_correct=should_have_exploited,
                metadata=metadata,
            )
            policy.cache.update_metadata(
                embedding_id=probe.embedding_id,
                embedding_metadata=metadata,
            )
        except (KeyError, ValueError) as exc:
            log.warning("vCache verified feedback update failed: %s", exc)
            self.force_insert(
                query,
                answer,
                id_set=id_set,
                generation_cost=generation_cost,
            )
            return

        if not should_have_exploited:
            self.force_insert(
                query,
                answer,
                id_set=id_set,
                generation_cost=generation_cost,
            )

    def lookup_clean(self, query: str) -> tuple[str, float] | None:
        """Read-only lookup — does NOT mutate the cache (no test-query storage).

        Uses the policy's internal get_knn() + get_metadata() directly, bypassing
        the inference engine and cache.add() path that lookup() triggers on miss.
        Returns (cached_answer, real_cosine_score) on hit, None on miss.

        Use this for static-policy evaluation to prevent test queries from
        contaminating the HNSW index during benchmarking.
        """
        emb = self._encode(query)
        self._emb_engine.set_next_embedding(emb)

        policy = self._require_policy("static")
        knn = policy.cache.get_knn(prompt=query, k=1)

        if not knn:
            self.misses += 1
            return None

        similarity, embedding_id = knn[0]
        if similarity >= self.threshold:
            try:
                metadata = policy.cache.get_metadata(embedding_id=embedding_id)
            except (KeyError, ValueError):
                self.misses += 1
                return None
            self.hits += 1
            return metadata.response, float(similarity)

        self.misses += 1
        return None

    def reset(self) -> None:
        """Clear all entries and reset statistics."""
        self._shutdown_vcache()
        self.hits = 0
        self.misses = 0
        self.inserts = 0
        self._last_verified_probe = None
        self._vcache = None
        self._emb_engine = None
        self._inf_engine = None
        self._judge_engine = None
        self._build_vcache()

    def best_match(self, query: str) -> tuple[str, float] | None:
        """Return the nearest entry and upstream cosine score without mutation."""
        emb = self._encode(query)
        self._emb_engine.set_next_embedding(emb)
        cache = self._vcache.vcache_policy.cache
        knn = cache.get_knn(prompt=query, k=1)
        if not knn:
            return None
        similarity, embedding_id = knn[0]
        try:
            metadata = cache.get_metadata(embedding_id=embedding_id)
        except (KeyError, ValueError):
            return None
        return metadata.response, float(similarity)

    def close(self) -> None:
        """Release upstream background workers owned by this wrapper."""
        self._shutdown_vcache()

    def __enter__(self) -> "VCacheWrapper":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    # ── statistics ────────────────────────────────────────────────────────────

    @property
    def hit_rate(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else 0.0

    @property
    def judge_calls(self) -> int:
        """Number of separate LLM-as-judge requests made for EXPLORE feedback."""
        return self._judge_engine.calls if self._judge_engine is not None else 0

    @property
    def judge_usage(self) -> dict[str, int]:
        """Cumulative token usage from the optional LLM judge."""
        if self._judge_engine is None:
            return {"prompt_tokens": 0, "completion_tokens": 0}
        return self._judge_engine.usage

    @property
    def last_judge_usage(self) -> dict[str, int]:
        """Token usage from the most recently completed LLM judge request."""
        if self._judge_engine is None:
            return {}
        return self._judge_engine.latest_usage

    @property
    def size(self) -> int:
        return int(self._vcache.vcache_policy.cache.vector_db_size())
