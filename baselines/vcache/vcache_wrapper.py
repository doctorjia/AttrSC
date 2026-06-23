"""VCache wrapper for use in AttrSC experiments.

VCache (Verified Cache) is an adaptive semantic cache with formal error-rate guarantees.
Unlike GPTCache's static cosine threshold, vCache maintains a per-entry logistic
regression model Pr(correct|sim) = σ(γ(s-t)) that is updated online from LLM feedback,
enabling formal bounds on the false-positive rate (user-specified δ).

Reference: "vCache: Verified Semantic Cache with Formal Guarantees"
           https://openreview.net/pdf?id=zF0A0xw3HZ

This wrapper integrates vCache into the AttrSC experiment framework:
  - Uses a local sentence-transformers model (BAAI/bge-base-en-v1.5) for embeddings,
    matching our other experiment configs and avoiding OpenAI API costs.
  - Injects pre-computed embeddings and pre-set responses via BenchmarkEmbeddingEngine
    and BenchmarkInferenceEngine — no live LLM calls during warmup/test.
  - Exposes insert/lookup/reset interface mirroring GPTCacheWrapper.

Policy options:
  'verified' (default): VerifiedDecisionPolicy(delta) — true vCache.
      Per-entry sigmoid model updated online. Needs ≥6 observations per entry to
      stop always exploring. Provides formal error-rate guarantee: FP rate ≤ δ.
  'static': BenchmarkStaticDecisionPolicy(threshold) — vCache infrastructure
      (HNSW vector DB) with a fixed cosine threshold, equivalent to GPTCache.

Warmup/test protocol:
  1. Warmup: call insert(query, gold_answer) for each original question.
     vCache sees it as a miss, stores the embedding + gold_answer.
  2. Test: call lookup(query, gold_answer) for each paraphrase.
     - EXPLOIT (cache hit): vCache returns cached answer without calling "LLM".
     - EXPLORE / MISS: vCache calls the BenchmarkInferenceEngine (returning gold_answer),
       updates the per-entry model (for 'verified') and returns is_hit=False.

Note on 'verified' mode and hit rate: vCache needs ≥6 observations per entry before
it can exploit confidently. With only 20 test paraphrases per question the first 6 will
always explore (is_hit=False). This is correct vCache behaviour and reflects the ramp-up
cost of online learning. For large-scale deployments (many queries per topic) vCache's
hit rate converges well above GPTCache's at the same error bound.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

_SENTINEL_MISS = "__VCACHE_MISS__"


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
    """

    def __init__(
        self,
        capacity: int = 500,
        policy: str = "verified",
        delta: float = 0.02,
        threshold: float = 0.85,
        model_name: str = "BAAI/bge-base-en-v1.5",
    ) -> None:
        self.capacity = capacity
        self.policy_type = policy
        self.delta = delta
        self.threshold = threshold
        self.model_name = model_name

        self._text_enc = None   # lazy-loaded sentence-transformers model
        self._vcache = None
        self._emb_engine = None
        self._inf_engine = None

        self.hits = 0
        self.misses = 0
        self.inserts = 0
        self._last_verified_probe: dict | None = None

        self._build_vcache()

    # ── private ──────────────────────────────────────────────────────────────

    def _load_encoder(self):
        if self._text_enc is None:
            from attrhc.encoders.text_encoder import TextEncoder
            self._text_enc = TextEncoder(
                model_name=self.model_name,
                normalize=True,
                device="cpu",
            )
        return self._text_enc

    def _encode(self, text: str) -> list[float]:
        enc = self._load_encoder()
        emb = enc.encode([text])[0]
        return emb.tolist()

    def _build_vcache(self) -> None:
        from vcache.main import VCache
        from vcache.config import VCacheConfig
        from vcache.vcache_core.cache.embedding_engine.strategies.benchmark import (
            BenchmarkEmbeddingEngine,
        )
        from vcache.inference_engine.strategies.benchmark import (
            BenchmarkInferenceEngine,
        )
        from vcache.vcache_core.cache.embedding_store.vector_db.strategies.hnsw_lib import (
            HNSWLibVectorDB,
        )
        from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage.strategies.in_memory import (
            InMemoryEmbeddingMetadataStorage,
        )
        from vcache.vcache_core.cache.eviction_policy.strategies.no_eviction import (
            NoEvictionPolicy,
        )
        from vcache.vcache_core.cache.eviction_policy.strategies.fifo import (
            FIFOEvictionPolicy,
        )
        from vcache.vcache_core.similarity_evaluator.strategies.string_comparison import (
            StringComparisonSimilarityEvaluator,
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

        cfg = VCacheConfig(
            inference_engine=inf_engine,
            embedding_engine=emb_engine,
            vector_db=HNSWLibVectorDB(),
            embedding_metadata_storage=InMemoryEmbeddingMetadataStorage(),
            eviction_policy=eviction,
            similarity_evaluator=StringComparisonSimilarityEvaluator(),
        )

        if self.policy_type == "verified":
            from vcache.vcache_policy.strategies.verified import VerifiedDecisionPolicy
            pol = VerifiedDecisionPolicy(delta=self.delta)
        else:
            from vcache.vcache_policy.strategies.benchmark_static import (
                BenchmarkStaticDecisionPolicy,
            )
            pol = BenchmarkStaticDecisionPolicy(threshold=self.threshold)

        self._vcache = VCache(config=cfg, policy=pol)
        self._emb_engine = emb_engine
        self._inf_engine = inf_engine

    # ── public interface ──────────────────────────────────────────────────────

    def insert(self, query: str, answer: str) -> None:
        """Insert a query→answer pair.  Acts as a cache miss for new queries.

        For near-duplicate queries vCache may exploit the existing entry rather
        than inserting a new one, so size may not grow on every insert call.
        """
        emb = self._encode(query)
        self._emb_engine.set_next_embedding(emb)
        self._inf_engine.set_next_response(answer)
        self._vcache.infer_with_cache_info(prompt=query)
        self.inserts += 1

    def force_insert(self, query: str, answer: str) -> None:
        """Insert query→answer directly, bypassing vCache's hit/explore decision.

        Used by fair write-back experiments after the real RAG+LLM answer has
        been generated. This keeps vCache's lookup policy intact while ensuring
        test-time cache growth stores the same generated answer type as the other
        baselines.
        """
        emb = self._encode(query)
        self._emb_engine.set_next_embedding(emb)
        cache = self._vcache.vcache_policy.cache
        cache.add(prompt=query, response=answer, id_set=-1)
        eviction = self._vcache.vcache_config.eviction_policy
        if eviction.ready_to_evict(cache):
            eviction.evict(cache)
        self.inserts += 1

    def lookup(
        self,
        query: str,
        gold_answer: str = _SENTINEL_MISS,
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
                         step when the policy decides to explore.  Pass an empty
                         string or omit to use a sentinel (the sentinel will be
                         stored in the cache if exploration fires, which degrades
                         accuracy — only omit for 'static' policy or for pure
                         hit/miss measurement).
        """
        answer_for_engine = gold_answer if gold_answer != _SENTINEL_MISS else ""
        emb = self._encode(query)
        self._emb_engine.set_next_embedding(emb)
        self._inf_engine.set_next_response(answer_for_engine)

        is_hit, response, _, _ = self._vcache.infer_with_cache_info(prompt=query)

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

        policy = self._vcache.vcache_policy
        knn = policy.cache.get_knn(prompt=query, k=1)
        if not knn:
            self.misses += 1
            return None

        similarity, embedding_id = knn[0]
        try:
            metadata = policy.cache.get_metadata(embedding_id=embedding_id)
        except Exception:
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

        self._last_verified_probe = {
            "similarity": float(similarity),
            "embedding_id": embedding_id,
            "metadata": metadata,
        }
        self.misses += 1
        return None

    def write_back_verified_feedback(self, query: str, answer: str) -> None:
        """Apply verified-policy feedback after a real generated answer.

        Mirrors vCache's EXPLORE update rule without using benchmark gold labels:
        update the nearest entry's observation, and insert the generated answer
        only when the generated answer shows the nearest cached response should
        not have been exploited.
        """
        if not answer:
            return
        policy = self._vcache.vcache_policy
        probe = self._last_verified_probe
        self._last_verified_probe = None
        if not probe:
            self.force_insert(query, answer)
            return

        metadata = probe["metadata"]
        similarity = probe["similarity"]
        embedding_id = probe["embedding_id"]
        try:
            should_have_exploited = policy.similarity_evaluator.answers_similar(
                a=answer,
                b=metadata.response,
                id_set_a=-1,
                id_set_b=metadata.id_set,
            )
            policy.bayesian.add_observation_to_metadata(
                similarity_score=similarity,
                is_correct=should_have_exploited,
                metadata=metadata,
            )
            policy.cache.update_metadata(
                embedding_id=embedding_id,
                embedding_metadata=metadata,
            )
        except Exception as exc:
            log.warning("vCache verified feedback update failed: %s", exc)
            self.force_insert(query, answer)
            return

        if not should_have_exploited:
            self.force_insert(query, answer)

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

        policy = self._vcache.vcache_policy
        knn = policy.cache.get_knn(prompt=query, k=1)

        if not knn:
            self.misses += 1
            return None

        similarity, embedding_id = knn[0]
        if similarity >= self.threshold:
            metadata = policy.cache.get_metadata(embedding_id=embedding_id)
            self.hits += 1
            return metadata.response, float(similarity)

        self.misses += 1
        return None

    def reset(self) -> None:
        """Clear all entries and reset statistics."""
        self.hits = 0
        self.misses = 0
        self.inserts = 0
        self._vcache = None
        self._emb_engine = None
        self._inf_engine = None
        self._build_vcache()

    def best_match(self, query: str) -> tuple[str, float] | None:
        """Return best matching entry regardless of policy threshold.

        Not supported: vCache does not expose raw similarity scores or a
        below-threshold nearest-neighbour lookup.  Raises NotImplementedError.
        Use lookup() for threshold-gated retrieval.
        """
        raise NotImplementedError(
            "VCacheWrapper does not support best_match(); vCache provides no "
            "raw similarity query.  Use lookup() for hit/miss measurement."
        )

    # ── statistics ────────────────────────────────────────────────────────────

    @property
    def hit_rate(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else 0.0

    @property
    def size(self) -> int:
        try:
            store = self._vcache.vcache_policy.cache.embedding_store
            return store.vector_db.index.get_current_count()
        except Exception:
            try:
                return len(
                    self._vcache.vcache_policy.cache.embedding_store
                    .metadata_storage._storage
                )
            except Exception:
                return self.inserts
