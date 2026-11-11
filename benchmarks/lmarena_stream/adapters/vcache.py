"""Synchronous vCache with configurable real-observation gating.

Uses the installed upstream Cache/HNSW/metadata and Bayesian parameter/tau
calculations. It never calls the legacy cosine-fallback wrapper or background
process_request(), and never compares benchmark query IDs as answer labels.
"""

from __future__ import annotations

from copy import copy
from collections import OrderedDict
import hashlib
import inspect
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from ..contracts import Candidate, Cost, Decision
from .common import AdapterBase


class OnlineBayesian:
    """Fit only on update; lookup evaluates the fitted upstream statistical rule."""

    def __init__(self, *, delta: float, min_real_observations: int, seed: int):
        from vcache.vcache_policy.strategies.verified import _Algorithm
        if type(min_real_observations) is not int or min_real_observations < 0:
            raise ValueError("min_real_observations must be a nonnegative integer")
        if not 0 < delta < 1:
            raise ValueError("delta must be in (0, 1)")
        self.native = _Algorithm(delta)
        self.minimum = min_real_observations
        self.rng = random.Random(seed)
        self.fitted_counts = {}
        self.fit_calls = 0
        self.fit_iterations = 0
        # Upstream's table starts at n=6; its generic absent-key fallback uses n=48.
        # For newly enabled n=2..5 use the smallest supported n=6 variance instead.
        # This is an explicit low-observation extension, not a new guarantee.
        for n in range(2, 6):
            self.native.variance_map[n] = self.native.variance_map[6]
        path = Path(inspect.getfile(_Algorithm))
        self.source = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def eligible(self, metadata):
        return len(metadata.observations) - 2 >= self.minimum

    def fit(self, metadata):
        key = metadata.embedding_id
        self.fitted_counts.pop(key, None)
        metadata.gamma = metadata.t_hat = metadata.var_t = None
        if not self.eligible(metadata):
            return (), ()
        start = perf_counter()
        values = np.asarray(metadata.observations, dtype=float)
        regression = self.native.logistic_regression
        # A variance/Hessian failure can occur after fitting. Preserve those
        # iterations, while preventing a failed new fit from reusing an old count.
        if hasattr(regression, "n_iter_"):
            del regression.n_iter_
        t_hat, gamma, variance = self.native._estimate_parameters(values[:, 0], values[:, 1])
        self.fit_calls += 1
        valid = t_hat != -1 and all(math.isfinite(value) for value in (t_hat, gamma, variance)) and variance >= 0
        iterations = int(np.sum(getattr(regression, "n_iter_", [0])))
        self.fit_iterations += iterations
        reason = "numerical_failure"
        if valid:
            metadata.t_hat, metadata.gamma, metadata.var_t = t_hat, gamma, variance
            self.fitted_counts[key] = len(metadata.observations)
            reason = "step_cap" if iterations >= self.native.logistic_regression.max_iter else "fit_complete"
        return (Cost("training", calls=1, optimizer_steps=iterations, seconds=perf_counter() - start),), (reason,)

    def exploit(self, similarity: float, metadata) -> bool:
        if not self.eligible(metadata) or self.fitted_counts.get(metadata.embedding_id) != len(metadata.observations):
            return False
        # Native _get_tau sets t_prime: use a shallow copy to keep lookup free of model updates.
        tau = self.native._get_tau(var_t=metadata.var_t, s=round(similarity, 3),
                                   t_hat=metadata.t_hat, metadata=copy(metadata))
        return bool(math.isfinite(tau) and self.rng.uniform(0, 1) > tau)

    def observe(self, similarity: float, equivalent: bool, metadata):
        self.native.add_observation_to_metadata(similarity, equivalent, metadata)
        return self.fit(metadata)


class VCacheOnline(AdapterBase):
    name = "vcache"

    def __init__(self, encoder, *, delta=0.02, min_real_observations=4,
                 synthetic_anchor_count=2, fixed_cosine_fallback=False, capacity=None):
        super().__init__(encoder, capacity=capacity)
        if synthetic_anchor_count != 2 or fixed_cosine_fallback is not False:
            raise ValueError("v2 requires two anchors and forbids fixed-cosine fallback")
        self.delta, self.minimum = delta, min_real_observations

    def _build(self):
        from vcache import BenchmarkEmbeddingEngine, HNSWLibVectorDB, InMemoryEmbeddingMetadataStorage, NoEvictionPolicy, LRUEvictionPolicy
        from vcache.vcache_core.cache.cache import Cache
        from vcache.vcache_core.cache.embedding_store.embedding_store import EmbeddingStore

        class GrowingHNSW(HNSWLibVectorDB):
            def add_at_id(self, embedding, key):
                # Upstream allocates monotonically increasing IDs. Eviction
                # leaves gaps; preserve those IDs when rebuilding/checkpointing.
                self._HNSWLibVectorDB__next_embedding_id = key
                return self.add(embedding)

            def add(self, embedding):
                if self.index is not None and self.embedding_count >= self.max_elements:
                    self.max_elements *= 2
                    self.index.resize_index(self.max_elements)
                return super().add(embedding)

        self.embedding_engine = BenchmarkEmbeddingEngine()
        self.embedding_engine.next_embedding = None
        self.vector_db = GrowingHNSW(max_capacity=self.capacity or 128)
        self.cache = Cache(embedding_engine=self.embedding_engine,
                           embedding_store=EmbeddingStore(vector_db=self.vector_db,
                                                          embedding_metadata_storage=InMemoryEmbeddingMetadataStorage()),
                           eviction_policy=LRUEvictionPolicy(self.capacity) if self.capacity is not None else NoEvictionPolicy())
        self.gate = OnlineBayesian(delta=self.delta, min_real_observations=self.minimum, seed=self.seed)
        self._origins = {}
        self._vectors = {}  # Original insertion vectors, for deterministic checkpoint reconstruction.
        self._prompts = {}
        self._lru = OrderedDict()
        self._next_entry_id = 0
        self._probe = None
        self.real_observations = 0

    @property
    def size(self):
        return self.cache.vector_db_size()

    def _resident_items(self):
        for key, origin in self._origins.items():
            yield self._prompts[key], self.cache.get_metadata(key).response, origin

    def _make_room(self):
        if self.capacity is None or self.size < self.capacity:
            return ()
        start = perf_counter()
        victim, _ = self._lru.popitem(last=False)
        self.cache.remove(victim)
        for mapping in (self._vectors, self._origins, self._prompts, self.gate.fitted_counts):
            mapping.pop(victim, None)
        # Compact native HNSW rather than accumulating deleted vectors. A
        # canonical live-entry rebuild also makes checkpoint restoration exact.
        self.vector_db.reset()
        for key, vector in self._vectors.items():
            self.vector_db.add_at_id(vector.tolist(), key)
        self.evictions += 1
        return (Cost("reindex", calls=1, seconds=perf_counter() - start),)

    def decide(self, query):
        self._begin(query)
        self._embedding = self.encoder.encode(query.prompt)
        self.embedding_engine.set_next_embedding(self._embedding.tolist())
        self._probe = None
        nearest = self.cache.get_knn(query.prompt, k=1)
        if not nearest:
            return self._finish_decision(Decision("miss"))
        similarity, key = nearest[0]
        metadata = self.cache.get_metadata(key)
        candidate = Candidate(f"vcache:{key}", metadata.response, self._origins[key])
        exploit = self.gate.exploit(similarity, metadata)
        self._probe = (similarity, key, candidate)
        return self._finish_decision(Decision("hit" if exploit else "miss", candidate))

    def update(self, event):
        self._begin_update(event)
        costs, reasons = (), ()
        admissions = 0
        if self._probe is not None and self.capacity is not None:
            key = self._probe[1]
            self._lru.move_to_end(key)
        if event.decision.kind == "miss":
            insert = self._probe is None
            if self._probe is not None:
                similarity, key, candidate = self._probe
                observation = event.feedback.observation
                if observation is None or observation.candidate != candidate:
                    raise ValueError("vCache requires feedback for exactly its pending candidate")
                metadata = self.cache.get_metadata(key)
                costs, reasons = self.gate.observe(similarity, observation.equivalent, metadata)
                self.cache.update_metadata(key, metadata)
                self.real_observations += 1
                insert = not observation.equivalent
            if insert:
                costs += self._make_room()
                self.embedding_engine.set_next_embedding(self._embedding.tolist())
                self.vector_db._HNSWLibVectorDB__next_embedding_id = self._next_entry_id
                key = self.cache.add(event.query.prompt, event.feedback.canonical_answer, id_set=-1)
                self._next_entry_id = key + 1
                self._vectors[key] = self._embedding
                self._origins[key] = event.query.query_id
                self._prompts[key] = event.query.prompt
                if self.capacity is not None:
                    self._lru[key] = None
                self._remember(event.query, event.feedback.canonical_answer)
                metadata = self.cache.get_metadata(key)
                new_costs, new_reasons = self.gate.fit(metadata)
                costs, reasons = costs + new_costs, reasons + new_reasons
                self.cache.update_metadata(key, metadata)
                admissions = 1
        self._probe = None
        return self._finish_update(admissions=admissions, anchors=2 * admissions, costs=costs, stop_reasons=reasons)

    def diagnostics(self):
        return {**super().diagnostics(), "min_real_observations": self.minimum,
                "min_total_observations": self.minimum + 2, "fixed_cosine_fallback": False,
                "real_observations": self.real_observations, "synthetic_anchors": 2 * self.size,
                "fit_calls": self.gate.fit_calls, "fit_iterations": self.gate.fit_iterations,
                "native_bayesian_source": self.gate.source,
                "small_n_variance": "n=2..5 uses native n=6 table value; no low-n guarantee claimed",
                "hnsw_allocated_slots": self.vector_db.max_elements}
