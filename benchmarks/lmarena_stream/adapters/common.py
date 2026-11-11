"""Shared metering and causal guards for the six streaming adapters."""

from __future__ import annotations

from collections import OrderedDict
import resource
import sys
from time import perf_counter

import numpy as np

from ..contracts import Cost, CurrentQuery, Decision, Memory, PolicyStep, Update, UpdateReport


class MeteredEncoder:
    """Bounded memoization of texts actually supplied to this adapter, never a dataset map."""

    def __init__(self, encoder, max_items: int = 4096, *, normalize=True):
        self.encoder = encoder
        self.max_items = max_items
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.calls = 0
        self.seconds = 0.0
        self.dim = 0
        self.normalize = normalize

    def encode(self, texts, **_kwargs):
        if not isinstance(texts, str):
            return np.stack([self.encode(text) for text in texts])
        if texts not in self.cache:
            start = perf_counter()
            vector = np.array(self.encoder.encode(texts), dtype=np.float32, copy=True)
            if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
                raise ValueError("invalid policy embedding")
            norm = np.linalg.norm(vector)
            if not np.isfinite(norm) or norm == 0 or (self.dim and len(vector) != self.dim):
                raise ValueError("invalid policy embedding norm/dimensions")
            if self.normalize:
                vector /= norm
            vector.setflags(write=False)
            self.dim = len(vector)
            self.calls += 1
            self.seconds += perf_counter() - start
            self.cache[texts] = vector
            if len(self.cache) > self.max_items:
                self.cache.popitem(last=False)
        self.cache.move_to_end(texts)
        return self.cache[texts]

    def drain(self):
        costs = (Cost("embedding", calls=self.calls, seconds=self.seconds),) if self.calls else ()
        self.calls, self.seconds = 0, 0.0
        return costs


class MeteredLLM:
    """Account every call, including responses subsequently rejected by GenCache."""

    def __init__(self, backend, category: str, generation_kwargs=None):
        if backend is None:
            raise ValueError(f"{category} LLM backend is required; no implicit judge/codegen ablation")
        self.backend = backend
        self.category = category
        self.generation_kwargs = dict(generation_kwargs or {})
        self.costs = []
        self.failure = None

    def generate(self, *args, **kwargs):
        start = perf_counter()
        try:
            response = self.backend.generate(*args, **{**self.generation_kwargs, **kwargs})
            usage = response.usage or {}
            values = [usage.get("prompt_tokens"), usage.get("completion_tokens")]
            if any(type(value) is not int or value < 0 for value in values) or sum(values) == 0:
                raise ValueError("LLM backend must supply actual nonzero token usage")
            self.costs.append(Cost(self.category, calls=1, input_tokens=values[0], output_tokens=values[1],
                                   seconds=perf_counter() - start))
            return response
        except Exception as exc:
            self.failure = exc
            raise

    def drain(self):
        if self.failure is not None:
            raise RuntimeError("LLM call/accounting failed; run cannot be ranked") from self.failure
        costs, self.costs = tuple(self.costs), []
        return costs


class AdapterBase:
    eviction_policy = "lru"

    def __init__(self, encoder, *, capacity=None):
        if capacity is not None and (type(capacity) is not int or capacity < 1):
            raise ValueError("capacity must be a positive integer or None")
        self.capacity = capacity
        self.evictions = 0
        self.encoder = MeteredEncoder(encoder)
        self._initialized = False
        self._position = 0
        self._query = None
        self._decision = None
        self._answers = {}
        self._query_origins = {}
        self._answer_bytes = 0

    def initialize(self, seed):
        if self._initialized:
            raise RuntimeError("adapter is single-use; create a fresh instance for every run")
        self._initialized = True
        self.seed = seed
        self._build()
        return UpdateReport(memory=self._memory())

    def _begin(self, query: CurrentQuery):
        if not self._initialized or self._query is not None or query.position != self._position:
            raise RuntimeError("decide requires the next query after the previous update")
        self._query = query

    def _finish_decision(self, decision: Decision, costs=()):
        self._decision = decision
        return PolicyStep(decision, tuple(costs) + self.encoder.drain())

    def _begin_update(self, event: Update):
        if event.query != self._query or event.decision != self._decision:
            raise RuntimeError("stale or mismatched online feedback")
        if event.decision.kind == "miss" and (event.feedback is None or event.feedback.reason != "miss"):
            raise ValueError("MISS update requires authorized canonical feedback")
        if event.decision.kind == "hit" and event.feedback is not None:
            raise ValueError("these adapters do not request gold-access inline verification")

    def _finish_update(self, *, admissions=0, anchors=0, costs=(), stop_reasons=()):
        if self.capacity is not None and self.size > self.capacity:
            raise RuntimeError("cache exceeded its registered entry capacity")
        if self.capacity is not None:
            records = list(self._resident_items())
            self._query_origins = {q: origin for q, _, origin in records}
            self._answers = {}
            for _, answer, origin in records:
                self._answers.setdefault(answer, (f"{self.name}:{origin}", origin))
            self._answer_bytes = sum(len(answer.encode("utf-8")) for _, answer, _ in records)
            if hasattr(self, "paper_origins"):
                self.paper_origins = dict(self._query_origins)
        self._query = self._decision = None
        self._position += 1
        return UpdateReport(tuple(costs) + self.encoder.drain(), admissions, anchors, tuple(stop_reasons),
                            self._memory())

    def _remember(self, query, answer):
        self._query_origins[query.prompt] = query.query_id
        self._answers.setdefault(answer, (f"{self.name}:{query.query_id}", query.query_id))
        self._answer_bytes += len(answer.encode("utf-8"))

    def _resident_items(self):
        """Yield resident (prompt, answer, origin) records after native eviction."""
        raise NotImplementedError

    def _candidate(self, answer):
        from ..contracts import Candidate
        entry_id, origin = self._answers[answer]
        return Candidate(entry_id, answer, origin)

    def _memory(self):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = int(rss * (1024 if sys.platform != "darwin" else 1))
        return Memory(entries=self.size, answer_bytes=self._answer_bytes, peak_rss_bytes=rss_bytes)

    def diagnostics(self):
        return {"method": self.name, "entries": self.size, "capacity": self.capacity,
                "eviction": self.eviction_policy if self.capacity is not None else "none",
                "evictions": self.evictions,
                "embedding_memo_bytes": sum(vector.nbytes for vector in self.encoder.cache.values())}

    def close(self):
        """Adapters own no asynchronous training workers or files."""
