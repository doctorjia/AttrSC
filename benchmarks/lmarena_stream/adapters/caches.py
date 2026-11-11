"""AttrSC and existing local cache wrappers under the P2 online protocol."""

from __future__ import annotations

from ..contracts import Candidate, Decision
from .common import AdapterBase, MeteredLLM


class GPTCacheOnline(AdapterBase):
    name = "gptcache"
    eviction_policy = "fifo"

    def __init__(self, encoder, *, cosine_threshold=0.85, capacity=None):
        super().__init__(encoder, capacity=capacity)
        self.threshold = cosine_threshold

    def _build(self):
        from baseline.cache.semantic import SemanticCache
        self.cache = SemanticCache(capacity=self.capacity if self.capacity is not None else float("inf"),
                                   threshold=self.threshold)

    @property
    def size(self):
        return len(self.cache._answers)

    def _resident_items(self):
        for query, answer in zip(self.cache._queries, self.cache._answers):
            yield query, answer, self._query_origins[query]

    def decide(self, query):
        self._begin(query)
        self._embedding = self.encoder.encode(query.prompt)
        answer = self.cache.lookup(query.prompt, self._embedding)
        return self._finish_decision(Decision("miss") if answer is None else Decision("hit", self._candidate(answer)))

    def update(self, event):
        self._begin_update(event)
        admitted = int(event.decision.kind == "miss")
        if admitted:
            answer = event.feedback.canonical_answer
            before = self.size
            self.cache.insert(event.query.prompt, self._embedding, answer)
            self.evictions += before + 1 - self.size
            self._remember(event.query, answer)
        return self._finish_update(admissions=admitted)


class CortexOnline(GPTCacheOnline):
    name = "cortex"

    def __init__(self, encoder, *, judge_llm, cosine_threshold=0.85, capacity=None):
        super().__init__(encoder, cosine_threshold=cosine_threshold, capacity=capacity)
        self.judge = MeteredLLM(judge_llm, "judge")

    def _build(self):
        from baseline.cortex import CortexWrapper
        self.cache = CortexWrapper(capacity=self.capacity if self.capacity is not None else float("inf"), sim_threshold=self.threshold,
                                   sentence_model=self.encoder, judge_llm=self.judge)

    @property
    def size(self):
        return self.cache.size

    def _resident_items(self):
        for _, query, answer in self.cache._store:
            yield query, answer, self._query_origins[query]

    def decide(self, query):
        self._begin(query)
        result = self.cache.lookup(query.prompt)
        answer = result[0] if result else None
        decision = Decision("hit", self._candidate(answer)) if answer else Decision("miss")
        # Nongold judge calls do not authorize evaluator feedback on a HIT.
        return self._finish_decision(decision, self.judge.drain())

    def update(self, event):
        self._begin_update(event)
        admitted = int(event.decision.kind == "miss")
        if admitted:
            before = self.size
            self.cache.insert(event.query.prompt, event.feedback.canonical_answer)
            self.evictions += before + 1 - self.size
            self._remember(event.query, event.feedback.canonical_answer)
        return self._finish_update(admissions=admitted)


class AttrSCOnline(GPTCacheOnline):
    name = "attrsc"
    eviction_policy = "lookup_aligned"

    def __init__(self, encoder, *, cosine_threshold=0.85, decomposer=None, capacity=None):
        super().__init__(encoder, cosine_threshold=cosine_threshold, capacity=capacity)
        self.decomposer = decomposer

    def _build(self):
        from attrsc.cache.attrsc import AttrSC
        from attrsc.decompose.rule_based import RuleBasedDecomposer
        self.decomposer = self.decomposer if self.decomposer is not None else RuleBasedDecomposer()
        self.cache = AttrSC(max_capacity=self.capacity if self.capacity is not None else float("inf"),
                            missing_attribute_policy="compatible", gate_profile="typed")
        self._origins = {}

    @property
    def size(self):
        return len(self.cache.entries)

    def _resident_items(self):
        for key, entry in self.cache.entries.items():
            yield entry.query, entry.answer, self._origins[key]

    def decide(self, query):
        from attrsc.cache.attrsc import LookupState
        self._begin(query)
        self._decomposition = self.decomposer(query.prompt)
        self._embedding = self.encoder.encode(query.prompt)
        result = self.cache.lookup_two_tier(self._decomposition.sub_goals, self._embedding,
                                            cosine_threshold=self.threshold,
                                            test_content_tokens=self._decomposition.content_tokens)
        if result.state == LookupState.ALL and result.chosen_entries:
            entry = result.chosen_entries[0]
            decision = Decision("hit", Candidate(entry.entry_id, entry.answer, self._origins[entry.entry_id]))
        else:
            decision = Decision("miss")
        return self._finish_decision(decision)

    def update(self, event):
        from attrsc.pipeline import build_cache_entry
        self._begin_update(event)
        admitted = int(event.decision.kind == "miss")
        if admitted:
            entry = build_cache_entry(event.query.prompt, self._decomposition, event.feedback.canonical_answer,
                                      self._embedding)
            entry.entry_id = f"attrsc:{event.query.query_id}"
            before = self.size
            self.cache.insert(entry)
            self.evictions += before + 1 - self.size
            self._origins[entry.entry_id] = event.query.query_id
            self._origins = {key: origin for key, origin in self._origins.items() if key in self.cache.entries}
            self._remember(event.query, entry.answer)
        return self._finish_update(admissions=admitted)


class KritesOnline(AdapterBase):
    name = "krites"
    eviction_policy = "fifo"

    def __init__(self, encoder, *, judge_llm, cosine_threshold=0.85, grey_zone_width=0.03,
                 static_prefix_requests=512, capacity=None):
        super().__init__(encoder, capacity=capacity)
        if static_prefix_requests < 0:
            raise ValueError("static prefix must be nonnegative")
        self.threshold, self.width, self.prefix = cosine_threshold, grey_zone_width, static_prefix_requests
        self.judge = MeteredLLM(judge_llm, "judge")

    def _build(self):
        from baseline.krites import KritesWrapper
        self.cache = KritesWrapper(capacity=self.capacity if self.capacity is not None else float("inf"), threshold=self.threshold,
                                   sigma_min=self.threshold - self.width, sentence_model=self.encoder)

    @property
    def size(self):
        return self.cache.size

    def _resident_items(self):
        for _, query, answer in (*self.cache._static, *self.cache._dynamic):
            yield query, answer, self._query_origins[query]

    def decide(self, query):
        self._begin(query)
        self._lookup = self.cache.lookup(query.prompt)
        decision = (Decision("hit", self._candidate(self._lookup.answer)) if self._lookup.hit else Decision("miss"))
        return self._finish_decision(decision)

    def update(self, event):
        self._begin_update(event)
        admitted = 0
        if event.decision.kind == "miss":
            query, answer = event.query, event.feedback.canonical_answer
            before = self.size
            if query.position < self.prefix and (self.capacity is None or len(self.cache._static) < self.capacity):
                self.cache.insert_static(query.prompt, answer)
                if self.capacity is not None:
                    # The native budget covers only the dynamic tier; reserve
                    # the occupied static slots within the shared total budget.
                    self.cache.capacity = self.capacity - len(self.cache._static)
            else:
                self.cache.insert_dynamic(query.prompt, answer)
            self._remember(query, answer)
            admitted += 1
            if query.position >= self.prefix and self._lookup.grey_zone:
                cached_q, cached_a = self._lookup.static_candidate
                before_promotions = self.cache.promotions
                # Preserve the wrapper's append-style promotion, including its second dynamic entry.
                self.cache.verify_and_promote(query.prompt, cached_q, cached_a, self.judge)
                if self.cache.promotions > before_promotions:
                    self._remember(query, cached_a)
                    admitted += 1
            self.evictions += before + admitted - self.size
        return self._finish_update(admissions=admitted, costs=self.judge.drain())

    def diagnostics(self):
        return {**super().diagnostics(), "static_entries": len(self.cache._static),
                "dynamic_entries": len(self.cache._dynamic), "promotions": self.cache.promotions}


class GenCacheOnline(AdapterBase):
    name = "gencache"
    eviction_policy = "fifo"

    def __init__(self, encoder, *, codegen_llm, valid_llm=None, prompt_sim=0.8, output_sim=0.75,
                 min_examples=4, validation_threshold=0.5, max_reflections=3,
                 codegen_model="qwen3.5:9b", codegen_max_new_tokens=2048, capacity=None):
        super().__init__(encoder, capacity=capacity)
        if getattr(codegen_llm, "model_id", codegen_model) != codegen_model:
            raise ValueError("codegen backend model differs from configured codegen_model")
        generation = {"max_tokens": codegen_max_new_tokens, "temperature": 0.0}
        self.codegen = MeteredLLM(codegen_llm, "construction", generation)
        self.validator = MeteredLLM(valid_llm if valid_llm is not None else codegen_llm, "construction", generation)
        self.options = dict(prompt_sim=prompt_sim, output_sim=output_sim, min_examples=min_examples,
                            validation_threshold=validation_threshold, max_reflections=max_reflections)
        self.model, self.max_tokens = codegen_model, codegen_max_new_tokens

    def _build(self):
        from baseline.gencache import GenCacheWrapper
        self.cache = GenCacheWrapper(capacity=self.capacity if self.capacity is not None else 0,
                                     sentence_model=self.encoder, codegen_llm=self.codegen,
                                     valid_llm=self.validator, **self.options)

    @property
    def size(self):
        return self.cache.size

    def _resident_items(self):
        for entries in self.cache._db.clusters.values():
            for _, query, value, _ in entries:
                yield query, value["output"], self._query_origins[query]

    def decide(self, query):
        self._begin(query)
        result = self.cache.lookup(query.prompt)
        if result is None:
            decision = Decision("miss")
        else:
            # Score actual program output; no borrowed exemplar gold/ID label.
            decision = Decision("hit", Candidate(f"gencache:program:{self.cache.last_lookup_cluster_id}", result[0]))
        return self._finish_decision(decision)

    def update(self, event):
        self._begin_update(event)
        before = self.cache.size
        admitted = 0
        if event.decision.kind == "miss":
            # A successful admission may replace an old exemplar at full capacity.
            old_order = tuple(self.cache._order)
            self.cache.insert(event.query.prompt, event.feedback.canonical_answer)
            admitted = int(tuple(self.cache._order) != old_order)
            self.evictions += before + admitted - self.size
            if admitted:
                self._remember(event.query, event.feedback.canonical_answer)
        # Program subprocess/validation time is already in update wall time. LLM work is separately metered.
        costs = self.codegen.drain() + self.validator.drain()
        return self._finish_update(admissions=admitted, costs=costs)

    def diagnostics(self):
        return {**super().diagnostics(), "programs": self.cache.n_programs,
                "codegen_calls": self.cache.codegen_calls, "validation_calls": self.cache.validation_calls}
