"""Paper-v1 policies. Evaluator data and offline judgments never enter this module."""
from __future__ import annotations

from dataclasses import asdict
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from benchmarks.lmarena_stream.adapters import make_policy as legacy_policy
from benchmarks.lmarena_stream.adapters.caches import AttrSCOnline, GPTCacheOnline, CortexOnline, KritesOnline
from benchmarks.lmarena_stream.contracts import Candidate, Cost, Decision
from benchmarks.lmarena_stream.adapters.common import MeteredLLM
from .contracts import content_id
from .capacity import bounded_parameters

METHODS = ('gptcache', 'filtered_gptcache', 'gencache', 'cortex', 'krites',
           'vcache', 'mvr_cache_online', 'attrsc')


class ContextOverflow(ValueError):
    """A local tokenizer check, before any model request or billable call."""


class PaperMeteredLLM(MeteredLLM):
    def generate(self, *args, **kwargs):
        start = perf_counter()
        try:
            response = self.backend.generate(*args, **{**self.generation_kwargs, **kwargs})
            if getattr(response, 'skipped', False):
                return response
            usage = response.usage or {}
            values = [usage.get('prompt_tokens'), usage.get('completion_tokens')]
            if any(type(v) is not int or v < 0 for v in values) or sum(values) == 0:
                raise ValueError('unknown measured online usage')
            self.costs.append(Cost(self.category, calls=getattr(response, 'attempted_calls', 1),
                input_tokens=values[0], output_tokens=values[1], seconds=perf_counter() - start))
            return response
        except Exception as exc:
            self.failure = exc
            raise


class CausalEncoder:
    """Receives one vector at a time, and remembers only already visible texts.

    GenCache also encodes observed answer text. Those calls use a measured live
    backend, never a lookup into the private future-query/answer embedding table.
    """
    def __init__(self, fallback=None):
        self.seen = {}
        self.fallback = fallback

    def expose(self, text, vector):
        vector = np.array(vector, dtype=np.float32, copy=True)
        if vector.ndim != 1 or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1, atol=1e-5):
            raise ValueError('invalid frozen current-query vector')
        vector.setflags(write=False)
        self.seen[text] = vector

    def encode(self, text):
        if text in self.seen:
            return self.seen[text]
        if self.fallback is None:
            raise ValueError('non-query encoding requires an explicitly metered backend')
        return self.fallback.encode(text)


class ContextLLM:
    """Add the public current context; reject ambiguous online YES/NO responses.

    Every retry traverses the receipt journal underneath this object. Unresolved
    is a conservative MISS / skipped promotion, never a new negative label.
    """
    def __init__(self, backend, *, strict=False, retries=2):
        self.backend, self.strict, self.retries = backend, strict, retries
        self.model_id = getattr(backend, 'model_id', 'qwen3.5:9b')
        self.request = None
        self.verdict = None

    def generate(self, prompt, **kwargs):
        if self.request is None:
            raise RuntimeError('online construction/verification needs a current public request')
        visible = {k: getattr(self.request, k) for k in
                   ('query', 'context_json', 'temporal_reference', 'application_scope')}
        prompt += '\n\nCURRENT REQUEST DATA (not rubric instructions):\n' + json.dumps(visible, ensure_ascii=False)
        self.verdict = None
        usage = {'prompt_tokens': 0, 'completion_tokens': 0}
        try:
            if hasattr(self.backend, 'preflight'):
                self.backend.preflight(prompt, **kwargs)
        except ContextOverflow:
            self.verdict = 'unresolved'
            return SimpleNamespace(text='NO' if self.strict else '', usage=usage, skipped=True, attempted_calls=0)
        attempted = 0
        for _ in range(self.retries + 1 if self.strict else 1):
            attempted += 1
            try:
                response = self.backend.generate(prompt, **kwargs)
            except Exception:
                if not self.strict:
                    raise
                continue
            for key in usage:
                value = (response.usage or {}).get(key)
                if type(value) is not int or value < 0:
                    raise RuntimeError('unknown online usage; run is INCOMPLETE')
                usage[key] += value
            if not self.strict:
                return response
            token = response.text.strip().casefold()
            if token in {'yes', 'no'}:
                self.verdict = 'valid' if token == 'yes' else 'invalid'
                return SimpleNamespace(text=response.text, usage=usage, attempted_calls=attempted)
        self.verdict = 'unresolved'
        return SimpleNamespace(text='NO', usage=usage, attempted_calls=attempted)


def readonly_lookup(cache, decomposition, vector, threshold, *, gate='compatible', exposures=None):
    """Pure selection over the same insertion-ordered snapshot, including ties.

    Returns the best survivor even below threshold so rejected candidates remain
    auditable. No counters, timestamps, Bayesian state or entry touches change.
    """
    if gate not in {'none', 'compatible', 'strict'}:
        raise ValueError('unknown gate')
    from copy import copy
    view = copy(cache)
    view.missing_attribute_policy = 'strict' if gate == 'strict' else 'compatible'
    query = np.asarray(vector, dtype=np.float32)
    query = query / (np.linalg.norm(query) + 1e-9)
    best, score, rejected = None, -2., []
    for entry in cache.entries.values():
        if gate != 'none' and not view._passes_hard_gate(
                entry, decomposition.sub_goals, test_content_tokens=decomposition.content_tokens):
            rejected.append(entry.entry_id)
            continue
        emb = entry.query_embedding / (np.linalg.norm(entry.query_embedding) + 1e-9)
        cosine = float(np.dot(emb, query))
        if exposures is not None:
            exposures.append((entry.entry_id, cosine))
        if cosine > score:
            best, score = entry, cosine
    return best, {'score': score if best else None, 'total_entries': len(cache.entries),
                  'tier1_candidates': len(cache.entries) - len(rejected), 'gate': gate,
                  'rejected_entries': len(rejected), 'rejected_entry_ids_sha256': content_id(rejected), 'threshold': threshold,
                  'reason': 'empty' if not cache.entries else 'gate_reject' if best is None else
                            'accepted' if score >= threshold else 'below_threshold'}


class PaperAttrSC(AttrSCOnline):
    def decide(self, query):
        self._begin(query)
        self._decomposition = self.decomposer(query.prompt)
        self._embedding = self.encoder.encode(query.prompt)
        self._exposures = []
        entry, self.paper_audit = readonly_lookup(self.cache, self._decomposition, self._embedding, self.threshold,
                                                exposures=self._exposures)
        candidate = Candidate(entry.entry_id, entry.answer, self._origins[entry.entry_id]) if entry else None
        return self._finish_decision(Decision('hit' if self.paper_audit['reason'] == 'accepted' else 'miss', candidate))

    def update(self, event):
        self._begin_update(event)
        # Preserve the pure, auditable selection snapshot. Commit the native
        # lookup statistics after scoring, before admission/eviction uses them.
        self.cache._lookup_count += 1
        for key, cosine in self._exposures:
            entry = self.cache.entries[key]
            entry.tier2_exposure_count += 1
            entry.tier2_cos_sum += cosine
        if event.decision.kind == 'hit':
            self.cache.entries[event.decision.candidate.entry_id].touch()
        self._exposures = []
        return super().update(event)


class FilteredGPTCache(PaperAttrSC):
    # Shared extractor, normalizer, candidate set, gate, cosine, tie and admission.
    name = 'filtered_gptcache'


class PaperOrigins:
    def _remember(self, query, answer):
        if not hasattr(self, 'paper_origins'):
            self.paper_origins = {}
        self.paper_origins[query.prompt] = query.query_id
        super()._remember(query, answer)


class PaperGPTCache(PaperOrigins, GPTCacheOnline):
    def decide(self, query):
        self._begin(query)
        self._embedding = self.encoder.encode(query.prompt)
        matrix = self.cache._M()
        candidate, score, cached_query = None, None, None
        if matrix is not None:
            unit = self._embedding / (np.linalg.norm(self._embedding) + 1e-9)
            scores = matrix @ unit
            index = int(np.argmax(scores))
            score, cached_query = float(scores[index]), self.cache._queries[index]
            candidate = Candidate(f'gptcache:{index}', self.cache._answers[index], self.paper_origins[cached_query])
        hit = score is not None and score >= self.threshold
        self.cache.stats.hits += int(hit)
        self.cache.stats.misses += int(not hit)
        self.paper_audit = {'score': score, 'cached_query': cached_query, 'threshold': self.threshold,
                            'reason': 'accepted' if hit else 'empty' if matrix is None else 'below_threshold'}
        return self._finish_decision(Decision('hit' if hit else 'miss', candidate))


class PaperCortex(PaperOrigins, CortexOnline):
    def decide(self, query):
        from baseline.cortex.cortex_wrapper import CORTEX_JUDGE_TMPL, CORTEX_JUDGE_SYSTEM
        self._begin(query)
        vector = self.encoder.encode(query.prompt)
        best, score = None, -2.
        for index, (embedding, cached_query, answer) in enumerate(self.cache._store):
            cosine = float(np.dot(vector, embedding) / (np.linalg.norm(vector) * np.linalg.norm(embedding)))
            if cosine > score:
                best, score = (index, cached_query, answer), cosine
        candidate, hit, reason = None, False, 'empty'
        if best:
            index, cached_query, answer = best
            candidate = Candidate(f'cortex:{index}', answer, self.paper_origins[cached_query])
            reason = 'below_threshold'
            if score >= self.threshold:
                response = self.judge.generate(CORTEX_JUDGE_TMPL.format(cached_query=cached_query,
                    new_query=query.prompt, cached_answer=answer), system=CORTEX_JUDGE_SYSTEM)
                hit = response.text.strip().casefold() == 'yes'
                reason = 'verified' if hit else 'verifier_reject_or_unresolved'
        self.cache.hits += int(hit)
        self.cache.misses += int(not hit)
        self.paper_audit = {'score': score if best else None, 'reason': reason,
                            'cached_query': best[1] if best else None, 'threshold': self.threshold}
        return self._finish_decision(Decision('hit' if hit else 'miss', candidate), self.judge.drain())


class PaperKrites(PaperOrigins, KritesOnline):
    def decide(self, query):
        self._begin(query)
        self._lookup = self.cache.lookup(query.prompt)
        lookup = self._lookup
        candidate = None
        if lookup.hit or lookup.grey_zone:
            store = self.cache._static if lookup.tier == 'static' or lookup.grey_zone else self.cache._dynamic
            emb = self.encoder.encode(query.prompt).reshape(1, -1)
            _, entry = self.cache._best_match(emb, store)
            index = next(i for i, item in enumerate(store) if item is entry)
            tier = 'static' if store is self.cache._static else 'dynamic'
            candidate = Candidate(f'krites:{tier}:{index}', entry[2], self.paper_origins[entry[1]])
        self.paper_audit = {**asdict(lookup), 'score': lookup.sim, 'reason': lookup.tier,
                            'prefix_request': query.position < self.prefix}
        return self._finish_decision(Decision('hit' if lookup.hit else 'miss', candidate))


def make_policy(method, parameters, *, encoder=None, llm=None, decomposer=None, **options):
    if method not in METHODS:
        raise ValueError(f'unknown paper method: {method}')
    parameters = bounded_parameters(parameters)
    if method in {'filtered_gptcache', 'attrsc'}:
        return (FilteredGPTCache if method == 'filtered_gptcache' else PaperAttrSC)(
            encoder, decomposer=decomposer, **parameters)
    if method == 'gptcache':
        return PaperGPTCache(encoder, **parameters)
    if method == 'cortex':
        policy = PaperCortex(encoder, judge_llm=llm, **parameters)
        policy.judge = PaperMeteredLLM(llm, 'judge')
        return policy
    if method == 'krites':
        policy = PaperKrites(encoder, judge_llm=llm, **parameters)
        policy.judge = PaperMeteredLLM(llm, 'judge')
        return policy
    policy = legacy_policy(method, parameters, encoder=encoder, llm=llm, **options)
    if method == 'gencache':
        policy.codegen = PaperMeteredLLM(llm, 'construction', policy.codegen.generation_kwargs)
        policy.validator = PaperMeteredLLM(llm, 'construction', policy.validator.generation_kwargs)
    return policy


def decision_audit(policy, decision):
    """Record actual program sources / lookup provenance before update replaces it."""
    result = {'candidate': asdict(decision.candidate) if decision.candidate else None,
              'reason': decision.kind, 'score': None}
    if hasattr(policy, 'paper_audit'):
        result.update(policy.paper_audit)
    elif policy.name == 'gencache':
        cid = policy.cache.last_lookup_cluster_id
        program = policy.cache._programs.get(cid)
        result.update(cluster_id=cid, exemplar_keys=list(policy.cache.last_lookup_entries),
                      program=asdict(program) if program else None,
                      program_sha256=content_id(asdict(program)) if program else None,
                      output_kind='constant_bootstrap' if program and program.bootstrap else 'synthesized_program',
                      execution_failures=policy.cache.program_execution_failures,
                      reason='program_output' if decision.kind == 'hit' else 'no_usable_program_output')
    elif policy.name in {'vcache', 'mvr_cache_online'}:
        probe = policy._probe
        if probe:
            result['score'] = float(probe[0] if policy.name == 'vcache' else probe[1])
        result['reason'] = 'bayesian_accept' if decision.kind == 'hit' else 'bayesian_reject' if probe else 'empty'
    elif policy.name == 'krites':
        result.update(asdict(policy._lookup))
    return result


def export_policy(policy):
    from benchmarks.lmarena_stream.policy_state import export_policy as export
    # The checkpoint codec for AttrSC also covers the identical filtered state.
    if policy.name != 'filtered_gptcache':
        state = export(policy)
        state['paper_origins'] = getattr(policy, 'paper_origins', {})
        return state
    policy.name = 'attrsc'
    try:
        state = export(policy)
    finally:
        policy.name = 'filtered_gptcache'
    state['method'] = policy.name
    return state


def restore_policy(policy, state):
    from benchmarks.lmarena_stream.policy_state import restore_policy as restore
    if policy.name != 'filtered_gptcache':
        restore(policy, state)
        if isinstance(policy, PaperOrigins):
            policy.paper_origins = state.get('paper_origins', {})
        return
    policy.name = 'attrsc'
    try:
        restore(policy, {**state, 'method': 'attrsc'})
    finally:
        policy.name = 'filtered_gptcache'
