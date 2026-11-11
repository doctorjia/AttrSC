"""Causal MVR-Cache adapter with synchronous, atomic model/index publication."""

from copy import deepcopy
from collections import OrderedDict
from dataclasses import dataclass, replace
import math
from time import perf_counter
from types import SimpleNamespace

from ..contracts import Candidate, Cost, Decision, UpdateFailure, UpdateReport
from .common import AdapterBase
from .mvr_replay import AcquiredPair, PairReservoir, TrainingOptions
from .vcache import OnlineBayesian


@dataclass(frozen=True)
class Entry:
    query_id: int
    prompt: str
    answer: str
    representation: tuple
    metadata: object
    observations: tuple = ()


@dataclass(frozen=True)
class Snapshot:
    model: object
    index: object
    entries: dict
    gate: object
    model_version: int
    index_version: int


class MVRCacheOnline(AdapterBase):
    name = "mvr_cache_online"

    def __init__(self, *, delta=.02, min_real_observations=4, synthetic_anchor_count=2,
                 fixed_cosine_fallback=False, encoder="BAAI/bge-base-en-v1.5", encoder_dimensions=768,
                 max_segments=8, candidate_k=10, mix_fullcos=True, training=None,
                 backend_factory=None, device="cuda:0", capacity=None):
        super().__init__(None, capacity=capacity)  # Native backend meters token encoding and learned segmentation together.
        if (synthetic_anchor_count != 2 or fixed_cosine_fallback is not False or encoder != "BAAI/bge-base-en-v1.5"
                or encoder_dimensions != 768 or max_segments != 8 or mix_fullcos is not True):
            raise ValueError("unsupported MVR representation/gating variant")
        if type(candidate_k) is not int or candidate_k < 1:
            raise ValueError("candidate_k must be positive")
        self.delta, self.minimum, self.candidate_k = delta, min_real_observations, candidate_k
        self.options = training if isinstance(training, TrainingOptions) else TrainingOptions.from_protocol(training or {})
        self.backend_factory, self.device = backend_factory, device
        self.training_audit = []
        self._state = None

    def initialize(self, seed):
        start = perf_counter()
        report = super().initialize(seed)
        return replace(report, costs=(Cost("initialization", calls=1, seconds=perf_counter() - start),))

    def _build(self):
        if self.backend_factory is None:
            from .mvr_native import NativeMVR
            self.backend = NativeMVR(device=self.device)
        else:
            self.backend = self.backend_factory()
        if hasattr(self.backend, "progress_callback"):
            self.backend.progress_callback = getattr(self, "progress_callback", None)
        gate = OnlineBayesian(delta=self.delta, min_real_observations=self.minimum, seed=self.seed)
        self._state = Snapshot(self.backend.fresh(self.seed), self.backend.new_index(), {}, gate, 0, 0)
        self.replay = PairReservoir(self.options.replay_capacity_pairs, self.seed)
        self.next_training_count = self.options.first_update_real_pairs
        self.real_observations = self.reencoded_entries = self.rescored_observations = 0
        self._probe = self._representation = None
        self._lru = OrderedDict()

    @property
    def size(self):
        return len(self._state.entries) if self._state is not None else 0

    def _resident_items(self):
        for entry in self._state.entries.values():
            yield entry.prompt, entry.answer, entry.query_id

    def _make_room(self):
        if self.capacity is None or self.size < self.capacity:
            return
        state = self._state
        victim, _ = self._lru.popitem(last=False)
        del state.entries[victim]
        state.gate.fitted_counts.pop(victim, None)

        def rebuild():
            index = self.backend.new_index()
            for key, entry in state.entries.items():
                self.backend.add_index(index, key, entry.representation)
            return index

        index, cost = self.backend.measure("reindex", rebuild)
        self._update_costs.append(cost)
        self._state = replace(state, index=index)
        self.evictions += 1

    def _score(self, left, right):
        value = float(self.backend.score(left, right))
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("invalid MVR similarity; no silent cosine fallback")
        return value

    def decide(self, query):
        self._begin(query)
        state = self._state
        if state.model_version != state.index_version or state.model.version != state.model_version:
            raise RuntimeError("model/index version mismatch")
        self._representation, cost = self.backend.measure("embedding", lambda: self.backend.encode(state.model, query.prompt))
        keys = self.backend.candidates(state.index, self._representation, self.candidate_k)
        self._probe = None
        if not keys:
            if state.entries:
                raise RuntimeError("nonempty native MVR index returned no candidate")
            return self._finish_decision(Decision("miss"), (cost,))
        # Stable tie break independent of set/hash iteration order.
        score, key = max((self._score(self._representation, state.entries[k].representation), -k) for k in keys)
        key = -key
        entry = state.entries[key]
        candidate = Candidate(f"mvr:{key}", entry.answer, entry.query_id)
        self._probe = (key, score, candidate)
        hit = state.gate.exploit(score, entry.metadata)
        return self._finish_decision(Decision("hit" if hit else "miss", candidate), (cost,))

    @staticmethod
    def _metadata(key):
        # Same two synthetic anchors as native EmbeddingMetadataObj, no real labels.
        return SimpleNamespace(embedding_id=key, observations=[(0., False), (1., True)],
                               gamma=None, t_hat=None, var_t=None, t_prime=None)

    def _train_and_rebuild(self):
        state = self._state
        train, monitor = self.replay.split()
        if any(p.acquired_position > self._query.position for p in (*train, *monitor)):
            raise RuntimeError("replay contains feedback from the future")
        self.next_training_count = len(self.replay.seen) + self.options.subsequent_update_new_pairs
        fit, training_cost = self.backend.measure("training", lambda: self.backend.train(
            state.model, train, monitor, self.options, self.seed + len(self.training_audit)))
        training_cost = replace(training_cost, optimizer_steps=fit.steps)
        self._update_costs.append(training_cost)
        audit = {"position": self._query.position, "acquired_distinct_pairs": len(self.replay.seen),
                 "train_pair_ids": [list(p.key) for p in train], "monitor_pair_ids": [list(p.key) for p in monitor],
                 "max_acquired_position": max((p.acquired_position for p in (*train, *monitor)), default=None),
                 "stop_reason": fit.reason, "optimizer_steps": fit.steps, "epochs": fit.epochs,
                 "initial_monitor_bce": fit.initial_monitor_loss, "final_monitor_bce": fit.final_monitor_loss,
                 "actor_changed": fit.actor_changed, "calibrator_changed": fit.calibrator_changed,
                 "published": False, "old_version": state.model_version, "new_version": state.model_version}
        self.training_audit.append(audit)
        if fit.model is None:
            return (fit.reason,)
        if fit.model.version != state.model_version + 1:
            raise RuntimeError("trainer must propose exactly the next model version")

        def rebuild():
            index, entries = self.backend.new_index(), {}
            for key, old in state.entries.items():
                if hasattr(self.backend, "progress"):
                    self.backend.progress("reindex", completed_entries=len(entries), total_entries=len(state.entries))
                representation = self.backend.encode(fit.model, old.prompt)
                metadata = self._metadata(key)
                # Rescore exactly the previously acquired observations; no new labels.
                for pair in old.observations:
                    observed_representation = self.backend.encode(fit.model, pair.prompt)
                    metadata.observations.append((round(self._score(observed_representation, representation), 3),
                                                  pair.equivalent))
                entries[key] = replace(old, representation=representation, metadata=metadata)
                self.backend.add_index(index, key, representation)
            return index, entries

        # A failure leaves the old published model/index intact and fails the run.
        (index, entries), rebuild_cost = self.backend.measure("reindex", rebuild)
        self._update_costs.append(rebuild_cost)
        gate = deepcopy(state.gate)
        gate.fitted_counts.clear()
        reasons = [fit.reason]
        for entry in entries.values():
            more_costs, more_reasons = gate.fit(entry.metadata)
            self._update_costs.extend(more_costs)
            reasons.extend(more_reasons)
        # Single publication point, only after all cache representations/index/gates agree.
        self._state = Snapshot(fit.model, index, entries, gate, fit.model.version, fit.model.version)
        self.reencoded_entries += len(entries)
        self.rescored_observations += sum(len(e.observations) for e in entries.values())
        audit.update(published=True, new_version=fit.model.version, reencoded_entries=len(entries),
                     rescored_observations=sum(len(e.observations) for e in entries.values()),
                     index_version=fit.model.version)
        return tuple(reasons)

    def update(self, event):
        self._begin_update(event)
        self._update_costs, self._update_admissions = [], 0
        try:
            return self._apply_feedback(event)
        except Exception as exc:
            from .mvr_native import MeasuredWorkFailure
            if isinstance(exc, MeasuredWorkFailure):
                self._update_costs.append(exc.cost)
            report = UpdateReport(costs=tuple(self._update_costs), admissions=self._update_admissions,
                                  synthetic_anchors=2 * self._update_admissions, memory=self._memory())
            raise UpdateFailure(str(exc), report) from exc

    def _apply_feedback(self, event):
        costs, reasons, admissions = self._update_costs, [], 0
        state = self._state
        if self._probe is not None and self.capacity is not None:
            self._lru.move_to_end(self._probe[0])
        if event.decision.kind == "miss":
            insert = self._probe is None
            if self._probe is not None:
                key, similarity, candidate = self._probe
                observation = event.feedback.observation
                if observation is None or observation.candidate != candidate or type(observation.equivalent) is not bool:
                    raise ValueError("MVR requires the authorized label for exactly its pending candidate")
                entry = state.entries[key]
                pair = AcquiredPair(event.query.query_id, entry.query_id, event.query.prompt,
                                    entry.prompt, observation.equivalent, event.query.position)
                if self.replay.add(pair):
                    entry = replace(entry, observations=entry.observations + (pair,))
                    state.entries[key] = entry
                    more_costs, more_reasons = state.gate.observe(similarity, pair.equivalent, entry.metadata)
                    costs.extend(more_costs)
                    reasons.extend(more_reasons)
                    self.real_observations += 1
                insert = not observation.equivalent
            if insert:
                self._make_room()
                state = self._state
                key = event.query.query_id
                if key in state.entries:
                    raise ValueError("duplicate cache origin")
                metadata = self._metadata(key)
                entry = Entry(key, event.query.prompt, event.feedback.canonical_answer, self._representation, metadata)
                _, cost = self.backend.measure("reindex", lambda: self.backend.add_index(state.index, key, entry.representation))
                costs.append(cost)
                state.entries[key] = entry
                if self.capacity is not None:
                    self._lru[key] = None
                self._remember(event.query, event.feedback.canonical_answer)
                admissions = self._update_admissions = 1
                more_costs, more_reasons = state.gate.fit(metadata)
                costs.extend(more_costs)
                reasons.extend(more_reasons)
            if len(self.replay.seen) >= self.next_training_count:
                more_reasons = self._train_and_rebuild()
                reasons.extend(more_reasons)
        self._probe = self._representation = None
        return self._finish_update(admissions=admissions, anchors=2 * admissions, costs=costs, stop_reasons=reasons)

    def _memory(self):
        memory = super()._memory()
        state = self._state
        backend = self.backend.memory(state.model, state.index)
        representations = sum(sum(v.nbytes for v in e.representation) for e in state.entries.values())
        # Logical payload bytes (not Python allocator overhead); RSS/VRAM provide measured peaks.
        observations = [p for e in state.entries.values() for p in e.observations]
        texts = {p.prompt for p in observations} | {p.candidate_prompt for p in observations}
        replay_bytes = sum(len(t.encode()) for t in texts) + 33 * len(observations) + 17 * len(self.replay.seen)
        replay_bytes += 8 * len(self.replay.items)
        return replace(memory, embedding_bytes=representations + backend["token_memo_bytes"],
                       index_bytes=backend["index_bytes"], replay_bytes=replay_bytes,
                       model_bytes=backend["model_bytes"], peak_vram_bytes=backend["peak_vram_bytes"])

    def diagnostics(self):
        state = self._state
        return {**super().diagnostics(), "model_version": state.model_version, "index_version": state.index_version,
                "training_updates": self.training_audit, "real_observations": self.real_observations,
                "replay_pairs": len(self.replay.items), "distinct_acquired_pairs": len(self.replay.seen),
                "replay_capacity_pairs": self.replay.capacity, "reencoded_entries": self.reencoded_entries,
                "rescored_observations": self.rescored_observations, "min_real_observations": self.minimum,
                "synthetic_anchors": 2 * self.size, "gate_fit_calls": state.gate.fit_calls,
                "gate_fit_iterations": state.gate.fit_iterations, "native_bayesian_source": state.gate.source,
                "native_backend": self.backend.provenance, "source_trained_checkpoint": None,
                "candidate_selection": "multivector_top_k", "candidate_k": self.candidate_k,
                "mix_fullcos": True, "baseline": "self-critical greedy on the same acquired training batch",
                "memory_byte_kind": "logical payload; HNSW serialized size; RSS/VRAM peaks measured",
                "small_n_variance": "n=2..5 uses native n=6 variance; no low-n guarantee"}
