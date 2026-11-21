"""Explicit boundary states for all seven policies; dependencies are reconstructed."""

from dataclasses import replace
import random
from types import SimpleNamespace

import numpy as np


def attributes(obj, exclude=()):
    return {k: v for k, v in vars(obj).items() if k not in exclude}


def gate_state(gate):
    return {"rng": gate.rng.getstate(), "fitted_counts": gate.fitted_counts,
            "fit_calls": gate.fit_calls, "fit_iterations": gate.fit_iterations, "source": gate.source}


def restore_gate(gate, state):
    if gate.source != state["source"]:
        raise ValueError("native Bayesian implementation changed since checkpoint")
    gate.rng.setstate(state["rng"])
    for name in ("fitted_counts", "fit_calls", "fit_iterations"):
        setattr(gate, name, state[name])


def export_policy(policy):
    if policy._query is not None or policy._decision is not None:
        raise RuntimeError("checkpoints are permitted only after scored feedback has fully committed")
    state = {"method": policy.name, "seed": policy.seed, "position": policy._position,
             "capacity": policy.capacity,
             "eviction": policy.eviction_policy if policy.capacity is not None else "none",
             "evictions": policy.evictions, "query_origins": policy._query_origins,
             "answers": policy._answers, "answer_bytes": policy._answer_bytes,
             "encoder": {"cache": policy.encoder.cache, "dim": policy.encoder.dim},
             "python_rng": random.getstate(), "numpy_rng": np.random.get_state()}
    method = policy.name
    if method == "gptcache":
        state["cache"] = attributes(policy.cache)
    elif method == "attrsc":
        state["cache"] = attributes(policy.cache, ("_lock",))
        state["origins"] = policy._origins
    elif method == "cortex":
        state["cache"] = attributes(policy.cache, ("_model", "judge_llm"))
    elif method == "krites":
        state["cache"] = attributes(policy.cache, ("_model",))
    elif method == "gencache":
        state["cache"] = attributes(policy.cache, ("_db", "_codegen", "_validator", "_executor", "last_lookup_entries"))
        state["db"] = attributes(policy.cache._db, ("sentence_model",))
        for name in ("_codegen", "_validator"):
            state[name] = attributes(getattr(policy.cache, name), ("llm",))
    elif method == "vcache":
        state.update(vectors=policy._vectors, origins=policy._origins, gate=gate_state(policy.gate),
                     metadata={k: vars(policy.cache.get_metadata(k)) for k in policy._origins},
                     real_observations=policy.real_observations)
        state.update(prompts=policy._prompts, lru=policy._lru, next_entry_id=policy._next_entry_id)
    elif method == "mvr_cache_online":
        model = policy._state.model
        state.update(entries=policy._state.entries, gate=gate_state(policy._state.gate),
                     lru=policy._lru,
                     model_version=policy._state.model_version, index_version=policy._state.index_version,
                     actor={k: v for k, v in model.actor.state_dict().items() if not k.startswith("lm.")},
                     calibrator=model.calibrator.state_dict(), optimizer=model.optimizer,
                     # Frozen features are reproducible performance state, not learned state.
                     # Bound snapshots while allowing a larger byte-limited online RAM memo.
                     token_memo=type(policy.backend.memo)(list(policy.backend.memo.items())[-128:]),
                     backend_provenance=policy.backend.provenance,
                     training_step_limits={name: getattr(policy.options, name) for name in (
                         "max_optimizer_steps_per_update", "max_optimizer_steps_per_trajectory")},
                     replay={"items": policy.replay.items, "seen": policy.replay.seen, "rng": policy.replay.rng.getstate()},
                     counters={name: getattr(policy, name) for name in ("next_training_count", "real_observations",
                               "reencoded_entries", "rescored_observations", "training_audit", "optimizer_steps_total")})
    else:
        raise ValueError(f"unsupported checkpoint method {method}")
    return state


def restore_policy(policy, state):
    if not policy._initialized or policy.size or policy._position or policy.name != state["method"] or policy.seed != state["seed"]:
        raise ValueError("restore requires a fresh matching policy")
    expected_eviction = policy.eviction_policy if policy.capacity is not None else "none"
    if state.get("capacity") != policy.capacity or state.get("eviction", "none") != expected_eviction:
        raise ValueError("checkpoint capacity/eviction differs from the registered policy; start a fresh run")
    if policy.name == "mvr_cache_online":
        limits = {name: getattr(policy.options, name) for name in (
            "max_optimizer_steps_per_update", "max_optimizer_steps_per_trajectory")}
        previous_limits = state.get("training_step_limits")
        if (previous_limits is not None and previous_limits != limits) or (
                previous_limits is None and limits["max_optimizer_steps_per_trajectory"] is not None):
            raise ValueError("checkpoint optimizer step budget differs from the registered policy")
        # Older unlimited checkpoints have a complete per-update step audit.
        audited_steps = sum(item["optimizer_steps"] for item in state["counters"]["training_audit"])
        completed_steps = state["counters"].get("optimizer_steps_total", audited_steps)
        cap = limits["max_optimizer_steps_per_trajectory"]
        if type(completed_steps) is not int or completed_steps < max(0, audited_steps) or (
                cap is not None and completed_steps > cap):
            raise ValueError("invalid checkpoint optimizer step total")
    policy.evictions = state.get("evictions", 0)
    policy._query_origins = state.get("query_origins", {})
    policy._position = state["position"]
    policy._answers, policy._answer_bytes = state["answers"], state["answer_bytes"]
    policy.encoder.cache, policy.encoder.dim = state["encoder"]["cache"], state["encoder"]["dim"]
    method = policy.name
    if method in {"gptcache", "attrsc", "cortex", "krites", "gencache"}:
        policy.cache.__dict__.update(state["cache"])
        if method == "attrsc":
            policy._origins = state["origins"]
        if method == "gencache":
            policy.cache._db.__dict__.update(state["db"])
            for name in ("_codegen", "_validator"):
                getattr(policy.cache, name).__dict__.update(state[name])
    elif method == "vcache":
        from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage.embedding_metadata_obj import EmbeddingMetadataObj
        # HNSW save/load omits RNG continuation. Reinsert original vectors in original order.
        for key, vector in state["vectors"].items():
            if policy.vector_db.add_at_id(vector.tolist(), key) != key:
                raise ValueError("restored HNSW insertion IDs changed")
            metadata = EmbeddingMetadataObj(embedding_id=key, response="")
            metadata.__dict__.update(state["metadata"][key])
            policy.cache.embedding_store.embedding_metadata_storage.add_metadata(key, metadata)
        policy._vectors, policy._origins = state["vectors"], state["origins"]
        policy._prompts = state.get("prompts", {})
        policy._lru = state.get("lru", policy._lru)
        policy._next_entry_id = state.get("next_entry_id", max(state["vectors"], default=-1) + 1)
        policy.real_observations = state["real_observations"]
        restore_gate(policy.gate, state["gate"])
    elif method == "mvr_cache_online":
        from .adapters.mvr import Snapshot
        if policy.backend.provenance != state["backend_provenance"]:
            raise ValueError("native MVR runtime changed since checkpoint")
        model = policy._state.model
        incompatible = model.actor.load_state_dict(state["actor"], strict=False)
        if incompatible.unexpected_keys or any(not key.startswith("lm.") for key in incompatible.missing_keys):
            raise ValueError("checkpoint does not contain the complete learned actor")
        model.calibrator.load_state_dict(state["calibrator"], strict=True)
        model.optimizer, model.version = state["optimizer"], state["model_version"]
        policy.backend.memo = state["token_memo"]
        if hasattr(policy.backend, "trim_memo"):
            policy.backend.trim_memo()
        index = policy.backend.new_index()
        for key, entry in state["entries"].items():
            policy.backend.add_index(index, key, entry.representation)
        gate = policy._state.gate
        restore_gate(gate, state["gate"])
        if state["model_version"] != state["index_version"]:
            raise ValueError("checkpoint model/index versions differ")
        policy._state = Snapshot(model, index, state["entries"], gate, model.version, model.version)
        policy._lru = state.get("lru", policy._lru)
        policy.replay.items, policy.replay.seen = state["replay"]["items"], state["replay"]["seen"]
        policy.replay.rng.setstate(state["replay"]["rng"])
        for name, value in state["counters"].items():
            setattr(policy, name, value)
        policy.optimizer_steps_total = completed_steps
    else:
        raise ValueError(f"unsupported checkpoint method {method}")
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
