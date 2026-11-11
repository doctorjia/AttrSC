"""Use the trained separate policy with upstream MaxSim and verified updates."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import math

from .common import bootstrap, sha256

bootstrap()

import torch
from AdaptedPointerNetworkPolicy import AdaptedPointerNetworkPolicy
from vcache.vcache_core.splitter.MaxSimSplitter import MaxSimSplitter
from vcache.vcache_policy.strategies.verified_splitter import VerifiedSplitterDecisionPolicy


POLICY_CONFIG = dict(embedding_dim=768, hidden_dim=768, max_segments=8,
                     policy_mode="separate", split_on_connectors=False,
                     split_on_space=False, split_words_before=False)


class InferencePolicy(AdaptedPointerNetworkPolicy):
    def forward(self, td, env=None, phase="test", select_best=True, **kwargs):
        if kwargs.pop("compute_reward", True) is False:
            actions, logp, info = self._forward(td, decode_type=kwargs.pop("decode_type", "greedy"), **kwargs)
            return {"actions": actions, "log_likelihood": logp, "info": info}
        return super().forward(td, env, phase, select_best, **kwargs)


def learned_state(policy) -> dict:
    return {key: value.detach().cpu().clone() for key, value in policy.state_dict().items()
            if not key.startswith("lm.")}


class TrainedMaxSimSplitter(MaxSimSplitter):
    def encode_text(self, text):
        encoded = super().encode_text(text)
        # Match training pooling: BGE terminates inputs with SEP; exclude it and CLS.
        end = max(2, encoded["length"]-1)
        encoded["pooled_no_cls"] = encoded["token_emb"][1:end].mean(dim=0)
        return encoded

    @staticmethod
    def _segment_embeds_from_pointers(token_emb, length, pointers, *, overlap_tokens=0):
        return MaxSimSplitter._segment_embeds_from_pointers(
            token_emb, max(2, length-1), pointers, overlap_tokens=overlap_tokens)

    def __init__(self, checkpoint: Path, embedding_model, device="cuda:0"):
        artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if artifact.get("schema") != "attrsc-mvr-splitter-v1" or artifact["policy_config"] != POLICY_CONFIG:
            raise ValueError("Unsupported checkpoint policy/configuration")
        self.metadata = artifact["metadata"]
        model_file = Path(embedding_model.model.config._name_or_path) / "model.safetensors"
        if sha256(model_file) != artifact["bge_sha256"]:
            raise ValueError("Checkpoint BGE model hash mismatch")
        self.device = torch.device(device)
        self.embedding_model = embedding_model
        self.overlap_tokens = 0
        self.include_full_embedding = True
        self.generator = SimpleNamespace(tokenizer=embedding_model.tokenizer, lm=embedding_model.model)
        env = SimpleNamespace(reward_lm=embedding_model, device=self.device)
        self.policy = InferencePolicy(env, **POLICY_CONFIG)
        # hidden_dim == embedding_dim: materialize the parameter-free lazy projection.
        self.policy.input_proj = torch.nn.Identity()
        expected = learned_state(self.policy)
        state = artifact["policy_state"]
        if set(state) != set(expected):
            raise ValueError(f"Policy key mismatch: missing={set(expected)-set(state)}, unexpected={set(state)-set(expected)}")
        for key in expected:
            if state[key].shape != expected[key].shape or not torch.isfinite(state[key]).all():
                raise ValueError(f"Invalid policy tensor: {key}")
        # Strict loading includes the verified local frozen encoder; no learned keys are skipped.
        complete = self.policy.state_dict()
        complete.update(state)
        self.policy.load_state_dict(complete, strict=True)
        self.policy.to(self.device).eval()


class SynchronousVerifiedSplitterPolicy(VerifiedSplitterDecisionPolicy):
    """Serialize native feedback; avoid sleep-based races and hidden future failures."""
    feedback_events = 0
    last_candidate = None
    last_score = None

    def _select_nn_by_maxsim_with_query(self, *args, **kwargs):
        meta, score = super()._select_nn_by_maxsim_with_query(*args, **kwargs)
        if self.cache.vector_db_size() and (meta is None or score is None or not math.isfinite(score)):
            raise RuntimeError("Nonempty MVR cache failed candidate scoring; refusing a silent benchmark miss")
        self.last_candidate = meta
        self.last_score = score
        return meta, score

    def _VerifiedSplitterDecisionPolicy__update_cache(
        self, response, nn_metadata, similarity_score, embedding_id, prompt, label_id_set
    ):
        correct = self.similarity_evaluator.answers_similar(
            a=response, b=nn_metadata.response, id_set_a=label_id_set, id_set_b=nn_metadata.id_set)
        self.feedback_events += 1
        self._VerifiedSplitterDecisionPolicy__perform_cache_update(
            (correct, response, similarity_score, embedding_id, prompt, label_id_set))

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True)
        if self.callback_queue is not None:
            self.callback_queue.stop()
