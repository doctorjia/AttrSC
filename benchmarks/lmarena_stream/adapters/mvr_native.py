"""Native MVR components, initialized from scratch in its isolated runtime.

No dataset loader, source-trained checkpoint or upstream random pair generator is
constructed. Only the frozen generic BGE encoder is loaded from local disk.
"""

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from ..contracts import Cost


@dataclass
class FitResult:
    model: object | None
    reason: str
    steps: int = 0
    epochs: int = 0
    initial_monitor_loss: float | None = None
    final_monitor_loss: float | None = None
    actor_changed: bool = False
    calibrator_changed: bool = False


class MeasuredWorkFailure(RuntimeError):
    def __init__(self, cost, cause):
        super().__init__(str(cause))
        self.cost = cost


class NativeMVR:
    def __init__(self, *, device="cuda:0", token_memo_items=20000, token_memo_bytes=2 * 1024**3):
        root = Path(__file__).resolve().parents[3]
        upstream = root / "baseline/MVR-Cache/mvr-cache"
        loaded = sys.modules.get("vcache")
        if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(upstream):
            raise RuntimeError("MVR and plain vCache have incompatible package names; run MVR in "
                               "a fresh process using /root/miniforge3/envs/mvr-cache/bin/python")
        from baseline.mvr_cache.common import bootstrap
        bootstrap()
        import torch
        from baseline.mvr_cache.runtime import InferencePolicy, POLICY_CONFIG, TrainedMaxSimSplitter
        from embedding_model import EmbeddingModel
        from MaxSimEnv import MaxSimEnv
        from calibrator import SigmoidCalibrator
        from tensordict import TensorDict
        from vcache.vcache_policy.strategies.verified_splitter import (
            _MultiVectorHNSWIndex, VerifiedSplitterDecisionPolicy,
        )
        self.torch, self.TensorDict = torch, TensorDict
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; explicitly select --device cpu or use the pinned MVR runtime")
        import os
        model_path = os.environ.get("BGE_MODEL_PATH")
        if not model_path or not (Path(model_path) / "config.json").is_file():
            raise FileNotFoundError("a local BGE_MODEL_PATH is required; smoke never downloads models")
        self.embedding = EmbeddingModel(model_name=model_path, device=self.device)
        self.embedding.model.float().eval().requires_grad_(False)
        if self.embedding.model.config.hidden_size != 768:
            raise ValueError("MVR requires the 768-dimensional frozen BGE encoder")
        self.memo, self.memo_items = OrderedDict(), token_memo_items
        self.memo_budget, self.memo_bytes = token_memo_bytes, 0
        self.progress_callback = None
        if type(token_memo_items) is not int or token_memo_items < 0:
            raise ValueError("invalid token memo bound")
        if type(token_memo_bytes) is not int or token_memo_bytes < 0:
            raise ValueError("invalid token memo byte bound")
        self.policy_class, self.policy_config = InferencePolicy, POLICY_CONFIG
        self.splitter_class, self.calibrator_class = TrainedMaxSimSplitter, SigmoidCalibrator
        self.native_scoring = VerifiedSplitterDecisionPolicy

        class Reward:
            # Reuse native scoring without RL4COEnvBase initialization/generator.
            get_reward = MaxSimEnv._get_reward
            raw_score_text = MaxSimEnv.raw_score_text
            _cos_to_unit_interval = staticmethod(MaxSimEnv._cos_to_unit_interval)

        self.reward = Reward()
        self.reward.reward_lm = self.embedding
        self.reward.device = self.device
        self.reward.max_segments = 8
        self.reward.include_full_embedding = self.reward.use_fullcos_mix = True
        self.reward.score_weights_raw = torch.tensor([-1e9, 0., 0.], device=self.device)

        class GrowingIndex(_MultiVectorHNSWIndex):
            def add_parent_vectors(index, *, parent_id, vectors):
                required = index._next_vector_id + len(vectors)
                if required > index.max_elements:
                    while required > index.max_elements:
                        index.max_elements *= 2
                    if index._index is not None:
                        index._index.resize_index(index.max_elements)
                return super().add_parent_vectors(parent_id=parent_id, vectors=vectors)

        self.index_class = GrowingIndex
        classes = (InferencePolicy, InferencePolicy.__mro__[1], MaxSimEnv, TrainedMaxSimSplitter,
                   TrainedMaxSimSplitter.__mro__[1], VerifiedSplitterDecisionPolicy, SigmoidCalibrator)
        paths = {Path(sys.modules[cls.__module__].__file__) for cls in classes}
        self.provenance = {"encoder_path": model_path, "torch": torch.__version__,
                           "device": str(self.device), "source_sha256": {
                               str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)},
                           "gpu_time_kind": "CUDA event elapsed stream time, not kernel-only utilization"}

    def measure(self, category, fn):
        torch = self.torch
        gpu = self.device.type == "cuda"
        if gpu:
            torch.cuda.synchronize(self.device)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record(torch.cuda.current_stream(self.device))
        start = perf_counter()
        self.completed_steps = 0
        failure = None
        try:
            value = fn()
        except Exception as exc:
            failure = exc
        if gpu:
            end.record(torch.cuda.current_stream(self.device))
            end.synchronize()
        cost = Cost(category, calls=1, seconds=perf_counter() - start,
                    gpu_seconds=begin.elapsed_time(end) / 1000 if gpu else 0.,
                    optimizer_steps=self.completed_steps if category == "training" else 0)
        if failure is not None:
            raise MeasuredWorkFailure(cost, failure) from failure
        return value, cost

    def fresh(self, seed):
        torch = self.torch
        with torch.random.fork_rng(devices=[self.device.index or 0] if self.device.type == "cuda" else []):
            torch.manual_seed(seed)
            actor = self.policy_class(self.reward, **self.policy_config)
            actor.input_proj = torch.nn.Identity()
            actor.to(self.device).float().eval()
            # Native calibrator initialization is fixed t=.5, gamma=10, never fitted offline.
            calibrator = self.calibrator_class().to(self.device)
        return SimpleNamespace(actor=actor, calibrator=calibrator, optimizer=None, version=0)

    def _splitter(self, model):
        # Supply a fresh actor directly; never invoke the checkpoint-reading constructor.
        splitter = self.splitter_class.__new__(self.splitter_class)
        splitter.device, splitter.embedding_model = self.device, self.embedding
        splitter.generator = SimpleNamespace(tokenizer=self.embedding.tokenizer, lm=self.embedding.model)
        splitter.policy = model.actor
        splitter.overlap_tokens, splitter.include_full_embedding = 0, True
        return splitter

    def _tokens(self, model, prompt):
        if not self.memo:
            self.memo_bytes = 0
        if prompt not in self.memo:
            enc = self._splitter(model).encode_text(prompt)
            # Ordinary tensors (not inference tensors) must be usable by autograd.
            enc = {k: v.detach().cpu().clone() if self.torch.is_tensor(v) else v for k, v in enc.items()}
            if self.memo_items and self._tensor_bytes(enc) <= self.memo_budget:
                self.memo[prompt] = enc
                self.memo_bytes += self._tensor_bytes(enc)
                self._evict_memo()
            else:
                return enc
        self.memo.move_to_end(prompt)
        return self.memo[prompt]

    def _tensor_bytes(self, value):
        if self.torch.is_tensor(value):
            return value.numel() * value.element_size()
        if isinstance(value, dict):
            return sum(self._tensor_bytes(v) for v in value.values())
        return 0

    def trim_memo(self):
        # Recompute after checkpoint restoration or an explicit memo.clear().
        self.memo_bytes = sum(self._tensor_bytes(v) for v in self.memo.values())
        self._evict_memo()

    def _evict_memo(self):
        while self.memo and (len(self.memo) > self.memo_items or self.memo_bytes > self.memo_budget):
            _, old = self.memo.popitem(last=False)
            self.memo_bytes -= self._tensor_bytes(old)

    def progress(self, phase, **details):
        if self.progress_callback is not None:
            self.progress_callback(phase, **details)

    def encode(self, model, prompt):
        enc = {k: v.to(self.device) if self.torch.is_tensor(v) else v
               for k, v in self._tokens(model, prompt).items()}
        segments = self._splitter(model).split_text_return_maxsim_tensor_from_encoded(enc)
        return (segments.detach().float().cpu().numpy().copy(),
                enc["pooled_no_cls"].detach().float().cpu().numpy().copy())

    def score(self, left, right):
        torch = self.torch
        # Small tensors on CPU avoid a device round trip per candidate.
        segment_score = self.native_scoring._maxsim_from_tensors(torch.from_numpy(left[0]), torch.from_numpy(right[0]))
        full_score = self.native_scoring._cos01(torch.from_numpy(left[1]), torch.from_numpy(right[1]))
        return 0.5 * (segment_score + full_score)

    def new_index(self):
        return self.index_class(max_elements=128, num_threads=1)

    def candidates(self, index, representation, k):
        return sorted(index.query_candidate_parents(query_vectors=representation[0], k_per_vector=k))

    def add_index(self, index, key, representation):
        index.add_parent_vectors(parent_id=key, vectors=representation[0])

    def _batch(self, model, pairs):
        torch = self.torch
        data = {}
        for suffix, field in (("a", "prompt"), ("b", "candidate_prompt")):
            encs = [self._tokens(model, getattr(pair, field)) for pair in pairs]
            for target, source in (("token_embeddings", "token_emb"), ("attention_mask", "attention_mask"),
                                   ("input_ids", "input_ids")):
                data[f"{target}_{suffix}"] = torch.nn.utils.rnn.pad_sequence(
                    [enc[source] for enc in encs], batch_first=True).to(self.device)
            data[f"length_{suffix}"] = torch.tensor([enc["length"] for enc in encs], device=self.device)
        data["correct"] = torch.tensor([float(p.equivalent) for p in pairs], device=self.device)
        return self.TensorDict(data, batch_size=len(pairs))

    def _bce(self, model, td, decode_type):
        actions, logp, _ = model.actor._forward(td, decode_type=decode_type)
        similarity = self.reward.get_reward(td, actions)
        bce = self.torch.nn.functional.binary_cross_entropy_with_logits(
            model.calibrator.logits(similarity.detach()), td["correct"], reduction="none")
        return bce, logp

    def _monitor(self, model, pairs, batch_size):
        total = 0.
        with self.torch.no_grad():
            for start in range(0, len(pairs), batch_size):
                batch = self._batch(model, pairs[start:start + batch_size])
                bce, _ = self._bce(model, batch, "greedy")
                total += float(bce.sum())
        return total / len(pairs)

    @staticmethod
    def _changed(before, after):
        return any(not before[k].equal(v) for k, v in after.items() if not k.startswith("lm."))

    def train(self, current, train, monitor, options, seed):
        if not train or not monitor:
            return FitResult(None, "insufficient_data")
        torch = self.torch
        self.trim_memo()
        self.progress("training", train_pairs=len(train), monitor_pairs=len(monitor), epoch=0, optimizer_steps=0)
        # Clone learned state/optimizer only; BGE stays frozen and shared.
        model = SimpleNamespace(actor=deepcopy(current.actor, {id(self.embedding.model): self.embedding.model,
                                                               id(self.embedding): self.embedding}),
                                calibrator=deepcopy(current.calibrator), optimizer=None, version=current.version + 1)
        parameters = [p for module in (model.actor, model.calibrator) for p in module.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(parameters, lr=options.learning_rate)
        if current.optimizer is not None:
            optimizer.load_state_dict(deepcopy(current.optimizer))
        # Separate decoder has no dropout; keep frozen BGE in eval throughout.
        model.actor.eval()
        steps = epochs = stale = 0
        initial = final = None
        reason = "epoch_cap"
        with torch.random.fork_rng(devices=[self.device.index or 0] if self.device.type == "cuda" else []):
            torch.manual_seed(seed)
            initial = best = self._monitor(model, monitor, options.batch_size)
            final = initial
            if not np.isfinite(initial):
                return FitResult(None, "numerical_failure")
            for epoch in range(options.max_epochs_per_update):
                order = torch.randperm(len(train)).tolist()
                batches = [order[i:i + options.batch_size] for i in range(0, len(order), options.batch_size)]
                for group_start in range(0, len(batches), options.gradient_accumulation):
                    group = batches[group_start:group_start + options.gradient_accumulation]
                    group_size = sum(map(len, group))
                    optimizer.zero_grad(set_to_none=True)
                    for indices in group:
                        td = self._batch(model, [train[i] for i in indices])
                        with torch.no_grad():
                            baseline, _ = self._bce(model, td, "greedy")
                        bce, logp = self._bce(model, td, "sampling")
                        # Native cal_only REINFORCE + supervised calibrator BCE.
                        # Self-critical baseline uses this SAME acquired batch, no extra data.
                        loss = (((bce.detach() - baseline.detach()) * logp) + bce).sum() / group_size
                        if not torch.isfinite(loss):
                            return FitResult(None, "numerical_failure", steps, epochs, initial, final)
                        loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                    if not torch.isfinite(norm):
                        return FitResult(None, "numerical_failure", steps, epochs, initial, final)
                    optimizer.step()
                    steps += 1
                    self.completed_steps = steps
                    self.progress("training", train_pairs=len(train), monitor_pairs=len(monitor),
                                  epoch=epoch + 1, optimizer_steps=steps, token_memo_bytes=self.memo_bytes)
                    if steps >= options.max_optimizer_steps_per_update:
                        reason = "step_cap"
                        break
                epochs = epoch + 1
                final = self._monitor(model, monitor, options.batch_size)
                self.progress("training", epoch=epochs, optimizer_steps=steps, monitor_loss=final,
                              token_memo_bytes=self.memo_bytes)
                if not np.isfinite(final):
                    return FitResult(None, "numerical_failure", steps, epochs, initial, None)
                if final < best - options.minimum_monitor_loss_improvement:
                    best, stale = final, 0
                else:
                    stale += 1
                if reason == "step_cap":
                    break
                if stale >= options.plateau_patience_epochs:
                    reason = "plateau"
                    break
        model.optimizer = optimizer.state_dict()
        actor_changed = self._changed(current.actor.state_dict(), model.actor.state_dict())
        cal_changed = self._changed(current.calibrator.state_dict(), model.calibrator.state_dict())
        return FitResult(model, reason, steps, epochs, initial, final, actor_changed, cal_changed)

    def memory(self, model, index):
        def tensor_bytes(value):
            if self.torch.is_tensor(value):
                return value.numel() * value.element_size()
            if isinstance(value, dict):
                return sum(tensor_bytes(v) for v in value.values())
            if isinstance(value, (list, tuple)):
                return sum(tensor_bytes(v) for v in value)
            return 0
        return {"model_bytes": tensor_bytes(model.actor.state_dict()) + tensor_bytes(model.calibrator.state_dict())
                               + tensor_bytes(model.optimizer),
                "token_memo_bytes": sum(tensor_bytes(v) for v in self.memo.values()),
                "index_bytes": index._index.index_file_size() if index._index is not None else 0,
                "peak_vram_bytes": int(self.torch.cuda.max_memory_allocated(self.device))
                                   if self.device.type == "cuda" else 0}
