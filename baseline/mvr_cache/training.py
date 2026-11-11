"""Memory-bounded plumbing around the upstream REINFORCE/BCE implementation."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import random

from .common import bootstrap, sha256, write_json
bootstrap()

import numpy as np
import torch
from tensordict import TensorDict
from torch.utils.data import Dataset, DataLoader
from embedding_model import EmbeddingModel
from MaxSimEnv import MaxSimEnv
from MaxSimGenerator import MaxSimGenerator
from RL4COTrainer import ResumeFriendlyREINFORCE
from rl4co.models.rl.reinforce.baselines import RolloutBaseline


def clean(text):
    return re.sub(r"^\s*>\s*", "", text).strip()


class DiskEmbedding(EmbeddingModel):
    """Read-only CPU memmaps; no full token cache or copies on the GPU."""
    def __deepcopy__(self, memo):
        # Frozen encoder and read-only disk cache are safe to share with rollout policy.
        return self

    def build_cache(self, texts, directory: Path):
        texts = sorted({clean(t) for t in texts})
        identity = {"texts_sha256": __import__("hashlib").sha256(json.dumps(texts).encode()).hexdigest(),
                    "bge_sha256": sha256(Path(self.model.config._name_or_path) / "model.safetensors"),
                    "max_length": 512, "dtype": "float32"}
        marker = directory / "manifest.json"
        if marker.exists():
            if json.loads(marker.read_text()) != identity:
                raise ValueError("Frozen token-cache identity mismatch")
        else:
            directory.mkdir(parents=True, exist_ok=True)
            states = np.lib.format.open_memmap(directory / "states.npy", mode="w+", dtype=np.float32,
                                               shape=(len(texts), 512, 768))
            ids = np.lib.format.open_memmap(directory / "ids.npy", mode="w+", dtype=np.int32, shape=(len(texts), 512))
            masks = np.lib.format.open_memmap(directory / "masks.npy", mode="w+", dtype=np.int8, shape=(len(texts), 512))
            device = next(self.model.parameters()).device
            self.model.eval().requires_grad_(False)
            for i in range(0, len(texts), 4):
                inputs = self.tokenizer(texts[i:i+4], return_tensors="pt", padding="max_length",
                                        truncation=True, max_length=512).to(device)
                with torch.no_grad():
                    output = self.model(**inputs).last_hidden_state
                states[i:i+len(output)] = output.float().cpu().numpy()
                ids[i:i+len(output)] = inputs["input_ids"].cpu().numpy()
                masks[i:i+len(output)] = inputs["attention_mask"].cpu().numpy()
                if i % 256 == 0:
                    print(f"TOKEN_CACHE {i}/{len(texts)}", flush=True)
            states.flush(); ids.flush(); masks.flush()
            del states, ids, masks
            write_json(marker, identity)
        self._states = np.load(directory / "states.npy", mmap_mode="r", allow_pickle=False)
        self._ids = np.load(directory / "ids.npy", mmap_mode="r", allow_pickle=False)
        self._masks = np.load(directory / "masks.npy", mmap_mode="r", allow_pickle=False)
        self._positions = {text: i for i, text in enumerate(texts)}

    def get_token_embeddings(self, texts, max_length=None, device=None, return_device=None):
        indices = [self._positions[clean(t)] for t in texts]
        output = {"last_hidden_state": torch.from_numpy(np.asarray(self._states[indices])),
                  "input_ids": torch.from_numpy(np.asarray(self._ids[indices])).long(),
                  "attention_mask": torch.from_numpy(np.asarray(self._masks[indices])).long()}
        return {k: v.to(return_device or "cpu") for k, v in output.items()}

    def get_embedding(self, text):
        i = self._positions[clean(text)]
        length = int(self._masks[i].sum())
        return np.asarray(self._states[i, :length]).mean(axis=0)

    def encode(self, texts, convert_to_tensor=False, device=None):
        single = isinstance(texts, str)
        values = np.stack([self.get_embedding(t) for t in ([texts] if single else texts)])
        if convert_to_tensor:
            values = torch.as_tensor(values, device=device or next(self.model.parameters()).device)
        return values[0] if single else values


class StableDataset(Dataset):
    def __init__(self, generator, size, epoch=0, extra=None):
        self.generator, self.size, self.epoch = generator, int(size), int(epoch)
        self.extra = extra

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        gen = self.generator
        old_rng, old_cursor = gen._sample_rng, getattr(gen, "_pair_cursor", None)
        try:
            gen._sample_rng = np.random.default_rng((int(gen.seed or 0)+1000003*int(idx)+7919*self.epoch) & 0xffffffff)
            if gen.pairs_mode:
                gen._pair_cursor = int(idx) % gen.num_pairs
            td = gen(batch_size=1)
        finally:
            gen._sample_rng = old_rng
            if old_cursor is not None:
                gen._pair_cursor = old_cursor
        if hasattr(gen, "hard_negative") and int(idx) % 2 == 1:
            # Native nearest-neighbor sampling is overwhelmingly positive on the
            # source's paraphrase groups. Inject known, high-cosine cross-group
            # negatives at half the indices; never infer negatives from missing labels.
            rng = np.random.default_rng((int(gen.seed)+1000003*int(idx)+7919*self.epoch) & 0xffffffff)
            a = int(rng.integers(len(gen._all_prompts)))
            b = int(gen.hard_negative[a])
            data = {}
            for side, i in [("a", a), ("b", b)]:
                value = gen.embedding_model.get_token_embeddings([gen._all_prompts[i]])
                data[f"token_embeddings_{side}"] = value["last_hidden_state"]
                data[f"input_ids_{side}"] = value["input_ids"]
                data[f"attention_mask_{side}"] = value["attention_mask"].bool()
                data[f"length_{side}"] = value["attention_mask"].sum(dim=1)
            data["correct"] = torch.zeros(1)
            td = TensorDict(data, batch_size=[1])
        if self.extra is not None:
            td["extra"] = self.extra[idx:idx+1]
        return td

    def add_key(self, key, values):
        if key != "extra":
            raise ValueError(key)
        return StableDataset(self.generator, self.size, self.epoch, values)

    @staticmethod
    def collate_fn(items):
        return TensorDict.cat(items, dim=0)


class StableTrainingEnv(MaxSimEnv):
    epoch = 0

    def dataset(self, size=None, phase="train", **kwargs):
        if size is None:
            value = kwargs["batch_size"]
            size = value[0] if isinstance(value, (list, tuple, torch.Size)) else value
        return StableDataset(self.generator, size, self.epoch if phase == "train" else 0)

    def _reset(self, td=None, batch_size=None):
        if td is None:
            return super()._reset(td, batch_size)
        # The upstream reset resamples and discards the supplied pair/label. Preserve
        # the batch while reusing its exact state/mask initialization code.
        generator = self.generator
        try:
            self.generator = lambda **_: td.clone()
            return super()._reset(None, td.batch_size[0])
        finally:
            self.generator = generator


class StreamingRolloutBaseline(RolloutBaseline):
    def __init__(self, validation_dataset):
        super().__init__()
        self.fixed_dataset = validation_dataset

    def _update_policy(self, policy, env, batch_size=64, device="cpu", dataset_size=None, dataset=None):
        self.policy = copy.deepcopy(policy).to(device)
        self.dataset = self.fixed_dataset
        self.bl_vals = self.rollout(self.policy, env, batch_size, device, self.dataset).cpu().numpy()
        self.mean = self.bl_vals.mean()

    def wrap_dataset(self, dataset, *args, **kwargs):
        # Compute baseline on the exact current batch rather than attach stale
        # per-index rewards before anchor-neighbor resampling.
        return dataset

    def eval(self, td, reward, env):
        with torch.no_grad():
            value = self.policy(td.clone(), env, decode_type="greedy")["reward"]
        return value, 0


class StreamingREINFORCE(ResumeFriendlyREINFORCE):
    def load_state_dict(self, state_dict, strict=True, assign=False):
        if getattr(self, "resume_run", None):
            expected = self.state_dict()
            missing = set(expected)-set(state_dict)
            unexpected = set(state_dict)-set(expected)
            # Only the hash-verified frozen BGE weights are omitted on disk.
            if unexpected or any(".lm." not in key for key in missing):
                raise ValueError(f"Invalid resume keys: missing={missing}, unexpected={unexpected}")
            if any(not torch.isfinite(v).all() for v in state_dict.values()):
                raise ValueError("Nonfinite resume tensor")
            complete = dict(expected)
            complete.update(state_dict)
            result = super().load_state_dict(complete, strict=True, assign=assign)
            actual = self.state_dict()
            if not all(torch.equal(actual[k].cpu(), v.cpu()) for k, v in state_dict.items()):
                raise AssertionError("Resume changed a saved tensor")
            self.resume_audit["saved_tensors_loaded_exactly"] = len(state_dict)
            return result
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def on_load_checkpoint(self, checkpoint):
        # Runtime objects and frozen BGE are rebuilt in setup before this hook.
        # Older checkpoints predate explicit RNG and baseline-stat persistence.
        self._resume_runtime = checkpoint.get("mvr_runtime")
        self._resume_epoch = int(checkpoint["epoch"])
        self._resume_step = int(checkpoint["global_step"])
        self._resume_optimizer_steps = sorted(float(v["step"]) for opt in checkpoint["optimizer_states"]
            for v in opt["state"].values() if "step" in v)
        metadata = checkpoint.get("mvr_identity")
        if metadata is not None and metadata != self.checkpoint_identity:
            raise ValueError("Resume data/model identity changed")
        # Lightning's Timer must start a new reservation rather than restore the
        # previous attempt's elapsed time. Prior attempts remain in budget.json.
        for name, state in checkpoint.get("callbacks", {}).items():
            if name == "Timer":
                state["time_elapsed"] = {"train": 0.0, "validate": 0.0, "test": 0.0}

    def on_train_start(self):
        if not getattr(self, "resume_run", None):
            return
        if self.global_step != self._resume_step:
            raise AssertionError("Lightning did not restore global step")
        optimizer_steps = sorted(float(v["step"]) for opt in self.trainer.optimizers
                                 for v in opt.state.values() if "step" in v)
        if optimizer_steps != self._resume_optimizer_steps:
            raise AssertionError("Lightning did not restore Adam steps")
        baseline = self.baseline.baseline
        runtime = self._resume_runtime
        self.baseline.alpha = (runtime["warmup_alpha"] if runtime else
                               min(1.0, (self._resume_epoch+1)/self.baseline.n_epochs))
        if runtime:
            baseline.bl_vals = runtime["baseline_values"].cpu().numpy()
            baseline.mean = baseline.bl_vals.mean()
            random.setstate(runtime["python_rng"])
            np.random.set_state(runtime["numpy_rng"])
            torch.set_rng_state(runtime["torch_rng"].cpu())
            torch.cuda.set_rng_state_all([v.cpu() for v in runtime["cuda_rng"]])
        else:
            baseline.bl_vals = baseline.rollout(baseline.policy, self.env,
                self.val_batch_size, self.device, baseline.dataset).cpu().numpy()
            baseline.mean = baseline.bl_vals.mean()
        self.resume_audit.update(passed=True, restored_epoch=self._resume_epoch,
            resumed_global_step=self.global_step, adam_state_steps_restored=True,
            warmup_alpha=self.baseline.alpha, baseline_statistics_rebuilt=runtime is None,
            rng_state_restored=runtime is not None,
            continuation_note="Legacy checkpoint lacks RNG state; weights, optimizer and epoch resume exactly, stochastic draws are reseeded" if runtime is None else "Saved RNG and baseline statistics restored")
        write_json(self.resume_run / "resume-audit.json", self.resume_audit)
        print(f"RESUME_VERIFIED step={self.global_step} epoch={self.current_epoch}", flush=True)

    def setup(self, stage=None):
        self.train_batch_size = self.data_cfg["batch_size"]
        self.val_batch_size = self.train_batch_size
        self.test_batch_size = self.train_batch_size
        self.train_dataset = self.env.dataset(self.data_cfg["train_data_size"], "train")
        self.val_dataset = self.fixed_validation
        self.dataloader_names = None
        self.setup_loggers()
        self.post_setup_hook()

    def on_train_epoch_start(self):
        self.env.epoch = self.current_epoch
        self.env.generator.set_epoch(self.current_epoch, policy=self.policy, env=self.env)
        self.train_dataset.epoch = self.current_epoch

    def val_dataloader(self):
        return DataLoader(self.fixed_validation, batch_size=self.val_batch_size,
                          collate_fn=StableDataset.collate_fn, num_workers=0)

    def on_train_epoch_end(self):
        super().on_train_epoch_end()
        # Run after the native baseline update, so the recovery state contains
        # its matching policy, rollout statistics, warmup alpha and RNG state.
        directory = getattr(self, "recovery_directory", None)
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
            temporary = directory / "last.ckpt.tmp"
            self.trainer.save_checkpoint(temporary)
            temporary.replace(directory / "last.ckpt")
            print(f"RECOVERY_SAVED epoch={self.current_epoch} step={self.global_step}", flush=True)

    def on_save_checkpoint(self, checkpoint):
        # Frozen BGE is identified by hash in the portable artifact. Never pickle
        # datasets, memmaps or environment objects into model hyperparameters.
        checkpoint.pop("hyper_parameters", None)
        checkpoint["state_dict"] = {k: v for k, v in checkpoint["state_dict"].items() if ".lm." not in k}
        checkpoint["mvr_identity"] = self.checkpoint_identity
        checkpoint["mvr_runtime"] = {"warmup_alpha": self.baseline.alpha,
            "baseline_values": torch.from_numpy(self.baseline.baseline.bl_vals.copy()),
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}


class CachedAnchorGenerator(MaxSimGenerator):
    """Factorize separate-policy NN rebuilding without repeating each prompt k times."""
    def rebuild_nn_index(self, *, epoch, policy=None, env=None):
        if epoch < self.nn_warmup_epochs or policy is None or env is None:
            return super().rebuild_nn_index(epoch=epoch, policy=policy, env=env)
        from .runtime import TrainedMaxSimSplitter
        device = next(policy.parameters()).device
        n = len(self._all_prompts)
        embeddings = self._emb_all.to(device)
        candidates = []
        for start in range(0, n, 128):
            similarity = embeddings[start:start+128] @ embeddings.T
            local = torch.arange(len(similarity), device=device)
            similarity[local, local+start] = -torch.inf
            candidates.append(similarity.topk(min(self.nn_candidate_topk, n-1), dim=1).indices)
        candidates = torch.cat(candidates)
        rows = env.max_segments+2
        segmented = torch.zeros((n, rows, 768), device=device)
        masks = torch.zeros((n, rows), device=device, dtype=torch.bool)
        full = torch.empty((n, 768), device=device)
        training = policy.training
        policy.eval()
        with torch.no_grad():
            for start in range(0, n, 8):
                value = self.embedding_model.get_token_embeddings(self._all_prompts[start:start+8], return_device=device)
                lengths = value["attention_mask"].sum(dim=1)
                td = TensorDict({"token_embeddings": value["last_hidden_state"], "input_ids": value["input_ids"],
                                 "attention_mask": value["attention_mask"], "length": lengths}, batch_size=[len(lengths)])
                actions = policy.forward_single(td, decode_type="greedy")["actions"]
                for j in range(len(lengths)):
                    sent, pooled = TrainedMaxSimSplitter._segment_embeds_from_pointers(
                        value["last_hidden_state"][j], int(lengths[j]), actions[j].tolist())
                    tensor = torch.cat([sent, pooled])
                    segmented[start+j, :len(tensor)] = torch.nn.functional.normalize(tensor, dim=-1)
                    masks[start+j, :len(tensor)] = True
                    full[start+j] = torch.nn.functional.normalize(pooled[0], dim=-1)
                if start % 1024 == 0:
                    print(f"NN_SEGMENTS epoch={epoch} {start}/{n}", flush=True)
            nearest = []
            for start in range(0, n, 128):
                indices = candidates[start:start+128]
                q = segmented[start:start+len(indices)]
                c = segmented[indices]
                qm = masks[start:start+len(indices), None, :]
                cm = masks[indices]
                cosine = torch.einsum("brh,bksh->bkrs", q, c)
                cosine.masked_fill_(~(qm[..., None] & cm[:, :, None, :]), -torch.inf)
                row_score = cosine.amax(dim=-1).masked_fill(~qm, 0).sum(dim=-1)/qm.sum(dim=-1)
                col_score = cosine.amax(dim=-2).masked_fill(~cm, 0).sum(dim=-1)/cm.sum(dim=-1)
                fine = 0.5*(row_score+col_score)
                full_cos = (full[start:start+len(indices), None, :]*full[indices]).sum(dim=-1)
                score = 0.5*(fine+full_cos)
                nearest.append(indices.gather(1, score.argmax(dim=1, keepdim=True)).squeeze(1).cpu())
        policy.train(training)
        self._nn_forward = torch.cat(nearest)
        reverse = [[] for _ in range(n)]
        for y, x in enumerate(self._nn_forward.tolist()):
            reverse[x].append(y)
        self._reverse_lists = reverse
        self._nn_ready = True
        self._nn_last_built_epoch = epoch
        print(f"NN_REBUILT epoch={epoch} mode=cached-separate-maxsim n={n}", flush=True)
