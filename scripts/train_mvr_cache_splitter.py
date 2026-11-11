#!/usr/bin/env python
"""Train the source-only MVR splitter, with strict export and a capped GPU reservation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import signal
import sys
import threading
import time
import faulthandler
import shutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline.mvr_cache.common import bootstrap, sha256, write_json
bootstrap()

import numpy as np
import pyarrow.parquet as pq
import torch
from lightning.pytorch import Trainer, Callback, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader
from tensordict import TensorDict
from MaxSimGenerator import MaxSimGenerator
from AdaptedPointerNetworkPolicy import AdaptedPointerNetworkPolicy
from rl4co.models.rl.reinforce.baselines import WarmupBaseline
from baseline.mvr_cache.training import DiskEmbedding, StableTrainingEnv, StableDataset, StreamingREINFORCE, StreamingRolloutBaseline, CachedAnchorGenerator
from baseline.mvr_cache.runtime import POLICY_CONFIG, learned_state, TrainedMaxSimSplitter, SynchronousVerifiedSplitterPolicy


def save_artifact(path, policy, model, metadata):
    torch.save({"schema": "attrsc-mvr-splitter-v1", "policy_config": POLICY_CONFIG,
                "policy_state": learned_state(policy),
                "bge_sha256": sha256(Path(model.model.config._name_or_path) / "model.safetensors"),
                "metadata": metadata}, path)


def check_consistency(path, policy, env, embedding, pairs):
    policy.to("cuda:0").eval()
    splitter = TrainedMaxSimSplitter(path, embedding)
    errors = []
    for pair in pairs[:8]:
        a = splitter.encode_text(pair["sentence_1"])
        b = splitter.encode_text(pair["sentence_2"])
        def single_td(enc):
            return TensorDict({"token_embeddings": enc["token_emb"].unsqueeze(0),
                "input_ids": enc["input_ids"].unsqueeze(0), "attention_mask": enc["attention_mask"].unsqueeze(0),
                "length": torch.tensor([enc["length"]], device="cuda:0")}, batch_size=[1])
        with torch.no_grad():
            original = policy.forward_single(single_td(a), decode_type="greedy")["actions"]
            reloaded = splitter.policy.forward_single(single_td(a), decode_type="greedy")["actions"]
        if not torch.equal(original, reloaded):
            raise AssertionError("Checkpoint reload changed greedy boundaries")
        # Assemble a real pair and compare training reward with production MaxSim.
        length = max(a["length"], b["length"])
        data = {}
        for side, enc in [("a", a), ("b", b)]:
            pad = length-enc["length"]
            data[f"token_embeddings_{side}"] = torch.nn.functional.pad(enc["token_emb"], (0, 0, 0, pad)).unsqueeze(0)
            data[f"input_ids_{side}"] = torch.nn.functional.pad(enc["input_ids"], (0, pad)).unsqueeze(0)
            data[f"attention_mask_{side}"] = torch.nn.functional.pad(enc["attention_mask"], (0, pad)).unsqueeze(0)
            data[f"length_{side}"] = torch.tensor([enc["length"]], device="cuda:0")
        td = TensorDict(data, batch_size=[1])
        with torch.no_grad():
            out = policy(td, env, decode_type="greedy")
            other = splitter.policy.forward_single(single_td(b), decode_type="greedy")["actions"]
            if not torch.equal(out["actions"][:, 0::2], reloaded) or not torch.equal(out["actions"][:, 1::2], other):
                raise AssertionError("Training pair policy differs from independent inference")
            qa = splitter.split_text_return_maxsim_tensor_from_encoded(a)
            qb = splitter.split_text_return_maxsim_tensor_from_encoded(b)
            score = 0.5*(SynchronousVerifiedSplitterPolicy._maxsim_from_tensors(qa, qb)
                         + SynchronousVerifiedSplitterPolicy._cos01(a["pooled_no_cls"], b["pooled_no_cls"]))
        error = abs(float(out["reward"].item())-score)
        if error > 1e-5:
            raise AssertionError(f"Training/inference score mismatch: {error}")
        errors.append(error)
    return {"passed": True, "pairs": len(errors), "max_score_error": max(errors),
            "learned_keys_strict": True, "greedy_boundaries_equal": True}


class Audit(Callback):
    def __init__(self, directory, started, deadline):
        self.directory, self.started, self.deadline = directory, started, deadline
        self.grad_seen = False

    def on_after_backward(self, trainer, model):
        grads = [p.grad for p in model.policy.parameters() if p.requires_grad and p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise RuntimeError("Missing or nonfinite policy gradient")
        self.grad_seen |= any(bool(g.abs().max() > 0) for g in grads)

    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
        if rss > 28:
            raise RuntimeError(f"Host RSS exceeded 28 GiB: {rss:.2f}")
        if time.monotonic() >= self.deadline-90:
            trainer.should_stop = True
        if batch_idx % 25 == 0:
            write_json(self.directory / "progress.json", {"epoch": trainer.current_epoch,
                "step": trainer.global_step, "elapsed_seconds": time.monotonic()-self.started,
                "peak_rss_gib": rss, "nonzero_finite_policy_gradient": self.grad_seen,
                "metrics": {k: float(v) for k,v in trainer.callback_metrics.items() if v.numel()==1}})
            print(f"TRAIN epoch={trainer.current_epoch} batch={batch_idx} step={trainer.global_step}", flush=True)


class PreservedBestCheckpoint(ModelCheckpoint):
    @property
    def state_key(self):
        return super().state_key.replace(type(self).__qualname__, "ModelCheckpoint", 1)

    def load_state_dict(self, state_dict):
        # Preserve selection across attempts without deleting the old run's files.
        state_dict = dict(state_dict)
        paths = set(state_dict.get("best_k_models", {}))
        paths.update(state_dict.get(key) for key in ("best_model_path", "kth_best_model_path"))
        mapping = {}
        for path in paths-{None, ""}:
            source = Path(path)
            target = Path(self.dirpath) / ("inherited-"+source.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(source, target)
            mapping[path] = str(target)
        state_dict["dirpath"] = self.dirpath
        state_dict["best_k_models"] = {mapping[k]:v for k,v in state_dict.get("best_k_models", {}).items()}
        for key in ("best_model_path", "kth_best_model_path"):
            state_dict[key] = mapping.get(state_dict.get(key), "")
        state_dict["last_model_path"] = ""
        super().load_state_dict(state_dict)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--data", type=Path, default=ROOT / "data/mvr_cache_training")
    p.add_argument("--out", type=Path)
    p.add_argument("--budget-seconds", type=int)
    p.add_argument("--resume", type=Path, help="Restore actor, calibrator, baseline, Adam, epoch and step into a fresh run directory")
    args = p.parse_args()
    stage = "pilot" if args.pilot else "formal"
    if args.resume and (args.pilot or not args.out or not args.resume.is_file()):
        raise ValueError("Resume requires a formal source checkpoint and a fresh explicit --out")
    out = args.out or ROOT / "results/mvr_cache/training" / stage
    budget = args.budget_seconds or (1800 if args.pilot else 86400)
    if budget > (1800 if args.pilot else 86400):
        raise ValueError("Requested budget exceeds authorization")
    if not args.pilot:
        ledger_path = ROOT / "results/mvr_cache/training/budget.json"
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"authorized_seconds": 86400, "charged_attempts": []}
        remaining = 86400-sum(item["charged_seconds"] for item in ledger["charged_attempts"])
        budget = min(budget, remaining)
        if budget < 300:
            raise ValueError("Insufficient remaining authorized GPU budget")
        gate = json.loads((ROOT / "results/mvr_cache/training/pilot/gate.json").read_text())
        if (not gate["passed"] or not gate["online_feedback_audit"]["passed"]
                or not gate["nn_cache_audit"]["passed"]
                or gate["data_manifest_sha256"] != sha256(args.data / "manifest.json")):
            raise ValueError("Formal training requires a passing pilot on this data split")
    split_manifest = json.loads((args.data / "manifest.json").read_text())
    for name, digest in split_manifest["files"].items():
        if sha256(args.data / name) != digest:
            raise ValueError(f"Training split artifact changed: {name}")
    if out.exists():
        raise FileExistsError(f"Refusing to reset run/budget ledger: {out}")
    out.mkdir(parents=True)
    started = time.monotonic()
    # Conservative budget: the entire reservation (cache/setup/validation included),
    # not just CUDA kernels. Hard stop remains active even inside NN index rebuilds.
    watchdog = threading.Timer(budget-15, lambda: os._exit(124))
    watchdog.daemon = True; watchdog.start()
    write_json(out / "reservation.json", {"budget_seconds": budget, "stage": stage,
               "pid": os.getpid(), "started_unix": time.time(), "restart_policy": "no implicit budget reset"})
    faulthandler.register(signal.SIGUSR1, all_threads=False)
    seed_everything(2026, workers=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    train_path = args.data / ("pilot_train.parquet" if args.pilot else "train.parquet")
    val_path = args.data / ("pilot_val_pairs.json" if args.pilot else "val_pairs.json")
    texts = pq.read_table(train_path, columns=["prompt"])["prompt"].to_pylist()
    pairs = json.loads(val_path.read_text())
    texts += [x[k] for x in pairs for k in ["sentence_1", "sentence_2"]]
    embedding = DiskEmbedding(device="cuda:0")
    embedding.build_cache(texts, args.data / ("pilot_token_cache" if args.pilot else "token_cache"))
    train_gen = CachedAnchorGenerator(parquet_path=str(train_path), label_mode="id_set", max_len=512,
        embedding_model=embedding, sampling_mode="anchor_nn", seed=2026, nn_candidate_topk=10,
        nn_warmup_epochs=5, nn_rebuild_every_n_epochs=1, precompute_token_embeddings=False)
    source_rows = pq.read_table(train_path, columns=["prompt", "ID_Set"]).to_pylist()
    from baseline.mvr_cache.training import clean
    labels_by_text = {clean(r["prompt"]): int(r["ID_Set"]) for r in source_rows}
    labels = torch.tensor([labels_by_text[t] for t in train_gen._all_prompts], device="cuda:0")
    emb = train_gen._emb_all.to("cuda:0")
    negative = []
    for start in range(0, len(labels), 128):
        scores = emb[start:start+128] @ emb.T
        scores.masked_fill_(labels[start:start+128, None] == labels[None, :], -torch.inf)
        negative.extend(scores.argmax(dim=1).cpu().tolist())
    train_gen.hard_negative = negative
    del labels, emb
    val_gen = MaxSimGenerator(pairs=pairs, max_len=512, embedding_model=embedding, seed=2027)
    env = StableTrainingEnv(generator=train_gen, max_segments=8, embedding_model=embedding, device="cuda:0")
    validation = StableDataset(val_gen, len(pairs))
    sample = validation[0]
    if not torch.equal(env.reset(sample)["input_ids_a"], sample["input_ids_a"]):
        raise AssertionError("Training reset discarded supplied sample")
    if not torch.equal(validation[0]["input_ids_a"], sample["input_ids_a"]):
        raise AssertionError("Validation data is not stable per index")
    policy = AdaptedPointerNetworkPolicy(env, **POLICY_CONFIG)
    policy.input_proj = torch.nn.Identity()
    initial = learned_state(policy)
    model = StreamingREINFORCE(env=env, policy=policy,
        baseline=WarmupBaseline(StreamingRolloutBaseline(validation)), batch_size=8,
        train_data_size=512 if args.pilot else 10000, val_data_size=len(pairs),
        test_data_size=0, dataloader_num_workers=0, optimizer_kwargs={"lr": 1e-4},
        bce_auto_balance=True, reward_mode="cal_only")
    model.fixed_validation = validation
    model.checkpoint_identity = {"data_manifest_sha256": sha256(args.data / "manifest.json"),
        "bge_sha256": sha256(Path(embedding.model.config._name_or_path) / "model.safetensors"),
        "policy_config": POLICY_CONFIG, "precision": "32-true", "reward_mode": "cal_only"}
    model.recovery_directory = out / "recovery"
    if args.resume:
        model.resume_run = out
        model.resume_audit = {"source_checkpoint": str(args.resume.resolve()),
            "source_checkpoint_sha256": sha256(args.resume), "identity": model.checkpoint_identity}
    # Lightning may copy/serialize hparams before setup; keep only primitives.
    # Datasets, generators, cached embeddings and modules are not hyperparameters.
    model.hparams.clear()
    model.hparams.update({"seed": 2026, "batch_size": 8, "lr": 1e-4, "stage": stage})
    model._hparams_initial = dict(model.hparams)
    print("MODEL_READY; entering trainer setup", flush=True)
    audit = Audit(out, started, started+budget)
    checkpoint = PreservedBestCheckpoint(dirpath=out / "checkpoints", monitor="val/reward", mode="max", save_last=False)
    callbacks = [audit, checkpoint]
    if not args.pilot:
        callbacks.append(EarlyStopping(monitor="val/reward", mode="max", patience=5, min_delta=0.01))
    trainer = Trainer(accelerator="gpu", devices=[0], max_epochs=1 if args.pilot else 200,
        precision="32-true", accumulate_grad_batches=2, gradient_clip_val=1.0,
        check_val_every_n_epoch=1 if args.pilot else 5, num_sanity_val_steps=0,
        logger=CSVLogger(str(out), name="metrics"), callbacks=callbacks,
        enable_progress_bar=False, enable_model_summary=False,
        reload_dataloaders_every_n_epochs=1, max_time={"seconds": max(1, int(budget-(time.monotonic()-started)-90))})
    trainer.fit(model, ckpt_path=str(args.resume.resolve()) if args.resume else None)
    if not audit.grad_seen:
        raise AssertionError("Pilot did not train the policy")
    selected = checkpoint.best_model_path or checkpoint.last_model_path
    state = torch.load(selected, map_location="cpu", weights_only=False)["state_dict"]
    actor = {k.removeprefix("policy."):v for k,v in state.items() if k.startswith("policy.")}
    complete = policy.state_dict(); complete.update(actor); policy.load_state_dict(complete, strict=True)
    changed = any(not torch.equal(initial[k], learned_state(policy)[k]) for k in initial)
    if not changed:
        raise AssertionError("Policy weights did not change")
    artifact = out / "splitter.ckpt"
    metadata = {"stage": stage, "seed": 2026, "trained": True,
        "precision": "32-true", "hard_negatives": "50% fixed-index BGE-nearest cross-source-group negatives",
        "score_pooling": "exclude CLS and trailing SEP; include full row and 0.5 fullcos mix",
        "data_manifest_sha256": sha256(args.data / "manifest.json"), "selected_checkpoint": selected,
        "resumed_from": str(args.resume.resolve()) if args.resume else None,
        "resume_audit": getattr(model, "resume_audit", None),
        "epoch": trainer.current_epoch, "steps": trainer.global_step,
        "best_validation_reward": float(checkpoint.best_model_score) if checkpoint.best_model_score is not None else None,
        "reservation_elapsed_seconds": time.monotonic()-started, "budget_seconds": budget}
    save_artifact(artifact, policy, embedding, metadata)
    result = check_consistency(artifact, policy, env, embedding, pairs)
    gate = result | {"policy_weights_changed": changed, "finite_nonzero_gradient": audit.grad_seen,
                    "checkpoint_sha256": sha256(artifact), **metadata}
    write_json(out / "gate.json", gate)
    if not args.pilot:
        ledger["charged_attempts"].append({"path": str(out), "charged_seconds": time.monotonic()-started,
                                           "reason": "completed"})
        write_json(ledger_path, ledger)
    watchdog.cancel()
    print(json.dumps(gate, indent=2), flush=True)


if __name__ == "__main__":
    main()
