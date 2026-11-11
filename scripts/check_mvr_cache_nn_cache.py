#!/usr/bin/env python
"""Compare cached separate-policy NN rebuilding with the native pairwise implementation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline.mvr_cache.common import bootstrap, write_json
bootstrap()
import torch
import pyarrow.parquet as pq
from tensordict import TensorDict
from baseline.mvr_cache.training import DiskEmbedding, CachedAnchorGenerator, StableTrainingEnv
from baseline.mvr_cache.runtime import TrainedMaxSimSplitter
from MaxSimGenerator import MaxSimGenerator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-run", type=Path, default=ROOT / "results/mvr_cache/training/pilot")
    args = p.parse_args()
    torch.set_num_threads(4)
    data = ROOT / "data/mvr_cache_training"
    embedding = DiskEmbedding(device="cuda:0")
    texts = pq.read_table(data / "pilot_train.parquet")["prompt"].to_pylist()
    pairs = json.loads((data / "pilot_val_pairs.json").read_text())
    embedding.build_cache(texts+[row[key] for row in pairs for key in ["sentence_1", "sentence_2"]], data / "pilot_token_cache")
    generator = CachedAnchorGenerator(parquet_path=str(data / "pilot_train.parquet"), label_mode="id_set",
        embedding_model=embedding, max_len=512, sampling_mode="anchor_nn", nn_candidate_topk=10, seed=2026)
    env = StableTrainingEnv(generator=generator, embedding_model=embedding, max_segments=8, device="cuda:0")
    policy = TrainedMaxSimSplitter(args.pilot_run / "splitter.ckpt", embedding).policy
    MaxSimGenerator.rebuild_nn_index(generator, epoch=5, policy=policy, env=env)
    expected = generator._nn_forward.clone()
    generator.rebuild_nn_index(epoch=5, policy=policy, env=env)
    actual = generator._nn_forward.clone()
    changed = (expected != actual).nonzero().flatten().tolist()
    differences = []
    for i in changed:
        a = embedding.get_token_embeddings([generator._all_prompts[i]]*2, return_device="cuda:0")
        b = embedding.get_token_embeddings([generator._all_prompts[int(expected[i])],
                                          generator._all_prompts[int(actual[i])]], return_device="cuda:0")
        values = {}
        for side, value in [("a", a), ("b", b)]:
            values[f"token_embeddings_{side}"] = value["last_hidden_state"]
            values[f"input_ids_{side}"] = value["input_ids"]
            values[f"attention_mask_{side}"] = value["attention_mask"]
            values[f"length_{side}"] = value["attention_mask"].sum(dim=1)
        with torch.no_grad():
            scores = policy(TensorDict(values, batch_size=[2]), env, decode_type="greedy")["reward"]
        differences.append(abs(float(scores[0]-scores[1])))
    if max(differences, default=0) > 1e-5:
        raise AssertionError(f"Cached NN changed native scores: {differences}")
    report = {"passed": True, "anchors": len(expected), "identical_neighbor_ids": int((expected==actual).sum()),
              "ties_within_tolerance": len(changed), "max_score_difference": max(differences, default=0),
              "tolerance": 1e-5}
    write_json(ROOT / "results/mvr_cache/training/nn-cache-audit.json", report)
    gate_path = ROOT / "results/mvr_cache/training/pilot/gate.json"
    gate = json.loads(gate_path.read_text()); gate["nn_cache_audit"] = report
    write_json(gate_path, gate)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
