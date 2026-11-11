#!/usr/bin/env python
"""Native MVR-Cache online policy with Track-B pairwise correctness/feedback."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline.mvr_cache.common import bootstrap, sha256, write_json
from scripts.cache_token_accounting import HIGH_LEVEL_METRIC_DEFINITIONS, TOKEN_ACCOUNTING_VERSION, token_savings
bootstrap()

import numpy as np
import pyarrow.parquet as pq
import torch
from baseline.mvr_cache.oracle import PairwiseAnswerOracle
from baseline.mvr_cache.runtime import TrainedMaxSimSplitter, SynchronousVerifiedSplitterPolicy
from vcache import VCache, VCacheConfig
from vcache.inference_engine.strategies.benchmark import BenchmarkInferenceEngine
from vcache.vcache_core.cache.embedding_engine.strategies.bge import BGEEmbeddingEngine
from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage import InMemoryEmbeddingMetadataStorage
from vcache.vcache_core.cache.embedding_store.vector_db import HNSWLibVectorDB, SimilarityMetricType
from vcache.vcache_core.cache.eviction_policy.strategies.no_eviction import NoEvictionPolicy
from vcache.vcache_core.splitter.embedding_model import EmbeddingModel


def build_cache(splitter, oracle, *, delta=0.02, capacity=100000):
    engine = BenchmarkInferenceEngine()
    policy = SynchronousVerifiedSplitterPolicy(
        delta=delta, splitter=splitter, device=str(splitter.device),
        candidate_selection="multivector_top_k", candidate_k=10,
        use_cached_candidate_segments=True, multivector_max_elements=capacity*10, mix_fullcos=True)
    config = VCacheConfig(
        embedding_engine=BGEEmbeddingEngine(splitter.embedding_model), inference_engine=engine,
        vector_db=HNSWLibVectorDB(SimilarityMetricType.COSINE, max_capacity=capacity),
        embedding_metadata_storage=InMemoryEmbeddingMetadataStorage(),
        eviction_policy=NoEvictionPolicy(), similarity_evaluator=oracle)
    return VCache(config=config, policy=policy), engine, policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--shared-dir", type=Path, default=ROOT / "results/attrsc_lmarena_track_b_global/shared")
    p.add_argument("--out", type=Path, default=ROOT / "results/mvr_cache/attrsc_lmarena")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--max-events", type=int)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--delta", type=float, default=0.02)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    torch.set_num_threads(4)
    run_started=time.monotonic()
    checkpoint_hash=sha256(args.checkpoint)
    shared = args.shared_dir
    manifest = json.loads((shared / "manifest.json").read_text())
    if manifest["query_sha256"] != sha256(ROOT / "data/AnswerReuse-Arena/train.parquet"):
        raise ValueError("Shared query source mismatch")
    if manifest["pair_sha256"] != sha256(ROOT / "data/AnswerReuse-Arena/semantic_pairs.parquet"):
        raise ValueError("Shared pair source mismatch")
    for name, item in manifest["files"].items():
        if sha256(shared / name) != item["sha256"]:
            raise ValueError(f"Shared artifact hash mismatch: {name}")
    ids = np.load(shared / "query_ids.npy", allow_pickle=False)
    if manifest.get("subset_dataset"):
        subset=Path(manifest["subset_dataset"])
        subset_manifest=json.loads((subset / "dataset_manifest.json").read_text())
        if (sha256(subset / "selection_freeze.json")!=manifest["selection_freeze_sha256"]
                or subset_manifest["source_checkpoint_sha256"]!=checkpoint_hash
                or not np.array_equal(ids,np.load(subset / "included_query_ids.npy",allow_pickle=False))):
            raise ValueError("Frozen decontamination selection or checkpoint identity mismatch")
    write_json(args.out / "run_config.json",{"checkpoint":str(args.checkpoint.resolve()),
        "checkpoint_sha256":checkpoint_hash,"shared_dir":str(shared.resolve()),
        "shared_manifest_sha256":sha256(shared / "manifest.json"),"benchmark":manifest["benchmark"],
        "seeds":args.seeds,"delta":args.delta,"candidate_k":10,"max_events":args.max_events,
        "total_queries_per_round":len(ids),"started_unix":time.time()})
    vectors = np.load(shared / "answer_vectors.npy", mmap_mode="r", allow_pickle=False)
    indptr = np.load(shared / "equivalent_indptr.npy", allow_pickle=False)
    indices = np.load(shared / "equivalent_indices.npy", allow_pickle=False)
    token_array=np.load(shared / "generation_token_counts.npy",allow_pickle=False)
    if len(token_array)!=len(ids):raise ValueError("Token count population mismatch")
    token_counts={int(qid):int(token_array[i]) for i,qid in enumerate(ids)}
    oracle = PairwiseAnswerOracle(ids, vectors)
    pos = {int(qid): i for i, qid in enumerate(ids)}
    queries = {int(r["id"]): r for r in pq.read_table(
        ROOT / "data/AnswerReuse-Arena/train.parquet", columns=["id", "prompt", "response_gpt-4.1-nano"]).to_pylist()}
    model = EmbeddingModel(device=args.device)
    splitter = TrainedMaxSimSplitter(args.checkpoint, model, args.device)
    if splitter.metadata["stage"] != "formal" and args.max_events is None:
        raise ValueError("A pilot checkpoint is restricted to explicit --max-events smoke runs")
    summaries = []
    for seed in args.seeds:
        round_started=time.monotonic()
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        order = np.load(shared / f"order_seed_{seed}.npy", allow_pickle=False)
        if len(order) != len(ids) or set(map(int, order)) != set(map(int, ids)):
            raise ValueError("Expected complete shared query permutation")
        if args.max_events:
            order = order[:args.max_events]
        oracle.calls = 0
        cache, engine, policy = build_cache(splitter, oracle, delta=args.delta, capacity=max(128, len(order)+16))
        counts = Counter({k: 0 for k in ["tp", "fp", "tn", "fn"]})
        candidate_counts=Counter({k:0 for k in ["tp","fp","tn","fn"]})
        avoided_tokens=0
        correct_avoided_tokens=0
        active = set()
        path = args.out / f"seed_{seed}"
        path.mkdir(parents=True)
        try:
            with (path / "trace.jsonl").open("w") as handle:
                for event, raw_id in enumerate(order, 1):
                    qid = int(raw_id)
                    row = queries[qid]
                    position = pos[qid]
                    available = any(int(x) in active for x in indices[indptr[position]:indptr[position+1]])
                    size_before = policy.cache.vector_db_size()
                    feedback_before = oracle.calls
                    engine.set_next_response(row["response_gpt-4.1-nano"])
                    started = time.perf_counter()
                    hit, answer, returned, candidate = cache.infer_with_cache_info(prompt=row["prompt"], id_set=qid)
                    elapsed = time.perf_counter()-started
                    correct = oracle.correct(qid, returned.id_set) if hit else None
                    if hit:
                        if oracle.calls != feedback_before:
                            raise AssertionError("EXPLOIT received privileged feedback")
                        counts["tp" if correct else "fp"] += 1
                    else:
                        counts["fn" if available else "tn"] += 1
                    new = policy.cache.vector_db_size()-size_before
                    if new:
                        active.add(qid)
                        # Fail closed if upstream swallowed a segmentation/indexing exception.
                        latest = policy.cache.get_metadata(embedding_id=size_before)
                        if latest.embedding_id not in policy._mv_index._indexed_parents:
                            raise AssertionError("New cache entry missing from multivector index")
                    candidate_id = None if candidate is None or candidate.embedding_id < 0 else int(candidate.id_set)
                    candidate_correct=oracle.correct(qid,candidate_id) if candidate_id is not None else False
                    candidate_counts[("tp" if candidate_correct else "fp") if hit else ("fn" if candidate_correct else "tn")]+=1
                    if hit:avoided_tokens+=token_counts[qid]
                    if hit and correct:correct_avoided_tokens+=token_counts[qid]
                    trace = {"event": event, "query_id": qid, "hit": hit,
                             "returned_id": int(returned.id_set) if hit else None,
                             "returned_correct": correct, "candidate_id": candidate_id,
                             "candidate_answer_cosine": oracle.similarity(qid, candidate_id) if candidate_id is not None else None,
                             "maxsim_score": policy.last_score, "reusable_answer_available": available,
                             "feedback_calls": oracle.calls-feedback_before, "inserted": bool(new),
                             "cache_size": policy.cache.vector_db_size(), "process_seconds": elapsed}
                    handle.write(json.dumps(trace)+"\n")
                    if event % 100 == 0 or event==1 or event==len(order):
                        handle.flush()
                        write_json(args.out / "progress.json",{"state":"running","updated_unix":time.time(),
                            "seed":seed,"event":event,"events_in_round":len(order),
                            "completed_seeds":[s["seed"] for s in summaries],
                            "completed_events":sum(s["events"] for s in summaries)+event,
                            "total_events":len(order)*len(args.seeds),"counts":dict(counts),
                            "feedback_calls":oracle.calls,"cache_size":policy.cache.vector_db_size(),
                            "elapsed_seconds":time.monotonic()-run_started})
                        print(f"seed={seed} events={event}/{len(order)} hits={counts['tp']+counts['fp']} feedback={oracle.calls}", flush=True)
        finally:
            policy.close()
        hits = counts["tp"]+counts["fp"]
        summary = dict(counts) | {"seed": seed, "events": len(order), "feedback_calls": oracle.calls,
                                 "complete":True,"system":"mvr_cache","delta":args.delta,
                                 "token_accounting":{"version":TOKEN_ACCOUNTING_VERSION,"definition":HIGH_LEVEL_METRIC_DEFINITIONS},
                                 "actual_candidate_confusion":dict(candidate_counts),
                                 "high_level_metrics":token_savings(
                                    generation_avoided_tokens=avoided_tokens,
                                    correct_hit_avoided_tokens=correct_avoided_tokens,
                                    evaluated_query_events=len(order)),
                                 "wall_seconds":time.monotonic()-round_started,
                                 "hit_rate": hits/len(order), "precision": counts["tp"]/hits if hits else 0,
                                 "recall_tpr": counts["tp"]/(counts["tp"]+counts["fn"]) if counts["tp"]+counts["fn"] else 0,
                                 "fpr": counts["fp"]/(counts["fp"]+counts["tn"]) if counts["fp"]+counts["tn"] else 0,
                                 "native_encoder": "BAAI/bge-base-en-v1.5", "feedback": "pairwise Qwen answer cosine >= 0.8",
                                 "fresh_cache": True, "debug_max_events": args.max_events}
        write_json(path / "summary.json", summary)
        summaries.append(summary)
    if sha256(args.checkpoint)!=checkpoint_hash:raise AssertionError("Checkpoint file changed during evaluation")
    write_json(args.out / "manifest.json", {"checkpoint_sha256": checkpoint_hash,
               "token_accounting":{"version":TOKEN_ACCOUNTING_VERSION,"definition":HIGH_LEVEL_METRIC_DEFINITIONS},
               "checkpoint_metadata": splitter.metadata,
               "complete":True,"benchmark":manifest["benchmark"],"wall_seconds":time.monotonic()-run_started,
               "shared_manifest_sha256": sha256(shared / "manifest.json"), "summaries": summaries,
               "protocol": "Track-B; native separate splitter; synchronous native EXPLORE feedback only"})
    write_json(args.out / "progress.json",{"state":"complete","updated_unix":time.time(),
        "completed_seeds":[s["seed"] for s in summaries],"completed_events":sum(s["events"] for s in summaries),
        "elapsed_seconds":time.monotonic()-run_started})


if __name__ == "__main__":
    main()
