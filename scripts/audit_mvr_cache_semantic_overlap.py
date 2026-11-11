#!/usr/bin/env python
"""Frozen independent-encoder overlap screening; no training or answer-label access."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline.mvr_cache.common import sha256, write_json
from scripts.audit_mvr_cache_data_overlap import normalized
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    args = parser.parse_args()
    audit = args.audit_dir.resolve()
    out = audit / "semantic"
    if out.exists():
        raise FileExistsError(out)
    summary = json.loads((audit / "overlap_summary.json").read_text())
    out.mkdir()
    data = ROOT / "data/mvr_cache_training"
    source = pq.read_table(ROOT / "data/vCache_SemBenchmarkLmArena/train.parquet", columns=["id", "prompt", "ID_Set"]).to_pylist()
    target = pq.read_table(ROOT / "data/AnswerReuse-Arena/train.parquet", columns=["id", "prompt", "semantic_neighbor_count"]).to_pylist()
    split_by_id = {}
    group_split = {}
    for split in ("train", "val", "test"):
        for row in pq.read_table(data / f"{split}.parquet").to_pylist():
            split_by_id[row["id"]] = split
            group_split[row["ID_Set"]] = split
    cache = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2"
    snapshot = cache / "snapshots" / (cache / "refs/main").read_text().strip()
    identity = {"model": "sentence-transformers/all-MiniLM-L6-v2", "snapshot":snapshot.name,
        "weights_sha256":sha256(snapshot / "model.safetensors"),
        "input": "NFKC + casefold + whitespace + leading quote normalization",
        "pooling": "attention-masked token mean, L2-normalized", "max_tokens":256,
        "precision":"FP32", "frozen":True, "independent_of_trained_splitter":True}
    ledger_path = ROOT / "results/mvr_cache/training/budget.json"
    ledger = json.loads(ledger_path.read_text())
    cap = 900
    assert ledger["authorized_seconds"]-sum(x["charged_seconds"] for x in ledger["charged_attempts"]) > cap
    charge_path = str(out)
    assert not any(x["path"] == charge_path for x in ledger["charged_attempts"])
    ledger["charged_attempts"].append({"path":charge_path,"charged_seconds":cap,
        "reason":"Provisional hard-capped GPU reservation for read-only fairness audit; reconciled on exit"})
    write_json(ledger_path, ledger)
    started = time.monotonic()
    timer = threading.Timer(cap-15, lambda:os._exit(124));timer.daemon=True;timer.start()
    try:
        torch.set_num_threads(4)
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        model = AutoModel.from_pretrained(snapshot, local_files_only=True).eval().requires_grad_(False).to("cuda:0")
        texts = [normalized(r["prompt"]) for r in target+source]
        order = sorted(range(len(texts)), key=lambda i:len(texts[i]))
        vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
        at_token_cap = 0
        with torch.inference_mode():
            for start in range(0, len(order), 128):
                indices = order[start:start+128]
                inputs = tokenizer([texts[i] for i in indices], padding=True, truncation=True,
                    max_length=256, return_tensors="pt").to("cuda:0")
                at_token_cap += int((inputs["attention_mask"].sum(dim=1)==256).sum())
                hidden = model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1)
                pooled = (hidden*mask).sum(dim=1)/mask.sum(dim=1).clamp_min(1)
                vectors[indices] = torch.nn.functional.normalize(pooled,dim=-1).cpu().numpy()
                if start % 2048 == 0:
                    print(f"ENCODED {start}/{len(texts)} elapsed={time.monotonic()-started:.1f}s", flush=True)
        del model
        np.save(out / "vectors.npy", vectors, allow_pickle=False)
        target_vectors = torch.from_numpy(vectors[:len(target)]).to("cuda:0")
        source_vectors = vectors[len(target):]
        matches = []
        all_top_indices, all_top_scores = [], []
        with torch.inference_mode():
            for start in range(0, len(source), 256):
                scores = torch.from_numpy(source_vectors[start:start+256]).to("cuda:0") @ target_vectors.T
                values, positions = scores.topk(5,dim=1)
                all_top_indices.append(positions.cpu().numpy())
                all_top_scores.append(values.cpu().numpy())
                for local, (vv, jj) in enumerate(zip(values.cpu().tolist(), positions.cpu().tolist())):
                    row = source[start+local]
                    for score,j in zip(vv,jj):
                        if score >= 0.8 and row["ID_Set"] in group_split:
                            matches.append({"source_id":row["id"],"source_group":row["ID_Set"],
                                "actual_split":split_by_id.get(row["id"],"unselected_group_member"),
                                "family_split":group_split[row["ID_Set"]],"target_id":target[j]["id"],
                                "target_in_track_b":target[j]["semantic_neighbor_count"]>0,
                                "cosine":score,"source_text":row["prompt"],"target_text":target[j]["prompt"]})
        np.save(out / "top5_target_positions.npy",np.concatenate(all_top_indices),allow_pickle=False)
        np.save(out / "top5_cosines.npy",np.concatenate(all_top_scores),allow_pickle=False)
        matches.sort(key=lambda x:x["cosine"],reverse=True)
        pq.write_table(pa.Table.from_pylist(matches),out / "semantic_candidates.parquet")
        threshold_counts = {}
        for threshold in (0.8,0.85,0.9,0.95):
            scopes = {}
            for scope in ("actual", "family"):
                counts = {}
                for split in ("train","val","test"):
                    cc = [x for x in matches if x["cosine"]>=threshold and x[f"{scope}_split"]==split]
                    counts[split] = {"candidate_pairs":len(cc),"source_rows":len({x["source_id"] for x in cc}),
                        "source_groups":len({x["source_group"] for x in cc}),
                        "target_queries":len({x["target_id"] for x in cc}),
                        "track_b_target_queries":len({x["target_id"] for x in cc if x["target_in_track_b"]})}
                scopes[scope] = counts
            threshold_counts[str(threshold)] = scopes
        result = {"identity":identity,"input_hashes":summary["hashes"],
            "counts":{"source":len(source),"target":len(target),"texts_reaching_token_cap":at_token_cap},
            "threshold_counts":threshold_counts,"candidate_file":"semantic_candidates.parquet",
            "target_answers_or_labels_used":False,"weights_updated":False,"top_k_targets_per_source":5,
            "limitations":["Embedding cosine is a screening signal, not a semantic-equivalence label",
                "Top5 retrieval and 256-token prefixes cannot certify the unflagged complement clean",
                "Family matches use unselected paraphrases only to trace source ID_Set lineage; they are not direct training exposures"],
            "gpu_reservation_seconds":time.monotonic()-started}
        write_json(out / "semantic_summary.json",result)
        print(json.dumps({"threshold_counts":threshold_counts,"gpu_seconds":result["gpu_reservation_seconds"]}))
    finally:
        timer.cancel()
        elapsed = time.monotonic()-started
        ledger = json.loads(ledger_path.read_text())
        item = next(x for x in ledger["charged_attempts"] if x["path"]==charge_path)
        item.update(charged_seconds=elapsed,reason="Read-only frozen MiniLM fairness audit, including setup and scoring")
        write_json(ledger_path,ledger)


if __name__ == "__main__":
    main()
