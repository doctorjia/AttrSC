#!/usr/bin/env python
"""One-shot source holdout diagnostic after checkpoint selection; no target tuning."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline.mvr_cache.common import bootstrap, sha256, write_json
bootstrap()
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from baseline.mvr_cache.runtime import TrainedMaxSimSplitter, SynchronousVerifiedSplitterPolicy
from vcache.vcache_core.splitter.embedding_model import EmbeddingModel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("Holdout diagnostics are immutable; do not repeatedly tune on them")
    torch.set_num_threads(4)
    artifact = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    data = ROOT / "data/mvr_cache_training"
    if artifact["metadata"]["stage"] != "formal" or artifact["metadata"]["data_manifest_sha256"] != sha256(data / "manifest.json"):
        raise ValueError("Expected a selected formal checkpoint on the frozen source split")
    pairs = json.loads((data / "test_pairs.json").read_text())
    model = EmbeddingModel(device=args.device)
    splitter = TrainedMaxSimSplitter(args.checkpoint, model, args.device)
    tensors, full = {}, {}
    started = time.monotonic()
    for i, text in enumerate(sorted({r[k] for r in pairs for k in ["sentence_1", "sentence_2"]})):
        enc = splitter.encode_text(text)
        tensors[text] = splitter.split_text_return_maxsim_tensor_from_encoded(enc)
        full[text] = enc["pooled_no_cls"]
        if i % 100 == 0:
            print(f"SOURCE_HOLDOUT encoded={i}", flush=True)
    scores, pooled, labels = [], [], []
    for pair in pairs:
        a, b = pair["sentence_1"], pair["sentence_2"]
        cosine = SynchronousVerifiedSplitterPolicy._cos01(full[a], full[b])
        maxsim = SynchronousVerifiedSplitterPolicy._maxsim_from_tensors(tensors[a], tensors[b])
        scores.append(0.5*(cosine+maxsim)); pooled.append(cosine); labels.append(pair["correct"])
    def summarize(values):
        return {"auroc": float(roc_auc_score(labels, values)),
                "average_precision": float(average_precision_score(labels, values)),
                "positive_mean_score": float(np.mean([s for s,y in zip(values,labels) if y])),
                "negative_mean_score": float(np.mean([s for s,y in zip(values,labels) if not y]))}
    write_json(args.out, {"checkpoint_sha256": sha256(args.checkpoint), "pairs": len(pairs),
        "test_pairs_sha256": sha256(data / "test_pairs.json"), "learned_maxsim": summarize(scores),
        "whole_query_bge_baseline": summarize(pooled), "wall_seconds": time.monotonic()-started,
        "baseline_pooling": "fullcos reward component: mean without CLS/SEP, not the native retrieval pooling",
        "device": args.device, "target_data_used": False,
        "interpretation": "Balanced source ID_Set pair diagnostic; not target cache hit rate or delta guarantee"})
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
