#!/usr/bin/env python
"""Source-only end-to-end audit required before formal training."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline.mvr_cache.common import bootstrap, sha256, write_json
bootstrap()
import numpy as np
import pyarrow.parquet as pq
from baseline.mvr_cache.oracle import PairwiseAnswerOracle
from baseline.mvr_cache.runtime import TrainedMaxSimSplitter
from vcache.vcache_core.splitter.embedding_model import EmbeddingModel
from scripts.eval_mvr_cache_attrsc_lmarena import build_cache


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-run", type=Path, required=True)
    p.add_argument("--test-report", type=Path, required=True)
    args = p.parse_args()
    gate = json.loads((args.pilot_run / "gate.json").read_text())
    checkpoint = args.pilot_run / "splitter.ckpt"
    if not gate["passed"] or sha256(checkpoint) != gate["checkpoint_sha256"]:
        raise ValueError("Pilot checkpoint gate/hash failed")
    suites = ET.parse(args.test_report).getroot().iter("testsuite")
    suites = list(suites)
    if not suites or any(int(s.get("failures", 0))+int(s.get("errors", 0)) for s in suites):
        raise ValueError("Pairwise online-feedback tests failed")
    rows = pq.read_table(ROOT / "data/mvr_cache_training/pilot_train.parquet").to_pylist()[:32]
    labels = {label: i for i,label in enumerate(sorted({r['ID_Set'] for r in rows}))}
    vectors = np.eye(len(labels), dtype=np.float32)[[labels[r["ID_Set"]] for r in rows]]
    oracle = PairwiseAnswerOracle(np.arange(len(rows)), vectors)
    model = EmbeddingModel(device="cuda:0")
    splitter = TrainedMaxSimSplitter(checkpoint, model)
    cache, engine, policy = build_cache(splitter, oracle, capacity=128)
    traces = []
    try:
        for qid, row in enumerate(rows):
            before = oracle.calls
            engine.set_next_response(f"source-equivalence-group-{row['ID_Set']}")
            hit, response, returned, candidate = cache.infer_with_cache_info(prompt=row["prompt"], id_set=qid)
            if hit and oracle.calls != before:
                raise AssertionError("EXPLOIT received oracle feedback")
            if oracle.calls-before not in (0, 1):
                raise AssertionError("Unexpected feedback count")
            size = policy.cache.vector_db_size()
            if len(policy._mv_index._indexed_parents) != size:
                raise AssertionError("Segment indexing failed")
            traces.append({"query_id": qid, "hit": hit, "feedback_calls": oracle.calls-before,
                           "candidate_id": candidate.id_set if candidate.embedding_id >= 0 else None,
                           "cache_size": size, "maxsim": policy.last_score})
    finally:
        policy.close()
    if not oracle.calls:
        raise AssertionError("Source smoke did not exercise online feedback")
    report = {"passed": True, "queries": len(rows), "feedback_calls": oracle.calls,
              "hits": sum(r["hit"] for r in traces), "traces": traces,
              "oracle": "source ID_Set labels represented as orthogonal answer vectors; not target metrics",
              "target_queries_or_labels_used": False}
    audit_path = args.pilot_run / "online-feedback-audit.json"
    write_json(audit_path, report)
    gate.update({"online_feedback_audit": {"passed": True, "path": str(audit_path), "sha256": sha256(audit_path)},
                 "unit_tests": {"path": str(args.test_report), "sha256": sha256(args.test_report)},
                 "pilot_run": str(args.pilot_run)})
    write_json(ROOT / "results/mvr_cache/training/pilot/gate.json", gate)
    print(json.dumps({k:v for k,v in report.items() if k != "traces"}, indent=2))


if __name__ == "__main__":
    main()
