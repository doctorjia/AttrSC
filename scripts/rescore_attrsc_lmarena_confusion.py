#!/usr/bin/env python3
"""Produce a coherent frozen-vector supplement after the read-only MISS audit.

The realized decision/cache trajectory stays fixed. All HIT correctness, MISS
availability and correct-hit token credit use one frozen answer-cosine oracle.
Original live results and the original-label backfill are retained separately.
"""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

spec = importlib.util.spec_from_file_location("offline_confusion", Path(__file__).with_name("backfill_attrsc_lmarena_confusion.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def rescore(events, miss_audit, vectors, positions, answers, original):
    counts = Counter()
    credit = 0
    changes = []
    rows = []
    for event, prior in zip(events, miss_audit, strict=True):
        pos = event["position"]
        qid = event["query_id"]
        if (prior["position"], prior["query_id"]) != (pos, qid):
            raise ValueError("supplement row differs from original event")
        row = dict(prior)
        if event["kind"] == "hit":
            origin = int(event["candidate_entry_id"].split(":")[1])
            j = positions[origin]
            score = (1. if answers[qid] == answers[origin] else
                     float(np.clip(np.dot(vectors[pos], vectors[j]), -1., 1.)))
            correct = score >= .8
            outcome = "tp" if correct else "fp"
            row.update(outcome=outcome, offline_similarity=score, original_outcome=prior["outcome"])
            if correct:
                credit += sum(event["baseline_estimate"].values())
            if correct != event["score"]["equivalent"]:
                changes.append({"position": pos, "query_id": qid, "origin_query_id": origin,
                                "original_similarity": event["score"]["similarity"],
                                "offline_similarity": score, "original_outcome": prior["outcome"],
                                "offline_outcome": outcome,
                                "baseline_tokens": sum(event["baseline_estimate"].values())})
        else:
            outcome = row["outcome"]
            if outcome not in {"tn", "fn"}:
                raise ValueError("MISS must have a completed availability audit")
        counts[outcome] += 1
        rows.append(row)
    n = sum(counts.values())
    if n != original["requests"] or counts["tp"] + counts["fp"] != original["hits"]:
        raise ValueError("fixed decision trajectory changed")
    net = credit - original["actual_extra_llm_tokens"]
    result = {"requests": n, "counts": {key: counts[key] for key in ("tp", "fp", "tn", "fn")},
              "hit_precision": counts["tp"] / (counts["tp"] + counts["fp"]),
              "operational_fpr": counts["fp"] / (counts["fp"] + counts["tn"]),
              "correct_hit_avoided_tokens": credit, "actual_extra_llm_tokens": original["actual_extra_llm_tokens"],
              "net_correct_hit_token_savings": net, "net_tokens_saved_per_query": net / n,
              "changed_hit_labels": len(changes), "label_changes": changes,
              "original_live_hit_precision": original["correct_hits"] / original["hits"],
              "original_live_net_tokens_saved_per_query": original["net_tokens_per_request"]}
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-directory", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, default=audit.ROOT / "results/attrsc_lmarena_streaming_v2/p5_formal")
    args = parser.parse_args()
    audit.low_priority()
    directory = args.audit_directory.resolve()
    if directory.is_relative_to(args.campaign.resolve()):
        raise ValueError("output must be separate from live campaign")
    if (directory / "consistent-summary.json").exists():
        raise FileExistsError("consistent supplement already exists")
    basis = json.loads((directory / "summary.json").read_text())
    for path, expected in basis["files_sha256"].items():
        if audit.digest(Path(path)) != expected:
            raise ValueError(f"audit source changed: {path}")
    campaign = json.loads((args.campaign / "campaign.json").read_text())
    bundle = Path(campaign["bundle_directory"])
    order = np.load(bundle / "order_seed_42.npy", allow_pickle=False)
    positions = {int(qid): position for position, qid in enumerate(order)}
    manifest = json.loads((bundle / "manifest.json").read_text())
    source = Path(manifest["source"]["files"]["queries"]["path"])
    if audit.digest(source) != manifest["source"]["files"]["queries"]["sha256"]:
        raise ValueError("canonical source changed")
    table = pq.read_table(source, columns=["id", "response_gpt-4.1-nano"], use_threads=False).to_pydict()
    answers = dict(zip(table["id"], table["response_gpt-4.1-nano"]))
    vectors = np.load(directory / "answer_vectors.npy", mmap_mode="r", allow_pickle=False)
    results = {}
    for method in ("attrsc", "gptcache"):
        original_folder = args.campaign / "runs" / method / "6bd991da3939" / "seed_42"
        original = json.loads((original_folder / "result.json").read_text())["summary"]
        with (original_folder / "events.jsonl").open() as eh, (directory / f"{method}-confusion.jsonl").open() as mh:
            result, rows = rescore((json.loads(x) for x in eh), (json.loads(x) for x in mh),
                                  vectors, positions, answers, original)
        with (directory / f"{method}-confusion-consistent.jsonl").open("x") as handle:
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        results[method] = result
    receipt = {"schema": 1, "kind": "consistent_frozen_vector_offline_supplement_on_realized_trajectory",
               "oracle": "historical Qwen3-embedding:8b answer vectors; float64 normalized cosine >= 0.8, identical-text shortcut",
               "original_live_trial_results_modified": False, "decision_and_admission_trajectory_modified": False,
               "offline_availability_and_hit_scores_use_same_vectors": True,
               "note": "Historical vectors differ numerically from the live service. This is a supplementary offline rescore, not a bitwise reconstruction of missing live MISS labels.",
               "original_label_supplement": str(directory / "summary.json"),
               "original_audit_sha256": audit.digest(directory / "summary.json"),
               "query_source_sha256": audit.digest(source), "results": results}
    audit.write_json(directory / "consistent-summary.json", receipt)
    lines = ["# AttrSC 与 GPTCache：seed 42 离线补评", "",
             "本表固定原始查询、决策和缓存插入历史，统一使用历史 Qwen 答案向量判定 HIT 正误和 MISS 可复用性。",
             "历史向量与原实时服务存在数值差异，因此这是独立的离线补充评分，不覆盖正式实验结果。", "",
             "| 方法 | TP | FP | TN | FN | Hit Precision | operational FPR | Net Tokens Saved / Query |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for method, row in results.items():
        c = row["counts"]
        lines.append(f"| {method} | {c['tp']} | {c['fp']} | {c['tn']} | {c['fn']} | {row['hit_precision']:.4%} | {row['operational_fpr']:.4%} | {row['net_tokens_saved_per_query']:.4f} |")
    lines.extend(["", "TP：正确 HIT；FP：错误 HIT；FN：MISS 时已有等价缓存答案；TN：MISS 时无等价缓存答案。",
                  "operational FPR = FP/(FP+TN)。错误选择仍计 FP，即使另一个缓存答案正确。",
                  "净节省 = 正确 HIT 避免的原始估算生成 tokens − 原账本额外 LLM tokens；CPU/GPU 时间独立计量。", "",
                  "## 与原实时评分的差异", "",
                  "| 方法 | HIT 判定变化次数 | 原 Hit Precision | 原 Net Tokens Saved / Query |",
                  "| --- | ---: | ---: | ---: |"])
    for method, row in results.items():
        lines.append(f"| {method} | {row['changed_hit_labels']} | {row['original_live_hit_precision']:.4%} | {row['original_live_net_tokens_saved_per_query']:.4f} |")
    lines.extend(["", "逐查询分类、FN 的历史缓存见证、所有 HIT 判定变化和源文件哈希均保存在同目录。",
                  "保留原 HIT 标签、仅使用历史向量拆分 MISS 的辅助表另见 report.md；它不是统一 oracle 的主补评表。"])
    (directory / "consistent-report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({method: {k:v for k,v in row.items() if k != 'label_changes'} for method,row in results.items()}), flush=True)


if __name__ == "__main__":
    main()
