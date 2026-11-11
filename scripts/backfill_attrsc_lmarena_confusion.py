#!/usr/bin/env python3
"""Read-only, CPU-only operational confusion audit for completed streaming trials.

Nothing in this module imports or changes the live campaign implementation.
Historical Qdrant records are parsed as passive data: no pickle deserialization,
class imports, model calls, GPU work, or live-run locks are used.
"""

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import base64
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickletools
import resource
import sqlite3
import struct
import time

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def point_key(number):
    """Existing Qdrant protocol-4 integer key, constructed without unpickling."""
    if 0 <= number <= 255:
        encoded = b"K" + bytes([number])
    elif 0 <= number <= 65535:
        encoded = b"M" + struct.pack("<H", number)
    else:
        encoded = b"J" + struct.pack("<i", number)
    payload = encoded + b"."
    frame = b"\x95" + struct.pack("<Q", len(payload)) if len(payload) >= 4 else b""
    return base64.b64encode(b"\x80\x04" + frame + payload).decode("ascii")


def decode_point(blob):
    """Interpret an allowlisted data-only subset of the historical point format.

    The one known PointStruct global is an inert tag. NEWOBJ/BUILD operate only
    on ordinary dictionaries; REDUCE and all other executable opcodes fail.
    """
    stack, memo = [], {}
    mark = object()
    scalar = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "BINFLOAT",
              "FLOAT", "BININT", "BININT1", "BININT2", "INT", "LONG", "LONG1", "LONG4"}
    class_tag = ("inert_class", "qdrant_client.http.models.models", "PointStruct")
    offset = 0
    operations = iter(pickletools.genops(blob))
    parsed_vector = False
    while True:
        op, value, relative_position = next(operations)
        position = offset + relative_position
        name = op.name
        if name in {"PROTO", "FRAME"}:
            continue
        if name == "BINFLOAT" and not parsed_vector and len(stack) >= 2 and stack[-1] is mark and isinstance(stack[-2], list):
            # Qdrant stores the 4096 floats in ordinary 1000-item APPENDS
            # batches. Inspect every opcode byte, then decode the numeric
            # records in NumPy; this is data parsing, never deserialization.
            records = []
            cursor = position
            dtype = np.dtype([("opcode", "u1"), ("value", ">f8")])
            for begin in range(0, 4096, 1000):
                length = min(1000, 4096 - begin)
                batch = np.frombuffer(blob, dtype=dtype, count=length, offset=cursor)
                if not np.all(batch["opcode"] == ord("G")):
                    raise ValueError("unexpected numeric vector opcode")
                records.extend(batch["value"].tolist())
                cursor += length * 9
                if blob[cursor] != ord("e"):
                    raise ValueError("unexpected numeric vector terminator")
                cursor += 1
                if begin + length < 4096:
                    if blob[cursor] != ord("("):
                        raise ValueError("unexpected numeric vector batch")
                    cursor += 1
            stack.pop()  # original MARK
            stack[-1].extend(records)
            parsed_vector = True
            offset = cursor
            operations = iter(pickletools.genops(blob[cursor:]))
        elif name in scalar:
            stack.append(value)
        elif name == "NONE":
            stack.append(None)
        elif name in {"NEWTRUE", "NEWFALSE"}:
            stack.append(name == "NEWTRUE")
        elif name == "MEMOIZE":
            memo[len(memo)] = stack[-1]
        elif name in {"BINPUT", "LONG_BINPUT", "PUT"}:
            memo[int(value)] = stack[-1]
        elif name in {"BINGET", "LONG_BINGET", "GET"}:
            stack.append(memo[int(value)])
        elif name == "MARK":
            stack.append(mark)
        elif name in {"EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE", "EMPTY_SET"}:
            stack.append({"EMPTY_DICT": dict, "EMPTY_LIST": list,
                          "EMPTY_TUPLE": tuple, "EMPTY_SET": set}[name]())
        elif name == "STACK_GLOBAL":
            cls, module = stack.pop(), stack.pop()
            if (module, cls) != class_tag[1:]:
                raise ValueError("unexpected global in historical point")
            stack.append(class_tag)
        elif name == "NEWOBJ":
            arguments, cls = stack.pop(), stack.pop()
            if cls != class_tag or arguments != ():
                raise ValueError("unexpected historical object construction")
            stack.append({})
        elif name == "BUILD":
            state = stack.pop()
            if not isinstance(state, dict) or not isinstance(stack[-1], dict):
                raise ValueError("unexpected historical object state")
            stack[-1].update(state)
        elif name in {"APPENDS", "SETITEMS", "ADDITEMS"}:
            index = next(i for i in range(len(stack) - 1, -1, -1) if stack[i] is mark)
            values = stack[index + 1:]
            del stack[index:]
            if name == "APPENDS":
                stack[-1].extend(values)
            elif name == "ADDITEMS":
                stack[-1].update(values)
            else:
                if len(values) % 2:
                    raise ValueError("odd historical dictionary items")
                stack[-1].update(zip(values[::2], values[1::2]))
        elif name == "APPEND":
            value = stack.pop()
            stack[-1].append(value)
        elif name == "SETITEM":
            value, key = stack.pop(), stack.pop()
            stack[-1][key] = value
        elif name == "STOP":
            if len(stack) != 1 or not isinstance(stack[0], dict):
                raise ValueError("unexpected historical point stack")
            return stack[0]["__dict__"]
        else:
            raise ValueError(f"unsupported historical data opcode: {name}")
    raise ValueError("historical point has no STOP")


def low_priority():
    os.nice(19)
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    # One numerical thread, idle scheduling, no GPU, and a hard address-space cap.
    resource.setrlimit(resource.RLIMIT_AS, (6 * 1024**3, 6 * 1024**3))


def snapshot(campaign):
    q = json.loads((campaign / "queue.json").read_text())
    active = {}
    for job, row in q["jobs"].items():
        if row["status"] == "running":
            status = json.loads((campaign / "runs" / job / "status.json").read_text())
            active[job] = {"pid": row["pid"], "requests": status.get("requests"),
                           "updated_at": status.get("updated_at")}
    return {"at": time.time(), "active": active}


def load_trial(campaign, method, order, answers):
    folder = campaign / "runs" / method / "6bd991da3939" / "seed_42"
    result = json.loads((folder / "result.json").read_text())
    if result["status"] != "complete" or not result["accounting_complete"]:
        raise ValueError("requires a complete, fully accounted source trial")
    events = [json.loads(line) for line in (folder / "events.jsonl").open()]
    if len(events) != len(order) or result["summary"]["requests"] != len(order):
        raise ValueError("trial length mismatch")
    admitted = []
    active_ids = set()
    counts = Counter()
    avoided = 0
    for position, (qid, event) in enumerate(zip(order, events)):
        if event["position"] != position or event["query_id"] != int(qid):
            raise ValueError("trial is not the frozen order")
        hit = event["kind"] == "hit"
        if event["kind"] not in {"hit", "miss"}:
            raise ValueError("unknown decision")
        admission = event["report"]["admissions"]
        if admission != int(not hit) or event["report"]["memory"]["entries"] != len(active_ids) + admission:
            raise ValueError("requires exact MISS-then-insert history without eviction")
        admitted.append(admission)
        counts["tp" if hit and event["score"]["equivalent"] else "fp" if hit else "misses"] += 1
        if hit:
            origin = int(event["candidate_entry_id"].split(":")[1])
            if origin not in active_ids:
                raise ValueError("candidate is not previously admitted")
            returned = answers[origin]
        else:
            returned = answers[int(qid)]
        if hashlib.sha256(returned.encode()).hexdigest() != event["answer_sha256"]:
            raise ValueError("canonical answer or provenance mismatch")
        if hit and event["score"]["equivalent"]:
            avoided += sum(event["baseline_estimate"].values())
        if admission:
            active_ids.add(int(qid))
    summary = result["summary"]
    if (counts["tp"], counts["fp"], counts["misses"], avoided) != (
            summary["correct_hits"], summary["wrong_hits"], summary["misses"], summary["correct_hit_avoided_tokens"]):
        raise ValueError("events do not match original summary")
    files = {str(p.resolve()): digest(p) for p in (folder / "result.json", folder / "events.jsonl", folder / "billing.jsonl")}
    return {"method": method, "result": result, "events": events,
            "admitted": np.array(admitted, dtype=bool), "files": files}


def availability(vectors, groups, admissions, *, threshold=.8, batch_size=64, reference_block=2048,
                 progress=None):
    """Exact exhaustive search over only prior admitted entries, for MISS rows.

    Search stops only after a valid witness for each relevant method is found.
    TN rows exhaust all prior entries. Sparse pair-graph membership is never used.
    """
    n = len(vectors)
    witnesses = np.full((len(admissions), n), -1, dtype=np.int64)
    similarities = np.full((len(admissions), n), np.nan)
    targets = np.flatnonzero(np.any(np.stack(admissions), axis=0))
    for start in range(0, len(targets), batch_size):
        rows = targets[start:start + batch_size]
        unresolved = np.stack([mask[rows].copy() for mask in admissions])
        for left in range(0, int(rows[-1]), reference_block):
            needed = np.any(unresolved, axis=0)
            if not np.any(needed):
                break
            local = np.flatnonzero(needed)
            query_rows = rows[local]
            right = min(left + reference_block, int(rows[-1]))
            columns = np.arange(left, right)
            scores = vectors[query_rows] @ vectors[left:right].T
            eligible = scores >= threshold
            # Match the original scorer's exact-text shortcut as well as cosine.
            exact = groups[query_rows, None] == groups[None, left:right]
            eligible |= exact
            # Scalar float64 dot recheck avoids GEMM-order ambiguity at the boundary.
            for r, c in np.argwhere(np.abs(scores - threshold) < 1e-12):
                eligible[r, c] = exact[r, c] or float(np.dot(vectors[query_rows[r]], vectors[left + c])) >= threshold
            earlier = columns[None, :] < query_rows[:, None]
            for method, mask in enumerate(admissions):
                valid = eligible & earlier & mask[None, left:right] & unresolved[method, local, None]
                found = np.flatnonzero(np.any(valid, axis=1))
                if len(found):
                    first = np.argmax(valid[found], axis=1)
                    qrows = query_rows[found]
                    witnesses[method, qrows] = columns[first]
                    similarities[method, qrows] = np.where(exact[found, first], 1., scores[found, first])
                    unresolved[method, local[found]] = False
        if progress:
            progress(min(start + len(rows), len(targets)), len(targets))
    return witnesses, similarities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, default=ROOT / "results/attrsc_lmarena_streaming_v2/p5_formal")
    parser.add_argument("--database", type=Path, default=ROOT / "data/lmarena_arena_human_preference_140k_qa/qdrant_qwen3_embedding_8b/collection/lmarena_qa_answers_qwen3_embedding_8b/storage.sqlite")
    args = parser.parse_args()
    low_priority()
    started = time.time()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError("audit output must be new")
    if out.is_relative_to(args.campaign.resolve()):
        raise ValueError("audit output must be outside the live campaign")
    out.mkdir(parents=True)
    campaign = json.loads((args.campaign / "campaign.json").read_text())
    protected = {str(p.resolve()): digest(p) for p in (args.campaign / "campaign.json", args.campaign / "control.json")}
    before = snapshot(args.campaign)
    write_json(out / "live-before.json", before)
    bundle = Path(campaign["bundle_directory"])
    manifest = json.loads((bundle / "manifest.json").read_text())
    protocol = json.loads((bundle / "protocol.json").read_text())
    source_path = Path(manifest["source"]["files"]["queries"]["path"])
    if digest(source_path) != manifest["source"]["files"]["queries"]["sha256"]:
        raise ValueError("source hash changed")
    table = pq.read_table(source_path, columns=["id", "source_row_id", protocol["dataset"]["canonical_answer_column"]], use_threads=False).to_pydict()
    answers = dict(zip(table["id"], table[protocol["dataset"]["canonical_answer_column"]]))
    source_ids = dict(zip(table["id"], table["source_row_id"]))
    order = np.load(bundle / "order_seed_42.npy", allow_pickle=False)
    if len(set(order.tolist())) != len(order) or len(order) != campaign["query_count"]:
        raise ValueError("invalid order")
    trials = [load_trial(args.campaign, method, order, answers) for method in ("attrsc", "gptcache")]
    for trial in trials:
        protected.update(trial["files"])
    print("Source trials validated", flush=True)
    vectors_path = out / "answer_vectors.npy"
    vectors = np.lib.format.open_memmap(vectors_path, mode="w+", dtype=np.float64, shape=(len(order), 4096))
    selected_digest = hashlib.sha256()
    fallback_ids = []
    group_by_answer = {}
    groups = np.empty(len(order), dtype=np.int64)
    db = sqlite3.connect(f"file:{args.database.resolve()}?mode=ro", uri=True)
    db.execute("PRAGMA query_only = ON")
    db.execute("PRAGMA cache_size = -4096")
    for position, qid_raw in enumerate(order):
        qid = int(qid_raw)
        sid = source_ids[qid]
        row = db.execute("SELECT point FROM points WHERE id = ?", (point_key(sid),)).fetchone()
        if row is None:
            raise ValueError(f"missing source vector: {sid}")
        selected_digest.update(struct.pack("<q", qid) + row[0])
        point = decode_point(row[0])
        payload = point["payload"]
        if point["id"] != sid or payload["row_index"] != sid or payload["role"] != "answer" or payload["text"] != answers[qid]:
            raise ValueError(f"historical answer vector/text mismatch: {qid}")
        raw = point["vector"]
        if isinstance(raw, dict):
            raw = raw[""]
        vector = np.asarray(raw, dtype=np.float32).astype(np.float64)
        norm = np.linalg.norm(vector)
        if vector.shape != (4096,) or not np.isfinite(vector).all() or norm <= 0:
            raise ValueError("invalid answer vector")
        vectors[position] = vector / norm
        groups[position] = group_by_answer.setdefault(answers[qid], len(group_by_answer))
        if payload.get("embedding_strategy"):
            fallback_ids.append(qid)
        if position % 2000 == 0:
            print(f"Vectors {position}/{len(order)}", flush=True)
            write_json(out / "progress.json", {"phase": "vectors", "done": position, "total": len(order), "updated_at": time.time()})
    db.close()
    vectors.flush()
    positions = {int(qid): pos for pos, qid in enumerate(order)}
    audits = {}
    for trial in trials:
        errors, flips = [], []
        for pos, event in enumerate(trial["events"]):
            if event["kind"] != "hit":
                continue
            origin = int(event["candidate_entry_id"].split(":")[1])
            other = positions[origin]
            score = 1. if groups[pos] == groups[other] else float(np.clip(np.dot(vectors[pos], vectors[other]), -1, 1))
            errors.append(abs(score - event["score"]["similarity"]))
            if (score >= .8) != event["score"]["equivalent"]:
                flips.append({"position": pos, "query_id": event["query_id"], "origin_query_id": origin,
                              "original": event["score"], "offline_similarity": score})
        audits[trial["method"]] = {"checked_hits": len(errors), "label_disagreements": len(flips),
                                   "max_absolute_similarity_error": max(errors),
                                   "median_absolute_similarity_error": float(np.median(errors)), "disagreements": flips}
    write_json(out / "embedding-compatibility.json", {"methods": audits, "fallback_query_ids": fallback_ids,
               "note": "Historical frozen vectors are not asserted bitwise equal to live service vectors. Original HIT labels are retained."})
    print("Compatibility", json.dumps({k: {x:y for x,y in v.items() if x != 'disagreements'} for k,v in audits.items()}), flush=True)
    def progress(done, total):
        write_json(out / "progress.json", {"phase": "availability", "done": done, "total": total,
                                          "updated_at": time.time(), "elapsed_seconds": time.time()-started})
        print(f"Availability {done}/{total}; elapsed {time.time()-started:.1f}s", flush=True)
    witnesses, similarities = availability(vectors, groups, [t["admitted"] for t in trials], progress=progress)
    results = {}
    for method_index, trial in enumerate(trials):
        counts = Counter()
        with (out / f"{trial['method']}-confusion.jsonl").open("x") as handle:
            for pos, event in enumerate(trial["events"]):
                witness = int(witnesses[method_index, pos])
                outcome = ("tp" if event["score"]["equivalent"] else "fp") if event["kind"] == "hit" else ("fn" if witness >= 0 else "tn")
                counts[outcome] += 1
                row = {"position": pos, "query_id": event["query_id"], "decision": event["kind"], "outcome": outcome}
                if event["kind"] == "miss":
                    row.update(reusable_answer_available=witness >= 0, witness_position=witness if witness >= 0 else None,
                               witness_query_id=int(order[witness]) if witness >= 0 else None,
                               witness_similarity=float(similarities[method_index, pos]) if witness >= 0 else None)
                    if witness >= 0 and not (witness < pos and trial["admitted"][witness]):
                        raise AssertionError("noncausal witness")
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        assert sum(counts.values()) == len(order)
        summary = trial["result"]["summary"]
        assert counts["tp"] == summary["correct_hits"] and counts["fp"] == summary["wrong_hits"]
        assert counts["tn"] + counts["fn"] == summary["misses"]
        results[trial["method"]] = {"counts": {k: counts[k] for k in ("tp", "fp", "tn", "fn")},
               "requests": len(order), "hit_precision": counts["tp"]/(counts["tp"]+counts["fp"]),
               "operational_fpr": counts["fp"]/(counts["fp"]+counts["tn"]),
               "net_tokens_saved_per_query": summary["net_tokens_per_request"],
               "net_correct_hit_token_savings": summary["net_correct_hit_token_savings"],
               "original_hit_labels_preserved": True,
               "oracle_scope": "all prior admitted canonical answers; historical frozen Qwen vectors, cosine >= 0.8 or identical text",
               "embedding_compatibility": {k:v for k,v in audits[trial["method"]].items() if k != "disagreements"}}
    after = snapshot(args.campaign)
    write_json(out / "live-after.json", after)
    changed = [path for path, old in protected.items() if digest(path) != old]
    if changed:
        raise ValueError(f"protected inputs changed: {changed}")
    receipt = {"schema": 1, "created_at": datetime.now(timezone.utc).isoformat(), "results": results,
               "kind": "supplemental_offline_operational_confusion; original HIT labels and token ledger retained",
               "definitions": {"tp": "HIT with correct returned answer", "fp": "HIT with incorrect returned answer",
                               "fn": "MISS with at least one equivalent answer admitted before the decision",
                               "tn": "MISS without any equivalent answer admitted before the decision"},
               "files_sha256": {**protected, str(vectors_path): digest(vectors_path)},
               "source_point_blobs_sha256_in_order": selected_digest.hexdigest(),
               "source_database": str(args.database.resolve()), "runtime_seconds": time.time()-started,
               "resources": {"threads": 1, "scheduler": "SCHED_IDLE", "nice": os.getpriority(os.PRIO_PROCESS,0),
                             "gpu": False, "network_model_calls": 0, "max_address_space_bytes": 6*1024**3,
                             "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024},
               "protected_files_unchanged": not changed, "live_campaign_before": before, "live_campaign_after": after}
    write_json(out / "summary.json", receipt)
    lines = ["# Seed 42 offline operational confusion", "", "Original decisions, HIT labels, and token ledgers are unchanged.",
             "MISS availability is exhaustively scored against earlier admitted answers using historical frozen Qwen vectors.", "",
             "| Method | TP | FP | TN | FN | Hit Precision | Operational FPR | Net Tokens Saved / Query |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for method, row in results.items():
        c = row["counts"]
        lines.append(f"| {method} | {c['tp']} | {c['fp']} | {c['tn']} | {c['fn']} | {row['hit_precision']:.4%} | {row['operational_fpr']:.4%} | {row['net_tokens_saved_per_query']:.4f} |")
    lines.extend(["", "Operational FPR = FP / (FP + TN); wrong retrieval remains FP even when a correct answer exists elsewhere in cache.",
                  "Historical embedding compatibility details are in embedding-compatibility.json; this is a supplemental offline oracle, not a bitwise replay of live embeddings."])
    (out / "report.md").write_text("\n".join(lines) + "\n")
    write_json(out / "progress.json", {"phase": "complete", "updated_at": time.time()})
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
