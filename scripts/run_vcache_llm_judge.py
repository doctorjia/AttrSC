#!/usr/bin/env python3
"""Launch/resume one default vCache seed-42 run with paid post-MISS LLM feedback."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import copy
from datetime import datetime
import fcntl
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from time import perf_counter, sleep, time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.lmarena_stream.checkpoint import CheckpointStore, atomic_json, digest
from benchmarks.lmarena_stream.durable import DurableLog, charge_recovery, reconcile_billing
from benchmarks.lmarena_stream.engine import EvaluationFailure, event_dict
from benchmarks.lmarena_stream.vcache_judge import JUDGE_SYSTEM, JUDGE_SCHEMA, ReuseJudge, PersistentEmbedding, repair_incomplete_tail


def implementation_hash():
    import vcache
    paths = list((ROOT / "benchmarks/lmarena_stream").glob("*.py"))
    paths += [ROOT / "benchmarks/lmarena_stream/adapters" / name for name in ("vcache.py", "common.py")]
    paths += list(Path(vcache.__file__).parent.rglob("*.py")) + [Path(__file__)]
    h = hashlib.sha256()
    for p in sorted(set(paths)):
        h.update(str(p).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def environment_snapshot():
    result = {}
    for package in ("numpy", "scipy", "scikit-learn", "hnswlib", "httpx", "transformers", "pyarrow"):
        try:
            result[package] = {"version": importlib.metadata.version(package)}
        except importlib.metadata.PackageNotFoundError:
            module = __import__(package)
            path = Path(inspect.getfile(module))
            result[package] = {"version": None, "path": str(path), "sha256": digest(path)}
    return result


def check_models(services):
    import httpx
    result = {}
    for role, model, key in (("judge", "qwen3.5:9b", "generation_url"),
                              ("embedding", "qwen3-embedding:8b", "embedding_url")):
        url = services[key].rstrip("/").removesuffix("/v1")
        response = httpx.get(url + "/api/tags", timeout=10, trust_env=False)
        response.raise_for_status()
        found = [m for m in response.json()["models"] if m["name"] == model]
        if len(found) != 1:
            raise ValueError(f"existing local model unavailable: {role}/{model}")
        result[role] = {"name": model, "digest": found[0]["digest"]}
    return result


def source_binding(source):
    return {k: source.verification[k] for k in ("manifest_sha256", "protocol_sha256", "counts", "seeds")}


def prepare(directory):
    from benchmarks.lmarena_stream.runner import BundleSource
    old = json.loads((ROOT / "results/attrsc_lmarena_streaming_v2/p5_formal/campaign.json").read_text())
    source = BundleSource(Path(old["bundle_directory"]))
    if source.query_count != 42580:
        raise ValueError("unexpected population")
    services = old["services"]
    config = {"protocol_id": "attrsc_lmarena_vcache_llm_judge_v1", "seed": 42,
              "expected_requests": source.query_count, "bundle_directory": old["bundle_directory"],
              "source_verification": source_binding(source),
              "parameters": {"delta": .02, "min_real_observations": 4,
                             "synthetic_anchor_count": 2, "fixed_cosine_fallback": False},
              "services": services, "models": check_models(services),
              "judge": {"system": JUDGE_SYSTEM, "schema": JUDGE_SCHEMA, "context": 131072,
                        "max_tokens": 128, "attempts": 2, "temperature": 0, "think": False,
                        "num_batch": 32, "feedback": "MISS candidate only; never HIT",
                        "criterion": "query-conditioned answer reuse relative to canonical answer"},
              "miss_response": "canonical replay; no live generation",
              "online_feedback": "LLM verdict replaces cosine; no fallback on judge failure",
              "evaluation": {"during_stream": "private answer cosine >= .8; proxy only",
                             "after_stream": "fresh LLM calls on all HITs; no feedback to policy",
                             "audit_model": "qwen3.5:9b",
                             "limitation": "same judge model/rubric; not independent human ground truth"},
              "embedding_memo": {"mode": "exact-text SQLite; on-demand; new current-runtime vectors only",
                                 "runtime": {"model": "qwen3-embedding:8b", "dimension": 4096,
                                             "num_batch": [32, 16], "num_ctx": 32768, "truncate": True}},
              "checkpoint_every": 500, "reserve_bytes": 5 * 1024**3,
              "implementation_sha256": implementation_hash(),
              "environment": environment_snapshot(),
              "created_at_hong_kong": datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat()}
    directory.mkdir(parents=True, exist_ok=False)
    atomic_json(directory / "config.json", config)
    atomic_json(directory / "status.json", {"status": "prepared", "expected_requests": 42580, "requests": 0})
    print(json.dumps({"directory": str(directory), "seed": 42, "total_observation_gate": 6}))


def load_config(directory):
    config = json.loads((directory / "config.json").read_text())
    if config["implementation_sha256"] != implementation_hash():
        raise ValueError("implementation changed; refusing mixed-code checkpoint/run")
    if environment_snapshot() != config["environment"]:
        raise ValueError("runtime package versions changed")
    if check_models(config["services"]) != config["models"]:
        raise ValueError("local model digests changed")
    return config


def tokenizer(config):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config["services"]["tokenizer_directory"], local_files_only=True)


def judge_for(directory, config, tok, *, role="online_feedback"):
    return ReuseJudge(directory / ("judge.jsonl" if role == "online_feedback" else "hit-audit-billing.jsonl"),
                      base_url=config["services"]["generation_url"], model=config["models"]["judge"]["name"],
                      seed=config["seed"], tokenizer=tok, reserve=config["reserve_bytes"], role=role,
                      **{k: config["judge"][k] for k in ("context", "max_tokens", "attempts")})


def run(directory, stop_after=None):
    from benchmarks.lmarena_stream.adapters.vcache import VCacheOnline
    from benchmarks.lmarena_stream.embedding import EmbeddingUsage, StableOllamaEmbedding
    from benchmarks.lmarena_stream.policy_state import export_policy, restore_policy
    from benchmarks.lmarena_stream.runner import BundleSource
    from benchmarks.lmarena_stream.scoring import CosineAnswerScorer, GenerationEstimator
    from benchmarks.lmarena_stream.formal import curves
    lock = (directory / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = load_config(directory)
    prior_path = directory / "result.json"
    previous = json.loads(prior_path.read_text()) if prior_path.exists() else {}
    if previous.get("status") == "complete":
        return
    prior_status = json.loads((directory / "status.json").read_text())
    hard_interruption = prior_status.get("status") == "running"
    if previous:
        archive = directory / "attempts"
        archive.mkdir(exist_ok=True)
        atomic_json(archive / f"result-{time():.6f}.json", previous)
    source = BundleSource(Path(config["bundle_directory"]))
    if source_binding(source) != config["source_verification"]:
        raise ValueError("source/order verification changed")
    binding = {"config_sha256": digest(directory / "config.json")}
    store = CheckpointStore(directory / "checkpoints", binding, reserve_bytes=config["reserve_bytes"])
    saved = store.load()
    events = DurableLog(directory / "events.jsonl", committed_bytes=saved["event_bytes"] if saved else None,
                        reserve=config["reserve_bytes"], maximum=512 * 1024**2)
    usage = EmbeddingUsage(directory / "embedding-usage.jsonl", config["reserve_bytes"])
    physical = StableOllamaEmbedding(config["services"]["embedding_url"],
                                    lock_path=directory / "embedding.lock", observer=usage.observer("shared_exact_text"))
    encoder = PersistentEmbedding(directory / "embeddings.sqlite3", physical,
                                  {"model": config["models"]["embedding"], "runtime": config["embedding_memo"]["runtime"]})
    tok = tokenizer(config)
    judge = judge_for(directory, config, tok)
    scorer = CosineAnswerScorer(encoder.encode)
    estimator = GenerationEstimator(lambda q: len(tok.apply_chat_template([{"role": "user", "content": q}],
                    tokenize=True, add_generation_prompt=True, enable_thinking=False)),
                    lambda a: len(tok.encode(a, add_special_tokens=False)),
                    model="qwen3.5:9b", tokenizer=config["services"]["tokenizer_directory"])
    policy = VCacheOnline(encoder, **config["parameters"])
    progress = {"status": "running", "phase": "initializing", "requests": saved["engine"]["cursor"] if saved else 0,
                "expected_requests": source.query_count, "seed": 42, "pid": os.getpid(),
                "checkpoint_cursor": saved["engine"]["cursor"] if saved else 0,
                "started_at": time(), "last_event_at": None}
    counts = Counter(saved["counts"] if saved else {})
    audit = {}
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    original_decide, original_judge = policy.decide, judge.judge
    def decide(query):
        nonlocal audit
        progress.update(phase="decide_embedding", position=query.position, phase_started_at=time())
        judge.position = query.position
        judge.last = None
        step = original_decide(query)
        audit = {"candidate_query_id": None, "similarity": None, "real_observations_before": 0,
                 "total_observations_before": 0, "eligible": False, "fit_valid": False, "tau": None,
                 "reason": "empty_cache"}
        if policy._probe is not None:
            similarity, key, candidate = policy._probe
            m = policy.cache.get_metadata(key)
            eligible = policy.gate.eligible(m)
            valid = policy.gate.fitted_counts.get(key) == len(m.observations)
            tau = (policy.gate.native._get_tau(var_t=m.var_t, s=round(similarity, 3),
                    t_hat=m.t_hat, metadata=copy(m)) if eligible and valid else None)
            audit = {"candidate_query_id": candidate.origin_query_id, "similarity": float(similarity),
                     "total_observations_before": len(m.observations),
                     "real_observations_before": len(m.observations) - 2,
                     "eligible": eligible, "fit_valid": valid,
                     "tau": float(tau) if tau is not None and math.isfinite(tau) else None,
                     "reason": ("observation_gate" if not eligible else "fit_failure" if not valid
                                else "bayesian_exploit" if step.action.kind == "hit" else "bayesian_explore")}
        progress.update(phase="private_scoring", phase_started_at=time())
        return step
    def judged(*args):
        progress.update(phase="online_judge", phase_started_at=time())
        return original_judge(*args)
    policy.decide, judge.judge = decide, judged
    def sink(event):
        counts.update(requests=1, hits=int(event.kind == "hit"), misses=int(event.kind == "miss"),
                      correct_hits_proxy=int(event.kind == "hit" and event.score.equivalent),
                      wrong_hits_proxy=int(event.kind == "hit" and not event.score.equivalent),
                      real_observations=event.real_observations, admissions=event.report.admissions)
        payload = event_dict(event)
        payload.update(vcache_audit=audit, online_judge=judge.last, evaluation_label="answer_cosine_proxy")
        events.write(payload)
        progress.update(**dict(counts), phase="boundary", last_event_at=time())
        if (event.position + 1) % 100 == 0 or event.position < 3:
            print(json.dumps({"requests": event.position + 1, "counts": dict(counts),
                              "judge": judge.summary(), "elapsed_seconds": perf_counter() - started}), flush=True)
    def checkpoint(p, state):
        progress.update(phase="checkpoint", phase_started_at=time())
        store.save({"engine": state, "policy": export_policy(p), "event_bytes": events.offset, "counts": dict(counts)})
        progress.update(checkpoint_cursor=state["cursor"], phase="boundary")
    if saved:
        lost = events.tail_costs
        # All physical judge calls, including uncommitted/invalid attempts, survive rollback.
        bucket = saved["engine"]["ledger"]["costs"].get("judge", {})
        lost["judge"] = {key: max(0, judge.totals[key] - bucket.get(key, 0))
                         for key in ("calls", "input_tokens", "output_tokens", "seconds")}
        charge_recovery(saved["engine"], lost)
    halt = threading.Event()
    def heartbeat():
        while not halt.wait(5):
            atomic_json(directory / "status.json", {**progress, "judge": judge.summary(), "updated_at": time()})
    started = perf_counter()
    atomic_json(directory / "status.json", {**progress, "updated_at": time()})
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    result_record = {"status": "failed", "binding": binding, "seed": 42, "parameters": config["parameters"]}
    raised = None
    try:
        engine = source.engine(42, scorer=scorer, estimator=estimator, miss_feedback_judge=judge,
                               event_sink=sink, checkpoint_every=config["checkpoint_every"],
                               run_metadata={"config_sha256": binding["config_sha256"],
                                             "feedback": "paid_llm_judge", "score": "private_cosine_proxy"})
        result = engine.run(lambda: policy, seed=42, resume_state=saved["engine"] if saved else None,
                            restore_policy=(lambda p: restore_policy(p, saved["policy"])) if saved else None,
                            checkpoint=checkpoint,
                            stop_requested=lambda: stopping or (stop_after is not None and progress["requests"] >= stop_after))
        result_record.update(status=result.summary["status"], summary=result.summary, diagnostics=policy.diagnostics())
        if result_record["status"] == "complete":
            atomic_json(directory / "curves.json", curves(directory / "events.jsonl"))
    except EvaluationFailure as exc:
        result_record.update(summary=exc.summary, error=str(exc), cause=repr(exc.__cause__))
        raised = exc
    except Exception as exc:
        result_record.update(error=repr(exc))
        raised = exc
    finally:
        halt.set()
        thread.join()
        if "summary" in result_record:
            receipts = {"judge": {k: judge.totals[k] for k in ("calls", "input_tokens", "output_tokens", "seconds")}}
            reconcile_billing(result_record["summary"], receipts)
        result_record.update(judge=judge.summary(), embedding_memo=encoder.summary(),
                             physical_embedding_usage=usage.totals(), updated_at=time(),
                             attempt_seconds=perf_counter() - started,
                             total_attempt_seconds=perf_counter() - started + previous.get("total_attempt_seconds", 0),
                             committed_requests=progress["requests"], checkpoint_cursor=progress["checkpoint_cursor"],
                             accounting_complete=not judge.summary()["unknown_usage_attempts"],
                             hard_interruption_detected=hard_interruption)
        atomic_json(prior_path, result_record)
        atomic_json(directory / "status.json", {**progress, "status": result_record["status"],
                    "judge": judge.summary(), "error": result_record.get("cause", result_record.get("error")),
                    "updated_at": time()})
        events.close()
        judge.close()
        encoder.close()
        usage.close()
    lock.close()
    if raised:
        raise raised


def audit_hits(directory):
    """Fresh post-run scoring; never changes the cache or original decisions."""
    import pyarrow.parquet as pq
    lock = (directory / "audit.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = load_config(directory)
    result = json.loads((directory / "result.json").read_text())
    if result["status"] != "complete":
        raise ValueError("HIT audit requires a completed stream")
    table = pq.read_table(ROOT / "data/AnswerReuse-Arena/train.parquet",
                          columns=["id", "prompt", "response_gpt-4.1-nano"])
    rows = {r["id"]: r for r in table.to_pylist()}
    path = directory / "hit-audit.jsonl"
    repair_incomplete_tail(path)
    known = {}
    if path.exists():
        for line in path.open():
            r = json.loads(line)
            if r["position"] in known:
                raise ValueError("duplicate HIT audit")
            known[r["position"]] = r
    output = DurableLog(path, committed_bytes=path.stat().st_size if path.exists() else None,
                        reserve=config["reserve_bytes"])
    judge = judge_for(directory, config, tokenizer(config), role="offline_hit_audit")
    try:
        for line in (directory / "events.jsonl").open():
            event = json.loads(line)
            if event["kind"] != "hit" or event["position"] in known:
                continue
            query = rows[event["query_id"]]
            cached = rows[event["vcache_audit"]["candidate_query_id"]]
            judge.position = event["position"]
            verdict = judge.judge(query["prompt"], cached["response_gpt-4.1-nano"], query["response_gpt-4.1-nano"])
            row = {"position": event["position"], "query_id": event["query_id"],
                   "reusable": verdict.equivalent, "cosine_equivalent": event["score"]["equivalent"],
                   "judge": judge.last}
            output.write(row)
            known[event["position"]] = row
            atomic_json(directory / "audit-status.json", {"status": "running", "audited_hits": len(known),
                        "expected_hits": result["summary"]["hits"], "updated_at": time()})
        hits = result["summary"]["hits"]
        if len(known) != hits:
            raise ValueError("incomplete HIT audit")
        correct = sum(row["reusable"] for row in known.values())
        baseline = {r["position"]: sum(r["baseline_estimate"].values()) for r in
                    map(json.loads, (directory / "events.jsonl").read_text().splitlines()) if r["kind"] == "hit"}
        avoided = sum(baseline[pos] for pos, row in known.items() if row["reusable"])
        summary = {"status": "complete", "hits": hits, "correct_hits_llm": correct,
                   "wrong_hits_llm": hits - correct, "wrong_hit_fraction_llm": (hits - correct) / hits if hits else None,
                   "correct_hit_fraction_of_requests_llm": correct / 42580,
                   "cosine_disagreements": sum(row["reusable"] != row["cosine_equivalent"] for row in known.values()),
                   "net_correct_hit_token_savings_llm": avoided - result["summary"]["actual_extra_llm_tokens"],
                   "offline_evaluation_costs_excluded_from_online_savings": judge.summary(),
                   "limitation": config["evaluation"]["limitation"], "updated_at": time()}
        atomic_json(directory / "hit-audit-summary.json", summary)
        atomic_json(directory / "audit-status.json", summary)
    finally:
        output.close()
        judge.close()
        lock.close()


def supervise(directory):
    lock = (directory / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    child = None
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
        if child and child.poll() is None:
            child.send_signal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for attempt in range(1, 4):
        atomic_json(directory / "supervisor.json", {"status": "running", "pid": os.getpid(), "attempt": attempt,
                    "phase": "stream", "updated_at": time()})
        child = subprocess.Popen([sys.executable, str(Path(__file__)), "run", "--directory", str(directory)], cwd=ROOT)
        code = child.wait()
        if stopping or code == 0:
            break
        sleep(10)
    state = json.loads((directory / "status.json").read_text())
    if not stopping and code == 0 and state.get("status") == "complete":
        atomic_json(directory / "supervisor.json", {"status": "running", "pid": os.getpid(),
                    "phase": "offline_hit_audit", "updated_at": time()})
        child = subprocess.Popen([sys.executable, str(Path(__file__)), "audit", "--directory", str(directory)], cwd=ROOT)
        code = child.wait()
        final = "complete" if code == 0 else "audit_failed"
    else:
        final = "interrupted" if stopping else ("failed" if code != 0 else state.get("status", "failed"))
        if final == "failed":
            atomic_json(directory / "status.json", {**state, "status": "failed",
                        "error": state.get("error") or f"worker exited {code}; inspect run.log", "updated_at": time()})
    atomic_json(directory / "supervisor.json", {"status": final, "pid": os.getpid(), "updated_at": time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "launch", "supervise", "audit"])
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.command == "prepare":
        prepare(directory)
    elif args.command == "run":
        run(directory, args.stop_after)
    elif args.command == "audit":
        audit_hits(directory)
    elif args.command == "supervise":
        supervise(directory)
    elif args.command == "launch":
        load_config(directory)
        with (directory / "supervisor.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (directory / "run.log").open("ab") as log:
            env = dict(os.environ, PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       TOKENIZERS_PARALLELISM="false")
            process = subprocess.Popen([sys.executable, str(Path(__file__)), "supervise", "--directory", str(directory)],
                          cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                          start_new_session=True, env=env)
        atomic_json(directory / "launcher.json", {"pid": process.pid, "directory": str(directory), "launched_at": time()})
        print(json.dumps({"pid": process.pid, "directory": str(directory)}))


if __name__ == "__main__":
    main()
