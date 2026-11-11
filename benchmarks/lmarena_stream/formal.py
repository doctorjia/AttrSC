"""One isolated formal trial with transactional boundary checkpoints and bounded files."""

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import signal
import shutil
import threading
from time import perf_counter, time

from .checkpoint import CheckpointStore, atomic_json
from .durable import BillingLLM, DurableLog, charge_recovery, reconcile_billing
from .engine import EvaluationFailure
from .policy_state import export_policy, restore_policy


def curves(log_path, width=1000):
    windows, cumulative, window = [], Counter(), Counter()
    last = -1
    for line in Path(log_path).open():
        event = json.loads(line)
        last = event["position"]
        values = {"requests": 1, "hits": int(event["kind"] == "hit"), "misses": int(event["kind"] == "miss"),
                  "correct_hits": int(event["kind"] == "hit" and event["score"]["equivalent"]),
                  "wrong_hits": int(event["kind"] == "hit" and not event["score"]["equivalent"]),
                  "wrong_answers": int(not event["score"]["equivalent"]),
                  "training_seconds": sum(c["seconds"] for c in event["costs"] if c["category"] == "training"),
                  "reindex_seconds": sum(c["seconds"] for c in event["costs"] if c["category"] == "reindex"),
                  "gpu_seconds": sum(c["gpu_seconds"] for c in event["costs"])}
        avoided = (sum(event["baseline_estimate"].values()) if values["correct_hits"] else 0)
        extra = sum(c["input_tokens"] + c["output_tokens"] for c in event["costs"])
        values["net_correct_hit_token_savings"] = avoided - extra
        cumulative.update(values)
        window.update(values)
        if (last + 1) % width == 0:
            windows.append({"through_position": last, "cumulative": dict(cumulative), "window": dict(window)})
            window.clear()
    if window:
        windows.append({"through_position": last, "cumulative": dict(cumulative), "window": dict(window)})
    return windows


def run_trial(directory, job_id, *, stop_after=None):
    from .embedding import StableOllamaEmbedding, EmbeddingUsage
    from .adapters import make_policy
    from .adapters.common import MeteredEncoder
    from .campaign import canonical
    from .runner import BundleSource
    from .scoring import CosineAnswerScorer
    from .services import local_generation_estimator
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "campaign.json").read_text())
    job = next(j for j in manifest["jobs"] if j["id"] == job_id)
    destination = directory / "runs" / job_id
    destination.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (destination / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prior_path = destination / "result.json"
    previous = json.loads(prior_path.read_text()) if prior_path.exists() else None
    if previous and previous["status"] == "complete":
        return previous
    if previous:
        history = destination / "attempts"
        history.mkdir(exist_ok=True)
        atomic_json(history / f"result-{previous['updated_at']:.6f}.json", previous)
    reserve = manifest["storage"]["reserve_bytes"]
    if shutil.disk_usage(destination).free < reserve + 1024**3:
        raise OSError("insufficient disk reserve to start trial")
    started = perf_counter()
    status_path = destination / "status.json"
    old_status = json.loads(status_path.read_text()) if status_path.exists() else {}
    hard_interruption = (old_status.get("status") in {"running", "initializing"}
                         and old_status.get("updated_at", 0) > (previous or {}).get("updated_at", 0))
    atomic_json(destination / "status.json", {"status": "initializing", "id": job_id, "updated_at": time()})
    source = BundleSource(Path(manifest["bundle_directory"]))
    if source.verification["protocol_sha256"] != manifest["protocol_sha256"]:
        raise ValueError("campaign source protocol changed")
    store = CheckpointStore(destination / "checkpoints", job["binding"], reserve_bytes=reserve)
    saved = store.load()
    if saved is None and (destination / "events.jsonl").exists() and (destination / "events.jsonl").stat().st_size == 0:
        (destination / "events.jsonl").unlink()
    events = DurableLog(destination / "events.jsonl", committed_bytes=saved["event_bytes"] if saved else None,
                        reserve=reserve)
    if saved:
        # A graceful failure includes work done inside a failed update; a hard exit
        # can recover at least the completed event receipts beyond the boundary.
        lost = events.tail_costs
        if previous and previous.get("summary"):
            for category, values in previous["summary"]["costs"].items():
                bucket = lost.setdefault(category, Counter())
                for key, value in values.items():
                    bucket[key] = max(bucket.get(key, 0), value - saved["engine"]["ledger"]["costs"].get(category, {}).get(key, 0))
        charge_recovery(saved["engine"], lost)
    llm = BillingLLM(destination / "billing.jsonl", category="construction" if job["method"] == "gencache" else "judge",
                     base_url=manifest["services"]["generation_url"], seed=job["seed"], reserve=reserve)
    embedding_url = manifest["services"]["embedding_url"]
    embedding_usage = EmbeddingUsage(destination / "embedding-usage.jsonl", reserve)
    private_backend = StableOllamaEmbedding(embedding_url, lock_path=directory / "embedding-service.lock",
                                            observer=embedding_usage.observer("private_scoring"))
    policy_backend = StableOllamaEmbedding(embedding_url, lock_path=directory / "embedding-service.lock",
                                           observer=embedding_usage.observer("policy"))
    private_encoder = MeteredEncoder(private_backend,
                                     max_items=8192, normalize=False)
    scorer = CosineAnswerScorer(private_encoder.encode)
    estimator = local_generation_estimator(Path(manifest["services"]["tokenizer_directory"]))
    adapter = make_policy(job["method"], job["parameters"],
                          encoder=policy_backend, llm=llm,
                          training=source.protocol["methods"][job["method"]].get("training"))
    original_decide = adapter.decide
    progress_lock = threading.Lock()
    progress_state = {"phase": "initializing", "phase_details": {}, "requests": saved["engine"]["cursor"] if saved else 0,
                      "last_event_at": None}
    def progress(phase, **details):
        with progress_lock:
            progress_state.update(phase=phase, phase_details=details, phase_updated_at=time())
    adapter.progress_callback = progress
    def decide(query):
        progress("request", position=query.position)
        llm.position = query.position
        return original_decide(query)
    adapter.decide = decide
    stopping = False
    def stop(_signum, _frame):
        nonlocal stopping
        stopping = True
    old_signals = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    last_status, checkpoint_seconds = 0., 0.
    committed_cursor = saved["engine"]["cursor"] if saved else 0
    def sink(event):
        nonlocal last_status, stopping
        events(event)
        with progress_lock:
            progress_state.update(requests=event.position + 1, last_event_at=time(), phase="boundary", phase_details={})
        if stop_after is not None and event.position + 1 >= stop_after:
            stopping = True
        if perf_counter() - last_status >= 10 or event.position < 2:
            atomic_json(destination / "status.json", {"status": "running", "id": job_id,
                        "requests": event.position + 1, "expected_requests": source.query_count,
                        "checkpoint_cursor": committed_cursor, "updated_at": time(),
                        "free_bytes": shutil.disk_usage(destination).free})
            last_status = perf_counter()
    def checkpoint(policy, engine_state):
        nonlocal checkpoint_seconds, committed_cursor
        start = perf_counter()
        # Avoid seven simultaneous large snapshots on the shared disk/RAM.
        with (directory / "checkpoint-writer.lock").open("a") as writer:
            fcntl.flock(writer, fcntl.LOCK_EX)
            store.save({"engine": engine_state, "policy": export_policy(policy), "event_bytes": events.offset})
        checkpoint_seconds += perf_counter() - start
        committed_cursor = engine_state["cursor"]
    record = {"id": job_id, "binding": job["binding"], "parameters": job["parameters"],
              "seed": job["seed"], "method": job["method"], "status": "failed", "accounting_complete": False}
    record["setup_seconds"] = perf_counter() - started + (previous or {}).get("setup_seconds", 0)
    record["runtime_implementation_sha256"] = manifest.get("active_implementation_sha256", manifest["implementation_sha256"])
    record["implementation_revisions"] = manifest.get("implementation_revisions", [])
    heartbeat_stop = threading.Event()
    def heartbeat():
        while not heartbeat_stop.wait(5):
            with progress_lock:
                values = dict(progress_state)
            atomic_json(status_path, {"status": "running", "id": job_id, **values,
                        "expected_requests": source.query_count, "checkpoint_cursor": committed_cursor,
                        "updated_at": time(), "free_bytes": shutil.disk_usage(destination).free})
    heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
    heartbeat_thread.start()
    raised = None
    try:
        engine = source.engine(job["seed"], scorer=scorer, estimator=estimator, event_sink=sink,
                               checkpoint_every=manifest["checkpoint_every"],
                               run_metadata={"job_id": job_id, "binding": job["binding"]})
        result = engine.run(lambda: adapter, seed=job["seed"], resume_state=saved["engine"] if saved else None,
                            restore_policy=(lambda p: restore_policy(p, saved["policy"])) if saved else None,
                            checkpoint=checkpoint, stop_requested=lambda: stopping)
        record.update(status=result.summary["status"], summary=result.summary, diagnostics=adapter.diagnostics())
        if record["status"] == "complete":
            atomic_json(destination / "curves.json", curves(destination / "events.jsonl"))
    except EvaluationFailure as exc:
        record.update(summary=exc.summary, error=str(exc), cause=repr(exc.__cause__))
        raised = exc
    except Exception as exc:
        record.update(status="failed", error=repr(exc))
        raised = exc
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join()
        receipts, unknown = llm.totals()
        if "summary" in record:
            reconcile_billing(record["summary"], receipts)
            record["physical_costs"] = record["summary"]["costs"]
        unknown_work = hard_interruption or (previous or {}).get("unmeasured_interrupted_work", False)
        record.update(accounting_complete=unknown == 0 and not unknown_work, unknown_llm_calls=unknown,
                      unmeasured_interrupted_work=unknown_work,
                      resumed_from_position=saved["engine"]["cursor"] if saved else 0,
                      checkpoint_seconds=checkpoint_seconds + (previous or {}).get("checkpoint_seconds", 0),
                      attempt_seconds=perf_counter() - started,
                      total_attempt_seconds=perf_counter() - started + (previous or {}).get("total_attempt_seconds", 0),
                      private_scoring_embedding_calls=private_encoder.calls + (previous or {}).get("private_scoring_embedding_calls", 0),
                      private_scoring_embedding_seconds=private_encoder.seconds + (previous or {}).get("private_scoring_embedding_seconds", 0), updated_at=time(),
                      physical_embedding_service_usage=embedding_usage.totals(),
                      historical_embedding_costs_preserved=True,
                      free_bytes=shutil.disk_usage(destination).free)
        atomic_json(destination / "result.json", record)
        atomic_json(destination / "status.json", {"status": record["status"], "id": job_id,
                    "requests": record.get("summary", {}).get("requests", 0), "checkpoint_cursor": committed_cursor,
                    "updated_at": time(), "accounting_complete": record["accounting_complete"]})
        events.close()
        llm.close()
        private_backend.close()
        policy_backend.close()
        embedding_usage.close()
        adapter.close()
        for sig, handler in old_signals.items():
            signal.signal(sig, handler)
    if record["status"] == "complete":
        # Finished trials are immutable results; retain checkpoints only for unfinished work.
        shutil.rmtree(destination / "checkpoints")
    if raised:
        raise raised
    return record
