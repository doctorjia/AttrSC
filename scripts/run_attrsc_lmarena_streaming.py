#!/usr/bin/env python3
"""Prepare, launch, resume and report the full seven-method frozen streaming campaign."""

import argparse
import fcntl
import hashlib
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.lmarena_stream.campaign import expand_trials, write_report
from benchmarks.lmarena_stream.checkpoint import atomic_json
from benchmarks.lmarena_stream.engine import ENGINE_VERSION


def implementation_hash():
    paths = []
    for name in ("benchmarks/lmarena_stream", "attrsc", "baseline/cache", "baseline/cortex", "baseline/krites",
                 "baseline/gencache", "baseline/mvr_cache", "baseline/MVR-Cache/rl-training-algorithm",
                 "baseline/MVR-Cache/mvr-cache/vcache"):
        paths.extend((ROOT / name).rglob("*.py"))
    paths.append(Path(__file__))
    digest = hashlib.sha256()
    for path in sorted(set(paths)):
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def prepare(args):
    from benchmarks.lmarena_stream.runner import BundleSource
    import httpx
    destination = args.directory.resolve()
    if destination.exists():
        raise FileExistsError("campaign directory already exists; use launch/run to resume")
    parent = destination.parent
    while not parent.exists():
        parent = parent.parent
    reserve = args.reserve_gib * 1024**3
    if shutil.disk_usage(parent).free < reserve + 8 * 1024**3:
        raise OSError("insufficient reserve for formal campaign")
    source = BundleSource(args.bundle_dir)
    services = {"generation_url": args.generation_url, "embedding_url": args.embedding_url,
                "tokenizer_directory": str(args.tokenizer_dir.resolve())}
    tags = {}
    for role, url, model in (("generation", args.generation_url, "qwen3.5:9b"),
                             ("embedding", args.embedding_url.removesuffix("/v1"), "qwen3-embedding:8b")):
        response = httpx.get(url + "/api/tags", timeout=10, trust_env=False)
        response.raise_for_status()
        found = [m for m in response.json()["models"] if m["name"] == model]
        if not found:
            raise RuntimeError(f"local {role} service lacks {model}; no downloads permitted")
        tags[role] = {"name": model, "digest": found[0]["digest"]}
    if not (args.tokenizer_dir / "tokenizer_config.json").exists() or not args.mvr_python.is_file():
        raise FileNotFoundError("existing local tokenizer and pinned MVR Python are required")
    code_hash = implementation_hash()
    jobs = expand_trials(source.protocol)
    for job in jobs:
        job["binding"] = {"method": job["method"], "parameters": job["parameters"], "seed": job["seed"],
                          "protocol_sha256": source.verification["protocol_sha256"],
                          "manifest_sha256": source.verification["manifest_sha256"],
                          "implementation_sha256": code_hash, "engine_version": ENGINE_VERSION,
                          "services": tags}
    manifest = {"schema": 1, "created_at": time.time(), "bundle_directory": str(args.bundle_dir.resolve()),
                "protocol_sha256": source.verification["protocol_sha256"],
                "p1_manifest_sha256": source.verification["manifest_sha256"],
                "query_count": source.query_count, "seeds": source.protocol["stream"]["seeds"],
                "methods": list(source.protocol["methods"]), "jobs": jobs,
                "implementation_sha256": code_hash, "engine_version": ENGINE_VERSION,
                "services": services, "service_models": tags,
                "python": sys.executable, "mvr_python": str(args.mvr_python.resolve()),
                "checkpoint_every": args.checkpoint_every, "parallel": args.parallel,
                "max_attempts": 2, "storage": {"reserve_bytes": reserve, "max_campaign_bytes": args.max_gib * 1024**3},
                "latency_context": "shared server, one process per method, at most parallel processes; "
                                   "wall latency includes service/CPU contention, not isolated latency"}
    destination.mkdir(parents=True)
    atomic_json(destination / "campaign.json", manifest)
    write_report(destination, manifest)
    print(json.dumps({"directory": str(destination), "runs": len(jobs),
                      "total_queries": len(jobs) * source.query_count, "free_bytes": shutil.disk_usage(destination).free}))


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def active_hash(manifest):
    return manifest.get("active_implementation_sha256", manifest["implementation_sha256"])


def read_control(directory):
    path = directory / "control.json"
    return json.loads(path.read_text()) if path.exists() else {}


def manage_campaign(args):
    directory = args.directory.resolve()
    control = read_control(directory)
    if args.command == "pause-tuning":
        control.update(tuning_paused=True, updated_at=time.time())
        atomic_json(directory / "control.json", control)
        return
    # Configuration/retry migration is allowed only when every worker is stopped.
    with (directory / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads((directory / "campaign.json").read_text())
        queue = json.loads((directory / "queue.json").read_text())
        if any(e["status"] == "running" and alive(e["pid"]) for e in queue["jobs"].values()):
            raise RuntimeError("workers must stop before repairing/requeueing")
        if args.command == "activate-repair":
            if not args.reason:
                raise ValueError("a reviewable repair reason is required")
            revision = {"previous_sha256": active_hash(manifest), "sha256": implementation_hash(),
                        "reason": args.reason, "activated_at": time.time(),
                        "checkpoint_binding": "original binding retained; explicit compatible implementation repair"}
            manifest.setdefault("implementation_revisions", []).append(revision)
            manifest["active_implementation_sha256"] = revision["sha256"]
            manifest["embedding_runtime"] = {"endpoint": "/api/embed", "num_batch": 32,
                    "numerical_retry_num_batch": 16, "num_ctx": 32768, "truncate": True}
            atomic_json(directory / "campaign.json", manifest)
        else:
            if active_hash(manifest) != implementation_hash():
                raise RuntimeError("activate the verified compatible repair before resuming")
            for job in manifest["jobs"]:
                entry = queue["jobs"][job["id"]]
                if job["reference"] and entry["status"] != "complete":
                    entry.update(status="pending", retry_limit=entry["attempts"] + manifest["max_attempts"])
            control.update(tuning_paused=True, service_hold=None, updated_at=time.time())
            queue.update(stopping=False, idle_reason=None, updated_at=time.time())
            atomic_json(directory / "queue.json", queue)
        atomic_json(directory / "control.json", control)
        write_report(directory, manifest)


def pipe_log(process, path):
    handler = RotatingFileHandler(path, maxBytes=2 * 1024**2, backupCount=1)
    for line in iter(process.stdout.readline, ""):
        handler.emit(logging.LogRecord("trial", logging.INFO, "", 0, line.rstrip(), (), None))
    handler.close()
    process.stdout.close()


def supervise(args):
    directory = args.directory.resolve()
    lock = (directory / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((directory / "campaign.json").read_text())
    if active_hash(manifest) != implementation_hash():
        raise RuntimeError("implementation changed; refuse to mix code versions in a formal campaign")
    queue_path = directory / "queue.json"
    state = json.loads(queue_path.read_text()) if queue_path.exists() else {"jobs": {}, "created_at": time.time()}
    stopping = False
    def stop(_sig, _frame):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    children = {}
    progress_log = RotatingFileHandler(directory / "scheduler.log", maxBytes=2 * 1024**2, backupCount=1)
    last_report = last_space_check = 0.
    space_hold = False
    for job in manifest["jobs"]:
        state["jobs"].setdefault(job["id"], {"status": "pending", "attempts": 0})
    while True:
        control = read_control(directory)
        service_hold = bool(control.get("service_hold"))
        for job in manifest["jobs"]:
            entry = state["jobs"][job["id"]]
            if entry["status"] != "running":
                continue
            child = children.get(job["id"])
            running = child.poll() is None if child else alive(entry["pid"])
            if running:
                if stopping or space_hold or service_hold or (control.get("tuning_paused") and not job["reference"]):
                    os.kill(entry["pid"], signal.SIGTERM)
                continue
            result_path = directory / "runs" / job["id"] / "result.json"
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            entry["status"] = ("complete" if result.get("status") == "complete" else "pending"
                               if result.get("status") == "interrupted" or entry["attempts"] < entry.get("retry_limit", manifest["max_attempts"]) else "failed")
            cause = str(result.get("cause", result.get("error", "")))
            if result.get("status") == "failed" and ("NaN" in cause or "embedding response" in cause):
                control.update(service_hold={"job": job["id"], "cause": cause, "at": time.time()})
                atomic_json(directory / "control.json", control)
                service_hold = True
            entry["finished_at"] = time.time()
            if child:
                entry["exit_code"] = child.returncode
                del children[job["id"]]
        active = {job["method"] for job in manifest["jobs"] if state["jobs"][job["id"]]["status"] == "running"}
        if time.monotonic() - last_space_check >= 30:
            used = sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
            free = shutil.disk_usage(directory).free
            space_hold = free < manifest["storage"]["reserve_bytes"] + 4 * 1024**3 or used > manifest["storage"]["max_campaign_bytes"] - 4 * 1024**3
            state.update(output_bytes=used, free_bytes=free, storage_hold=space_hold)
            last_space_check = time.monotonic()
        if not stopping and not space_hold and not service_hold:
            for job in manifest["jobs"]:
                entry = state["jobs"][job["id"]]
                if len(active) >= manifest["parallel"]:
                    break
                if entry["status"] != "pending" or job["method"] in active:
                    continue
                if control.get("tuning_paused") and not job["reference"]:
                    continue
                target = directory / "runs" / job["id"]
                target.mkdir(parents=True, exist_ok=True)
                executable = manifest["mvr_python"] if job["method"] == "mvr_cache_online" else manifest["python"]
                environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                               "NUMEXPR_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONHASHSEED": "0",
                               "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1"}
                process = subprocess.Popen([executable, str(Path(__file__).resolve()), "worker", "--directory", str(directory),
                                            "--job-id", job["id"]], cwd=ROOT, env=environment,
                                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, start_new_session=True)
                threading.Thread(target=pipe_log, args=(process, target / "worker.log"), daemon=True).start()
                children[job["id"]] = process
                entry.update(status="running", pid=process.pid, attempts=entry["attempts"] + 1, started_at=time.time())
                active.add(job["method"])
        state.update(supervisor_pid=os.getpid(), updated_at=time.time(), stopping=stopping,
                     tuning_paused=bool(control.get("tuning_paused")), service_hold=control.get("service_hold"))
        atomic_json(queue_path, state)
        if time.monotonic() - last_report >= 30:
            report = write_report(directory, manifest)
            progress_log.emit(logging.LogRecord("scheduler", logging.INFO, "", 0,
                              f"active={len(active)}, completed={report['rankable_completed_runs']}/{len(manifest['jobs'])}, storage_hold={space_hold}", (), None))
            last_report = time.monotonic()
        eligible = [state["jobs"][j["id"]] for j in manifest["jobs"]
                    if j["reference"] or not control.get("tuning_paused")]
        if (stopping and not active) or all(e["status"] in {"complete", "failed"} for e in eligible):
            write_report(directory, manifest)
            break
        time.sleep(2)
    progress_log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "launch", "run", "worker", "report", "status",
                                            "pause-tuning", "activate-repair", "resume-defaults"])
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--bundle-dir", type=Path, default=ROOT / "results/attrsc_lmarena_streaming_v2/shared")
    parser.add_argument("--generation-url", default="http://127.0.0.1:6388")
    parser.add_argument("--embedding-url", default="http://127.0.0.1:6389/v1")
    parser.add_argument("--tokenizer-dir", type=Path, default=ROOT / "cache/qwen3_5_tokenizer/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    parser.add_argument("--mvr-python", type=Path, default=Path("/root/miniforge3/envs/mvr-cache/bin/python"))
    parser.add_argument("--parallel", type=int, default=7)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--reserve-gib", type=int, default=15)
    parser.add_argument("--max-gib", type=int, default=64)
    parser.add_argument("--job-id")
    parser.add_argument("--reason")
    parser.add_argument("--stop-after", type=int, help="Controlled boundary interruption for recovery verification")
    args = parser.parse_args()
    if not 1 <= args.parallel <= 7 or args.checkpoint_every < 1 or args.reserve_gib < 5 or args.max_gib < 8:
        parser.error("invalid concurrency/checkpoint/storage limits")
    if args.command == "prepare":
        prepare(args)
    elif args.command == "run":
        supervise(args)
    elif args.command in {"pause-tuning", "activate-repair", "resume-defaults"}:
        manage_campaign(args)
    elif args.command == "worker":
        import warnings
        warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
        manifest = json.loads((args.directory / "campaign.json").read_text())
        if active_hash(manifest) != implementation_hash():
            raise RuntimeError("formal implementation fingerprint changed")
        import httpx
        for role, url in (("generation", manifest["services"]["generation_url"]),
                          ("embedding", manifest["services"]["embedding_url"].removesuffix("/v1"))):
            response = httpx.get(url + "/api/tags", timeout=10, trust_env=False)
            response.raise_for_status()
            expected = manifest["service_models"][role]
            if not any(m["name"] == expected["name"] and m["digest"] == expected["digest"] for m in response.json()["models"]):
                raise RuntimeError(f"{role} model digest changed since campaign preparation")
        from benchmarks.lmarena_stream.formal import run_trial
        result = run_trial(args.directory, args.job_id, stop_after=args.stop_after)
        print(json.dumps({"status": result["status"], "requests": result["summary"]["requests"]}), flush=True)
    elif args.command == "launch":
        path = args.directory.resolve()
        handle = (path / "supervisor.log").open("ab")
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "run", "--directory", str(path)],
                                   cwd=ROOT, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        handle.close()
        atomic_json(path / "launch.json", {"pid": process.pid, "started_at": time.time()})
        print(json.dumps({"supervisor_pid": process.pid, "directory": str(path)}))
    else:
        manifest = json.loads((args.directory / "campaign.json").read_text())
        report = write_report(args.directory, manifest)
        queue = args.directory / "queue.json"
        print(json.dumps({"completed": report["rankable_completed_runs"], "planned": report["planned_runs"],
                          "queue": json.loads(queue.read_text()) if queue.exists() else None}, ensure_ascii=False))


if __name__ == "__main__":
    main()
