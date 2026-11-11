#!/usr/bin/env python
"""Launch a nohup worker in its own OS session; persist child exits and postchecks."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline.mvr_cache.common import write_json


def worker(args):
    run = args.run.resolve()
    worker_status = run.with_suffix(".worker.json")
    def publish(state, **extra):
        write_json(worker_status, {"state": state, "updated_unix": time.time(),
            "worker_pid": os.getpid(), "parent_pid": os.getppid(), "session_id": os.getsid(0),
            "sighup_ignored": signal.getsignal(signal.SIGHUP) == signal.SIG_IGN, **extra})
    # Hold the lock across training and GPU validation, preventing concurrent jobs
    # from spending the same remaining reservation.
    with (run.parent / "nohup-worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger_path = run.parent / "budget.json"
        ledger = json.loads(ledger_path.read_text())
        remaining = ledger["authorized_seconds"]-sum(x["charged_seconds"] for x in ledger["charged_attempts"])
        if remaining < 420:
            raise ValueError("Insufficient authorized budget for startup and training")
        ledger["charged_attempts"].append({"path": str(run)+"/startup-allowance",
            "charged_seconds": 120, "reason": "Conservative allowance for imports, startup, teardown and worker overhead"})
        write_json(ledger_path, ledger)
        command = [sys.executable, "-u", str(ROOT / "scripts/train_mvr_cache_splitter.py"),
            "--out", str(run), "--resume", str(args.resume.resolve())]
        started = time.time()
        publish("starting", command=command)
        with run.with_suffix(".training.log").open("x") as log:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            publish("starting", training_pid=child.pid, command=command)
            while not (run / "reservation.json").exists():
                if child.poll() is not None:
                    break
                time.sleep(1)
            if not (run / "reservation.json").exists():
                result = child.wait()
                write_json(run.with_suffix(".training-exit.json"), {"started_unix": started,
                    "finished_unix": time.time(), "exit_code": result, "training_pid": child.pid})
                publish("failed", reason="Training exited before creating its reservation", exit_code=result)
                return 1
            with (run / "supervisor.log").open("x") as supervisor_log:
                monitor = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts/supervise_mvr_cache_training.py"),
                    "--run", str(run)], cwd=ROOT, stdin=subprocess.DEVNULL,
                    stdout=supervisor_log, stderr=subprocess.STDOUT)
                publish("running", training_pid=child.pid, supervisor_pid=monitor.pid)
                result = child.wait()
                write_json(run / "training-exit.json", {"started_unix": started,
                    "finished_unix": time.time(), "exit_code": result, "training_pid": child.pid,
                    "command": command})
                publish("postchecks" if result == 0 else "training_failed",
                    training_exit_code=result, supervisor_pid=monitor.pid)
                monitor_result = monitor.wait()
        publish("complete" if result == monitor_result == 0 else "failed",
                training_exit_code=result, supervisor_exit_code=monitor_result,
                run_status=str(run / "status.json"))
        return 0 if result == monitor_result == 0 else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--resume", type=Path, required=True)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    args.run = args.run.resolve()
    if args.worker:
        try:
            return worker(args)
        except Exception:
            write_json(args.run.with_suffix(".worker-error.json"),
                {"failed_unix": time.time(), "traceback": traceback.format_exc()})
            raise
    if args.run.exists() or not args.resume.is_file():
        raise ValueError("A fresh run directory and existing recovery checkpoint are required")
    launch_file = args.run.with_suffix(".launch.json")
    if launch_file.exists():
        raise FileExistsError(launch_file)
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
    env.pop("PYTHONPATH", None)
    command = [shutil.which("nohup") or "/usr/bin/nohup", sys.executable, "-u", str(Path(__file__).resolve()),
        "--worker", "--run", str(args.run), "--resume", str(args.resume.resolve())]
    with args.run.with_suffix(".nohup.log").open("x") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, close_fds=True, start_new_session=True)
    record = {"pid": process.pid, "started_unix": time.time(), "run": str(args.run),
        "command": command, "session_detached": True, "stdin": "/dev/null",
        "log": str(args.run.with_suffix(".nohup.log"))}
    write_json(launch_file, record)
    write_json(args.run.parent / "active-run.json", record)
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
