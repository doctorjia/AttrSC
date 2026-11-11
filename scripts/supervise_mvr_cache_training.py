#!/usr/bin/env python
"""Monitor the authorized run, enforce its cap, and finish immutable validation artifacts."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline.mvr_cache.common import sha256, write_json
import psutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=ROOT / "results/mvr_cache/training/formal")
    args = p.parse_args()
    run = args.run.resolve()
    reservation = json.loads((run / "reservation.json").read_text())
    pid = int(reservation["pid"])
    status = run / "status.json"
    budget_file = run.parent / "budget.json"
    def publish(state, **extra):
        write_json(status, {"state": state, "updated_unix": time.time(), "supervisor_pid": os.getpid(), **extra})
    publish("training", training_pid=pid, reservation=reservation)
    reason = None
    while psutil.pid_exists(pid):
        try:
            process = psutil.Process(pid)
            if process.status() == psutil.STATUS_ZOMBIE:
                break
            if "train_mvr_cache_splitter.py" not in " ".join(process.cmdline()):
                break
            rss = process.memory_info().rss
        except psutil.NoSuchProcess:
            break
        elapsed = time.time()-reservation["started_unix"]
        if elapsed >= reservation["budget_seconds"]:
            reason = "hard budget limit"
        elif rss > 28*1024**3:
            reason = "host memory limit"
        if reason:
            process.kill()
            break
        progress_path = run / "progress.json"
        progress = json.loads(progress_path.read_text()) if progress_path.exists() else None
        publish("training", training_pid=pid, reservation=reservation,
                heartbeat_unix=time.time(), process_rss_gib=rss/1024**3,
                progress=progress)
        time.sleep(10)
    gate_path = run / "gate.json"
    if reason or not gate_path.exists():
        ledger = json.loads(budget_file.read_text())
        if not any(Path(item["path"]).name == run.name for item in ledger["charged_attempts"]):
            ledger["charged_attempts"].append({"path": str(run), "reason": reason or "training failed",
                 "charged_seconds": min(reservation["budget_seconds"], time.time()-reservation["started_unix"])})
            write_json(budget_file, ledger)
        publish("failed", reason=reason or "Training exited without a passing checkpoint gate",
                checkpoint_directory=str(run / "checkpoints"))
        return 1
    gate = json.loads(gate_path.read_text())
    checkpoint = run / "splitter.ckpt"
    if not gate["passed"] or sha256(checkpoint) != gate["checkpoint_sha256"]:
        publish("failed", reason="Final checkpoint gate/hash mismatch")
        return 1
    publish("validating", checkpoint=str(checkpoint), gate=gate)
    def validation_command(command, label):
        ledger = json.loads(budget_file.read_text())
        remaining = ledger["authorized_seconds"]-sum(x["charged_seconds"] for x in ledger["charged_attempts"])
        device = "cuda:0" if remaining > 300 else "cpu"
        started = time.monotonic()
        try:
            with (run / f"{label}.log").open("w") as handle:
                subprocess.run([sys.executable, *command, "--device", device], stdout=handle,
                    stderr=subprocess.STDOUT, check=True, timeout=max(1, remaining-15) if device != "cpu" else 10800)
        finally:
            if device != "cpu":
                ledger["charged_attempts"].append({"path": str(run / label), "reason": label,
                                                   "charged_seconds": time.monotonic()-started})
                write_json(budget_file, ledger)
    try:
        holdout = run / "source-holdout.json"
        validation_command([str(ROOT / "scripts/score_mvr_cache_source_holdout.py"),
            "--checkpoint", str(checkpoint), "--out", str(holdout)], "source-holdout")
        smoke = ROOT / "results/mvr_cache" / f"{run.name}-target-interface-smoke"
        validation_command([str(ROOT / "scripts/eval_mvr_cache_attrsc_lmarena.py"),
            "--checkpoint", str(checkpoint), "--max-events", "32", "--seeds", "42", "--out", str(smoke)],
            "target-interface-smoke")
    except Exception as exc:
        publish("validation_failed", reason=str(exc), checkpoint=str(checkpoint), gate=gate)
        raise
    ledger = json.loads(budget_file.read_text())
    publish("complete", checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
            holdout_report=str(holdout), target_interface_smoke=str(smoke / "manifest.json"),
            charged_gpu_reservation_seconds=sum(x["charged_seconds"] for x in ledger["charged_attempts"]),
            budget_seconds=ledger["authorized_seconds"], full_target_benchmark_run=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
