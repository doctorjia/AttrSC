"""Batch experiment runner for AttrHC.

Runs full experiments across all datasets in the background.
Supports resume (skip completed configurations) and logs everything.

Usage:
    # Run all datasets with both cache settings
    python -m experiments.exp_batch \
        --backend openai_compat \
        --model gpt-4o-mini \
        --base-url https://api.deepseek.com/v1 \
        --out results/exp_batch

    # Resume from where it left off
    python -m experiments.exp_batch --resume ...

    # Run specific datasets
    python -m experiments.exp_batch --datasets hotpotqa crag popqa ...
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from attrhc.config import DEFAULT_WRITE_BACK_THRESHOLD

log = logging.getLogger("exp_batch")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=[
        "crag", "popqa", "hotpotqa", "timeqa", "loong",
        "natural_questions", "msmarco", "triviaqa", "pubmed_qa", "quora_qp", "eli5"
    ])
    p.add_argument("--limit", type=int, default=None, help="limit per dataset (None = full)")
    p.add_argument("--cache-modes", nargs="+", default=["off", "on"])
    p.add_argument("--capacity", type=int, default=1000)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--backend", default="openai_compat")
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--out", default="results/exp_batch")
    p.add_argument("--encoder-type", default="openai", choices=["local", "openai"])
    p.add_argument("--embedding-model", default="text-embedding-3-small")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
    p.add_argument("--resume", action="store_true", help="skip completed configurations")
    p.add_argument("--dry-run", action="store_true", help="print commands without running")
    return p.parse_args()


def get_completed(out_dir: Path) -> set[str]:
    """Return set of completed (dataset, cache) config keys."""
    completed = set()
    summary_dir = out_dir / "exp1"
    if not summary_dir.exists():
        return completed
    for dataset_dir in summary_dir.iterdir():
        if not dataset_dir.is_dir():
            continue
        for f in dataset_dir.glob("summary_*.json"):
            cache = f.stem.replace("summary_", "")
            completed.add((dataset_dir.name, cache))
    return completed


def build_cmd(args: argparse.Namespace, dataset: str, cache: str) -> list[str]:
    cmd = [
        sys.executable, "-m", "experiments.exp1_e2e",
        "--dataset", dataset,
        "--cache", cache,
        "--capacity", str(args.capacity),
        "--top-k", str(args.top_k),
        "--warmup", str(args.warmup) if cache == "on" else "0",
        "--backend", args.backend,
        "--model", args.model,
        "--base-url", args.base_url,
        "--api-key-env", args.api_key_env,
        "--text-model", args.text_model,
        "--out", args.out,
        "--encoder-type", args.encoder_type,
        "--embedding-model", args.embedding_model,
        "--embedding-api-key-env", args.embedding_api_key_env,
        "--embedding-base-url", args.embedding_base_url,
    ]
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
    return cmd


def run_experiment(cmd: list[str], log_file: Path) -> tuple[bool, str]:
    """Run a single experiment and return (success, output_summary)."""
    with open(log_file, "w") as f:
        f.write(f"Command: {' '.join(cmd)}\n")
        f.write(f"Start: {datetime.now().isoformat()}\n")
        f.write("=" * 80 + "\n\n")

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    with open(log_file, "a") as f:
        f.write("\n" + "=" * 80 + "\n")
        f.write(f"End: {datetime.now().isoformat()}\n")
        f.write(f"Return code: {result.returncode}\n")
        if result.stdout:
            f.write(f"\nStdout/Stderr:\n{result.stdout}\n")
        if result.stderr:
            f.write(f"\nStderr:\n{result.stderr}\n")

    return result.returncode == 0, result.stdout[-2000:] if result.stdout else ""


def load_summary(out_dir: Path, dataset: str, cache: str) -> dict | None:
    """Load summary.json for a completed experiment."""
    summary_path = out_dir / "exp1" / dataset / f"summary_{cache}.json"
    if not summary_path.exists():
        return None
    try:
        with open(summary_path) as f:
            return json.load(f)
    except Exception:
        return None


def format_summary(summary: dict) -> str:
    """Format a summary dict for logging."""
    return (
        f"EM={summary.get('em', 0):.3f} "
        f"F1={summary.get('f1', 0):.4f} "
        f"ASR={summary.get('asr', 0):.3f} "
        f"HCVR={summary.get('hcvr', 0):.3f} "
        f"cache_hit={summary.get('cache_hit_rate', 0):.2%} "
        f"p50_lat={summary.get('latency', {}).get('p50', 0):.0f}ms"
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("exp_batch.log"),
        ],
    )
    args = parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        log.info("DRY RUN - would execute:")
        completed = get_completed(out_dir) if args.resume else set()
        for dataset in args.datasets:
            for cache in args.cache_modes:
                key = (dataset, cache)
                if args.resume and key in completed:
                    log.info(f"  [SKIP] {dataset} {cache} (already done)")
                else:
                    cmd = build_cmd(args, dataset, cache)
                    log.info(f"  {' '.join(cmd)}")
        return

    completed = get_completed(out_dir) if args.resume else set()

    results: list[dict] = []
    total = len(args.datasets) * len(args.cache_modes)
    idx = 0

    start_time = time.time()

    for dataset in args.datasets:
        for cache in args.cache_modes:
            idx += 1
            key = (dataset, cache)

            if args.resume and key in completed:
                summary = load_summary(out_dir, dataset, cache)
                if summary:
                    log.info(f"[{idx}/{total}] {dataset} {cache} - SKIP (already done) | %s", format_summary(summary))
                    results.append({"dataset": dataset, "cache": cache, "status": "skipped", **summary})
                    continue
                log.info(f"[{idx}/{total}] {dataset} {cache} - SKIP (already done, no summary)")

            log.info(f"[{idx}/{total}] Starting {dataset} {cache}...")
            cmd = build_cmd(args, dataset, cache)
            log_file = out_dir / "logs" / f"{dataset}_{cache}.log"
            log_file.parent.mkdir(parents=True, exist_ok=True)

            exp_start = time.time()
            success, output_snippet = run_experiment(cmd, log_file)
            exp_duration = time.time() - exp_start

            if success:
                summary = load_summary(out_dir, dataset, cache)
                if summary:
                    log.info(f"[{idx}/{total}] {dataset} {cache} - DONE (%.1fs) | %s",
                            exp_duration, format_summary(summary))
                    results.append({"dataset": dataset, "cache": cache, "status": "done", "duration": exp_duration, **summary})
                else:
                    log.warning(f"[{idx}/{total}] {dataset} {cache} - DONE but no summary found")
                    results.append({"dataset": dataset, "cache": cache, "status": "done_no_summary", "duration": exp_duration})
            else:
                log.error(f"[{idx}/{total}] {dataset} {cache} - FAILED (%.1fs) | %s",
                         exp_duration, output_snippet[-500:] if output_snippet else "")
                results.append({"dataset": dataset, "cache": cache, "status": "failed", "duration": exp_duration, "error": output_snippet[-1000:]})

    total_duration = time.time() - start_time

    # Save aggregated results
    report_path = out_dir / "batch_summary.json"
    report = {
        "started_at": datetime.fromtimestamp(start_time).isoformat(),
        "finished_at": datetime.now().isoformat(),
        "total_duration_sec": total_duration,
        "config": vars(args),
        "results": results,
        "write_back_threshold": DEFAULT_WRITE_BACK_THRESHOLD,
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    # Print summary table
    log.info("\n" + "=" * 80)
    log.info("EXPERIMENT COMPLETE (%.1f sec total)", total_duration)
    log.info("=" * 80)
    log.info(f"{'Dataset':<20} {'Cache':<6} {'EM':>6} {'F1':>7} {'P50 Lat':>10} {'Status':<15}")
    log.info("-" * 80)
    for r in results:
        summary_str = ""
        if r["status"] == "done":
            summary_str = f"{r.get('em', 0):.3f}  {r.get('f1', 0):.4f}  {r.get('latency', {}).get('p50', 0):>9.0f}ms"
        elif r["status"] == "skipped":
            summary_str = f"{r.get('em', 0):.3f}  {r.get('f1', 0):.4f}  {r.get('latency', {}).get('p50', 0):>9.0f}ms"
        log.info(f"{r['dataset']:<20} {r['cache']:<6} {summary_str:<30} {r['status']:<15}")

    log.info(f"\nFull report: {report_path}")


if __name__ == "__main__":
    main()