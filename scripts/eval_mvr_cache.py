#!/usr/bin/env python
"""Run the pinned official MVR-Cache baseline in a separate Python process.

Unknown arguments are forwarded to the upstream evaluator. Use a dedicated
environment: upstream vendors a modified hnswlib and its own vcache package.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "baseline/mvr_cache/upstream.json"


def fetch_checkout(checkout: Path, manifest: dict[str, str]) -> None:
    """Restore the pinned checkout without overwriting an existing checkout."""
    if checkout.exists():
        raise ValueError(f"Checkout already exists: {checkout}; leaving it untouched")
    checkout.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", manifest["repository"], str(checkout)], check=True)
    subprocess.run(
        ["git", "-C", str(checkout), "checkout", "--detach", manifest["revision"]],
        check=True,
    )


def build_command(
    args: argparse.Namespace, extra: list[str], manifest: dict[str, str]
) -> tuple[list[str], dict[str, str]]:
    checkout = REPO_ROOT / manifest["checkout"]
    source = checkout / "mvr-cache"
    if not (source / "benchmarks/eval_sembenchmark_verified_splitter.py").is_file():
        raise ValueError("MVR-Cache source is missing; run scripts/eval_mvr_cache.py --fetch")
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != manifest["revision"]:
        raise ValueError(f"MVR-Cache revision mismatch: expected {manifest['revision']}, got {revision}")
    if not args.dataset or not args.splitter_checkpoint:
        raise ValueError("Evaluation requires --dataset and --splitter-checkpoint")
    checkpoint = Path(args.splitter_checkpoint).expanduser().resolve()
    if not args.dry_run and not checkpoint.exists():
        raise ValueError(f"Splitter checkpoint does not exist: {checkpoint}; upstream provides no weights")
    command = [
        sys.executable, "-m", manifest["evaluation_module"],
        "--dataset", args.dataset,
        "--splitter-checkpoint", str(checkpoint),
        "--candidate-selection", "multivector_top_k",
        "--candidate-k", "10",
        "--mix-fullcos", "--include-full-embedding",
        "--splitter-overlap-tokens", "0",
        "--similarity-evaluator", "benchmark_id_set",
        "--sleep", "0.1",
        "--output-json", str(REPO_ROOT / "results/mvr_cache/results.json"),
        *extra,
    ]
    target_datasets = {
        (REPO_ROOT / "data" / name / "train.parquet").resolve()
        for name in ("AnswerReuse-Arena", "attrsc_LMArena")
    }
    if Path(args.dataset).expanduser().resolve() in target_datasets:
        # This dataset's ID_Set values are query identities. Never send it through
        # upstream's equality-based evaluator, even for a dry-run preview.
        aliases = {"--max-samples": "--max-events", "--splitter-device": "--device"}
        forwarded = [aliases.get(value, value) for value in extra]
        command = [sys.executable, str(REPO_ROOT / "scripts/eval_mvr_cache_attrsc_lmarena.py"),
                   "--checkpoint", str(checkpoint), *forwarded]
    elif checkpoint.is_file() and zipfile.is_zipfile(checkpoint):
        with zipfile.ZipFile(checkpoint) as archive:
            metadata = next((n for n in archive.namelist() if n.endswith("/data.pkl")), None)
            if metadata and b"attrsc-mvr-splitter-v1" in archive.read(metadata):
                raise ValueError("Locally trained separate-policy checkpoints require eval_mvr_cache_attrsc_lmarena.py")
    env = os.environ.copy()
    # Running as a module also fixes upstream's early benchmarks.common import.
    # Keep caller cwd so relative dataset/output arguments retain their meaning.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(source), env.get("PYTHONPATH", "")]))
    return command, env


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--fetch", action="store_true", help="Download the pinned official source and exit")
    parser.add_argument("--dataset", help="Local CSV/parquet path or Hugging Face dataset ID")
    parser.add_argument("--splitter-checkpoint", help="Trained splitter checkpoint file or directory")
    parser.add_argument("--dry-run", action="store_true", help="Print invocation without loading models")
    args, extra = parser.parse_known_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    try:
        if args.fetch:
            fetch_checkout(REPO_ROOT / manifest["checkout"], manifest)
            return 0
        command, env = build_command(args, extra, manifest)
    except (ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps({"baseline": "mvr_cache", "revision": manifest["revision"],
                          "command": command, "PYTHONPATH": env["PYTHONPATH"]}, indent=2))
        return 0
    return subprocess.run(command, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
