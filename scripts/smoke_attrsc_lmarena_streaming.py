#!/usr/bin/env python3
"""Small real-data P3 smoke with existing local encoders/LLMs and frozen defaults.

This is a shared sequence prefix, not a complete benchmark or tuning result.
Each method starts empty. Logs are bounded and contain no full QA text.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from itertools import islice
import json
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attrsc.encoders.ollama_embedder import OllamaEmbedder  # noqa: E402
from benchmarks.lmarena_stream.adapters import METHODS, make_policy  # noqa: E402
from benchmarks.lmarena_stream.engine import EvaluationFailure, OnlineEngine  # noqa: E402
from benchmarks.lmarena_stream.output import BoundedJsonlSink  # noqa: E402
from benchmarks.lmarena_stream.runner import BundleSource  # noqa: E402
from benchmarks.lmarena_stream.scoring import CosineAnswerScorer  # noqa: E402
from benchmarks.lmarena_stream.services import LocalOllamaLLM, local_generation_estimator  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, default=ROOT / "results/attrsc_lmarena_streaming_v2/shared")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--max-events", type=int, default=16)
    parser.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--generation-url", default="http://127.0.0.1:6388")
    parser.add_argument("--embedding-url", default="http://127.0.0.1:6389/v1")
    parser.add_argument("--tokenizer-dir", type=Path, default=ROOT / "cache/qwen3_5_tokenizer/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    args = parser.parse_args()
    if not 1 <= args.max_events <= 512 or len(set(args.methods)) != len(args.methods):
        parser.error("smoke length must be 1..512 and methods must be unique")
    output = args.out_dir or ROOT / "results/attrsc_lmarena_streaming_v2" / (
        "p3_smoke_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    if output.exists():
        raise FileExistsError(output)
    ancestor = output.absolute().parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    reserve, budget = 5 * 1024**3, 16 * 1024**2
    if shutil.disk_usage(ancestor).free < reserve + budget:
        raise OSError("insufficient space for bounded smoke outputs plus reserve")
    source = BundleSource(args.bundle_dir)
    if args.max_events >= source.query_count:
        parser.error("smoke must be a proper prefix of the full benchmark")
    estimator = local_generation_estimator(args.tokenizer_dir)
    output.mkdir(parents=True)
    private_encoder = OllamaEmbedder(base_url=args.embedding_url, max_retries=0, timeout=120)
    scorer = CosineAnswerScorer(private_encoder.encode)
    llm = LocalOllamaLLM(base_url=args.generation_url, seed=args.seed)
    report = {"kind": "P3_real_data_prefix_smoke_not_full_benchmark", "rankable_full_benchmark": False,
              "seed": args.seed, "requests_per_method": args.max_events,
              "p1_manifest_sha256": source.verification["manifest_sha256"],
              "protocol_sha256": source.verification["protocol_sha256"],
              "generation_url": args.generation_url, "embedding_url": args.embedding_url,
              "remote_gpu_seconds_measured": False, "status": "running", "runs": {}}
    try:
        for method in args.methods:
            params = source.protocol["methods"][method]["parameters"]
            # Private scoring and method encoding have distinct objects/caches.
            encoder = OllamaEmbedder(base_url=args.embedding_url, max_retries=0, timeout=120)
            adapter = make_policy(method, params, encoder=encoder, llm=llm)
            print(f"starting {method}: {args.max_events} shared requests", flush=True)
            try:
                with BoundedJsonlSink(output / f"{method}.jsonl", max_bytes=2 * 1024**2) as sink:
                    engine = OnlineEngine(islice(source.examples(args.seed), args.max_events), scorer=scorer,
                                          estimator=estimator, event_sink=sink, expected_requests=args.max_events,
                                          expected_seed=args.seed,
                                          run_metadata={"method": method, "parameters": params,
                                                        "smoke_prefix": True,
                                                        "protocol_sha256": report["protocol_sha256"]})
                    result = engine.run(lambda: adapter, seed=args.seed)
                report["runs"][method] = {"summary": result.summary, "diagnostics": adapter.diagnostics()}
                print(f"completed {method}: hits={result.summary['hits']}, misses={result.summary['misses']}", flush=True)
            except EvaluationFailure as exc:
                report["runs"][method] = {"summary": exc.summary, "error": str(exc),
                                          "cause": str(exc.__cause__)}
                raise
            finally:
                adapter.close()
        # Independent audit that every adapter really received exactly the same prefix.
        sequences = []
        for method in args.methods:
            rows = [json.loads(line) for line in (output / f"{method}.jsonl").read_text().splitlines()]
            sequences.append([(row["position"], row["query_id"], row["prompt_sha256"]) for row in rows])
        if any(sequence != sequences[0] for sequence in sequences[1:]):
            raise AssertionError("smoke methods did not consume identical query prefixes")
        report["shared_prefix_sha256"] = hashlib.sha256(json.dumps(sequences[0]).encode()).hexdigest()
        report["status"] = "complete"
    except Exception:
        report["status"] = "failed"
        raise
    finally:
        llm.close()
        report["free_bytes_after"] = shutil.disk_usage(output).free
        (output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        written = sum(path.stat().st_size for path in output.iterdir())
        if written > budget:
            raise OSError("smoke directory exceeded its total byte budget")
        print(f"report: {output / 'summary.json'} ({written} bytes)", flush=True)


if __name__ == "__main__":
    main()
