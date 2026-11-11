#!/usr/bin/env python3
"""P4 real sequence-prefix smoke using local BGE, fresh MVR actor and private Qwen scoring.

Use the isolated mvr-cache Python environment. No checkpoints or QA corpora are
loaded by the policy; no model/token caches are written to disk.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from itertools import islice
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attrsc.encoders.ollama_embedder import OllamaEmbedder
from benchmarks.lmarena_stream.adapters import make_policy
from benchmarks.lmarena_stream.adapters.mvr_replay import TrainingOptions
from benchmarks.lmarena_stream.engine import EvaluationFailure, OnlineEngine
from benchmarks.lmarena_stream.output import BoundedJsonlSink
from benchmarks.lmarena_stream.runner import BundleSource
from benchmarks.lmarena_stream.scoring import CosineAnswerScorer
from benchmarks.lmarena_stream.services import local_generation_estimator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, default=ROOT / "results/attrsc_lmarena_streaming_v2/shared")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--max-events", type=int, default=72)
    parser.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--embedding-url", default="http://127.0.0.1:6389/v1")
    parser.add_argument("--tokenizer-dir", type=Path, default=ROOT / "cache/qwen3_5_tokenizer/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    parser.add_argument("--training-max-epochs", type=int, help="Explicit smoke-only cap override, recorded in output")
    parser.add_argument("--training-max-steps", type=int, help="Explicit smoke-only cap override, recorded in output")
    args = parser.parse_args()
    if not 1 <= args.max_events <= 512:
        parser.error("smoke must contain 1..512 queries from the shared prefix")
    output = args.out_dir or ROOT / "results/attrsc_lmarena_streaming_v2" / (
        "p4_smoke_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    if output.exists():
        raise FileExistsError(output)
    ancestor = output.absolute().parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    reserve, budget = 5 * 1024**3, 8 * 1024**2
    if shutil.disk_usage(ancestor).free < reserve + budget:
        raise OSError("insufficient disk reserve for bounded P4 smoke")
    source = BundleSource(args.bundle_dir)
    config = source.protocol["methods"]["mvr_cache_online"]
    training = dict(config["training"])
    overrides = {}
    for arg, key in ((args.training_max_epochs, "max_epochs_per_update"),
                     (args.training_max_steps, "max_optimizer_steps_per_update")):
        if arg is not None:
            training[key] = overrides[key] = arg
    options = TrainingOptions.from_protocol(training)
    estimator = local_generation_estimator(args.tokenizer_dir)
    private_encoder = OllamaEmbedder(base_url=args.embedding_url, max_retries=0, timeout=120)
    scorer = CosineAnswerScorer(private_encoder.encode)
    adapter = make_policy("mvr_cache_online", config["parameters"], training=options, device=args.device)
    report = {"kind": "P4_real_data_prefix_smoke_not_full_benchmark", "rankable_full_benchmark": False,
              "seed": args.seed, "requests": args.max_events, "status": "running",
              "p1_manifest_sha256": source.verification["manifest_sha256"],
              "protocol_sha256": source.verification["protocol_sha256"], "parameters": config["parameters"],
              "training": asdict(options), "smoke_overrides": overrides,
              "private_embedding_url": args.embedding_url, "private_remote_gpu_seconds_measured": False,
              "free_bytes_before": shutil.disk_usage(ancestor).free}
    output.mkdir(parents=True)
    try:
        with BoundedJsonlSink(output / "mvr_cache_online.jsonl", max_bytes=4 * 1024**2) as sink:
            def log(event):
                sink(event)
                if (event.position + 1) % 8 == 0 or adapter.training_audit and adapter.training_audit[-1]["position"] == event.position:
                    print(f"requests={event.position + 1}, pairs={adapter.real_observations}, "
                          f"model/index={adapter._state.model_version}/{adapter._state.index_version}", flush=True)
            engine = OnlineEngine(islice(source.examples(args.seed), args.max_events), scorer=scorer,
                                  estimator=estimator, event_sink=log, expected_requests=args.max_events,
                                  expected_seed=args.seed,
                                  run_metadata={"method": "mvr_cache_online", "smoke_prefix": True,
                                                "parameters": config["parameters"], "training": asdict(options),
                                                "smoke_overrides": overrides,
                                                "protocol_sha256": report["protocol_sha256"]})
            result = engine.run(lambda: adapter, seed=args.seed)
        report["summary"] = result.summary
        report["diagnostics"] = adapter.diagnostics()
        rows = [json.loads(line) for line in (output / "mvr_cache_online.jsonl").read_text().splitlines()]
        sequence = [(r["position"], r["query_id"], r["prompt_sha256"]) for r in rows]
        report["shared_prefix_sha256"] = hashlib.sha256(json.dumps(sequence).encode()).hexdigest()
        report["first_16_prefix_sha256"] = hashlib.sha256(json.dumps(sequence[:16]).encode()).hexdigest()
        report["status"] = "complete"
    except EvaluationFailure as exc:
        report.update(status="failed", summary=exc.summary, error=str(exc), cause=repr(exc.__cause__))
        if adapter._state is not None:
            report["diagnostics"] = adapter.diagnostics()
        raise
    finally:
        adapter.close()
        report["free_bytes_after"] = shutil.disk_usage(output).free
        encoded = (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
        if len(encoded) > 4 * 1024**2:
            raise OSError("summary exceeded byte budget")
        (output / "summary.json").write_bytes(encoded)
        written = sum(p.stat().st_size for p in output.iterdir())
        if written > budget:
            raise OSError("P4 smoke exceeded total byte budget")
        print(f"report: {output / 'summary.json'} ({written} bytes)", flush=True)


if __name__ == "__main__":
    main()
