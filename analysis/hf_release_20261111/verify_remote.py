"""Check anonymous, revision-pinned loading of the published benchmark tables.

Run only after upload_receipt.json exists. On the current host, prefix the
command with LD_LIBRARY_PATH=/root/miniforge3/lib. No data rows are logged.
"""
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import json
import os
import re


CONTROL = Path(__file__).resolve().parent
ROOT = CONTROL.parents[1]
CACHE = ROOT / "results/hf_release_20261111/remote_usage_cache"
REPO = "DoctorJia/AnswerReuse-Arena"
EXPECTED = {
    "queries": {
        "rows": 42580,
        "schema": {
            "id": "int64", "prompt": "string", "ID_Set": "int64",
            "dataset_name": "string", "response_gpt-4.1-nano": "string",
            "source_row_id": "int64", "source_occurrence_count": "int32",
            "semantic_neighbor_count": "int64",
            "equivalent_neighbor_count": "int64",
            "non_equivalent_neighbor_count": "int64", "max_query_sim": "float32",
        },
    },
    "semantic_pairs": {
        "rows": 256993,
        "schema": {
            "pair_id": "int64", "query_id_1": "int64", "query_id_2": "int64",
            "source_row_id_1": "int64", "source_row_id_2": "int64",
            "query_sim": "float32", "answer_sim": "float32",
            "is_equivalent": "bool",
        },
    },
}


def main():
    receipt_path = CONTROL / "upload_receipt.json"
    if not receipt_path.is_file():
        raise SystemExit("Upload receipt not found; run this check after upload completion.")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    revision = receipt.get("revision", "")
    if receipt.get("repo_id") != REPO or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise SystemExit("Upload receipt has an unexpected repository or commit revision.")

    # Isolate validation caches from both local dataset tests and the uploader.
    # Disable implicit credentials before importing either Hub client library.
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_CACHE"] = str(CACHE / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(CACHE / "datasets")
    os.environ["HF_XET_CACHE"] = str(CACHE / "xet")

    report_path = CONTROL / "remote_usage_validation.json"
    report = {
        "repo_id": REPO, "revision": revision, "status": "running",
        "authentication": "Explicit token=False; implicit credentials disabled",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "cache_dir": str(CACHE), "configurations": {},
    }
    stage = "import client libraries"
    try:
        from datasets import DownloadConfig, load_dataset
        from huggingface_hub import HfApi

        report["libraries"] = {
            package: version(package) for package in ("datasets", "huggingface_hub", "pyarrow")
        }
        stage = "anonymous repository lookup"
        info = HfApi(token=False).repo_info(REPO, repo_type="dataset", revision=revision)
        if info.private or info.sha != revision:
            raise ValueError("Repository visibility or revision differs from the receipt.")
        report["public_repository_verified"] = True
        for config_name, expected in EXPECTED.items():
            stage = f"load and validate {config_name}"
            dataset = load_dataset(
                REPO, config_name, split="train", revision=revision, token=False,
                cache_dir=str(CACHE / "datasets"),
                download_config=DownloadConfig(cache_dir=str(CACHE / "downloads"), token=False),
            )
            schema = {name: feature.dtype for name, feature in dataset.features.items()}
            result = {"split": "train", "rows": len(dataset), "schema": schema}
            report["configurations"][config_name] = result
            if len(dataset) != expected["rows"] or schema != expected["schema"]:
                raise ValueError("Row count or schema differs from the frozen benchmark.")
            if dataset.column_names != list(expected["schema"]):
                raise ValueError("Column order differs from the frozen benchmark.")
            result["passed"] = True
            print(f"Verified public {config_name}: {len(dataset)} rows, {len(schema)} columns", flush=True)
            del dataset
        report["status"] = "passed"
    except Exception as error:
        # Exception bodies can contain remote URLs or data; record only context
        # and the exception class, never credentials or prompt/answer content.
        report.update(status="failed", failed_stage=stage, error_type=type(error).__name__)
    finally:
        report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "passed":
        raise SystemExit(f"Remote validation failed during {stage}; see {report_path}")
    print(f"Remote validation passed: {report_path}", flush=True)


if __name__ == "__main__":
    main()
