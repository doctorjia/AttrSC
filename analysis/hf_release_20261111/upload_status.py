"""Print sanitized, read-only status from this release's Xet upload logs."""
from datetime import datetime, timezone
from pathlib import Path
import json


CONTROL = Path(__file__).resolve().parent
LOGS = CONTROL.parents[1] / "results/hf_release_20261111/xet_cache/logs"


def main():
    files = sorted(LOGS.glob("xet_*.log"))
    latest = max(files, key=lambda path: path.stat().st_mtime, default=None)
    completed = {}
    last_success = None
    latest_success = None
    latest_event = None
    warnings = errors = latest_blocks = 0
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue  # The writer may still be completing its last line.
                fields = event.get("fields", {})
                timestamp = event.get("timestamp")
                if path == latest:
                    warnings += event.get("level") == "WARN"
                    errors += event.get("level") == "ERROR"
                    if isinstance(timestamp, str):
                        latest_event = timestamp
                if fields.get("message") != "Completed upload_xorb API call":
                    continue
                key, size = fields.get("hash"), fields.get("size")
                if not isinstance(key, str) or not isinstance(size, int) or size < 0:
                    continue
                completed[key] = size
                if isinstance(timestamp, str):
                    last_success = max(last_success or timestamp, timestamp)
                    if path == latest:
                        latest_success = max(latest_success or timestamp, timestamp)
                if path == latest:
                    latest_blocks += 1
    print(json.dumps({
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "successful_unique_blocks": len(completed),
        "successful_unique_payload_bytes": sum(completed.values()),
        "latest_success_at_utc": last_success,
        "latest_process": {
            "log_filename": latest.name if latest else None,
            "warning_count": warnings,
            "error_count": errors,
            "successful_completion_events": latest_blocks,
            "latest_event_at_utc": latest_event,
            "latest_success_at_utc": latest_success,
        },
        "upload_receipt_present": (CONTROL / "upload_receipt.json").is_file(),
        "byte_scope": "Server-confirmed Xet payload bytes, deduplicated by block hash; not logical dataset bytes or a completion percentage.",
    }, indent=2))


if __name__ == "__main__":
    main()
