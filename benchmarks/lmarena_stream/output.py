"""Bounded, text-free JSONL output; P5 will add run checkpoint/resume support."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

from .engine import Event, event_dict


class BoundedJsonlSink:
    """Exclusive creation, per-write budget checks and a free-space reserve.

    A JSONL file alone is never evidence of a completed run. If the engine fails,
    the partial audit remains available; only a status=complete RunResult is rankable.
    """

    def __init__(self, path: Path, *, max_bytes: int = 64 * 1024 * 1024,
                 reserve_bytes: int = 5 * 1024**3):
        if max_bytes <= 0 or reserve_bytes < 0:
            raise ValueError("invalid output storage limits")
        self.path = path.absolute()
        self.max_bytes = max_bytes
        self.reserve_bytes = reserve_bytes
        self.written_bytes = 0
        if self.path.exists() or self.path.is_symlink():
            raise FileExistsError(self.path)
        ancestor = self.path.parent
        while not ancestor.exists():
            ancestor = ancestor.parent
        if shutil.disk_usage(ancestor).free < reserve_bytes + max_bytes:
            raise OSError("insufficient free space for event log plus reserve")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("xb")

    def __call__(self, event: Event) -> None:
        payload = (json.dumps(event_dict(event), ensure_ascii=False, allow_nan=False,
                              separators=(",", ":")) + "\n").encode("utf-8")
        if self.written_bytes + len(payload) > self.max_bytes:
            raise OSError("event log exceeds configured byte budget")
        if shutil.disk_usage(self.path.parent).free < self.reserve_bytes + len(payload):
            raise OSError("event log would breach free-space reserve")
        self._handle.write(payload)
        self._handle.flush()
        self.written_bytes += len(payload)

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> BoundedJsonlSink:
        return self

    def __exit__(self, *_args) -> None:
        self.close()
