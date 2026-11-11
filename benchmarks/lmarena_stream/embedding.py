"""Numerically checked native Ollama embedding requests with durable physical usage.

The V100/Qwen3 service can poison subsequent requests after a large prefill
microbatch. Use a fixed small microbatch, never replace invalid vectors with zeros.
"""

import fcntl
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from .durable import DurableLog


class StableOllamaEmbedding:
    dim = 4096
    model = "qwen3-embedding:8b"

    def __init__(self, base_url, *, lock_path, observer=None, client=None):
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.lock_path, self.observer = Path(lock_path), observer
        self.client = client or httpx.Client(timeout=600, trust_env=False)

    def encode(self, texts):
        if not isinstance(texts, str):
            return np.stack([self.encode(text) for text in texts])
        # Different workers must not reload this shared runner with different
        # microbatch options while another worker is using it.
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for batch in (32, 16):
                start = perf_counter()
                receipt = {"calls": 1, "num_batch": batch, "success": False}
                try:
                    response = self.client.post(self.base_url + "/api/embed", json={
                        "model": self.model, "input": [texts], "keep_alive": "30m",
                        "truncate": True, "options": {"num_batch": batch, "num_ctx": 32768}})
                    receipt["http_status"] = response.status_code
                    response.raise_for_status()
                    payload = response.json()
                    vector = np.asarray(payload["embeddings"], dtype=np.float32)
                    if vector.shape != (1, self.dim) or not np.isfinite(vector).all():
                        raise ValueError("nonfinite or malformed embedding response")
                    norm = np.linalg.norm(vector[0])
                    if not np.isfinite(norm) or norm <= 0:
                        raise ValueError("invalid embedding response norm")
                    receipt.update(success=True, input_tokens=payload.get("prompt_eval_count"),
                                   service_total_ns=payload.get("total_duration"))
                    return vector[0] / norm
                except (httpx.HTTPStatusError, ValueError, KeyError) as exc:
                    receipt["error"] = type(exc).__name__
                    numerical = isinstance(exc, ValueError) or (
                        isinstance(exc, httpx.HTTPStatusError) and
                        exc.response.status_code == 500 and "NaN" in exc.response.text)
                    if not numerical or batch == 16:
                        raise
                finally:
                    receipt["seconds"] = perf_counter() - start
                    if self.observer is not None:
                        self.observer(receipt)

    def close(self):
        self.client.close()


class EmbeddingUsage:
    """New physical calls, including failed attempts; historical costs stay intact."""
    def __init__(self, path, reserve):
        path = Path(path)
        self.log = DurableLog(path, committed_bytes=path.stat().st_size if path.exists() else None,
                              reserve=reserve, maximum=64 * 1024**2)

    def observer(self, role):
        return lambda receipt: self.log.write({"role": role, **receipt})

    def totals(self):
        import json
        from collections import Counter
        groups = {}
        for line in self.log.path.open():
            row = json.loads(line)
            bucket = groups.setdefault(row["role"], Counter())
            bucket.update(calls=1, failed_calls=int(not row["success"]), seconds=row["seconds"],
                          observed_input_tokens=row.get("input_tokens") or 0,
                          unknown_input_token_calls=int(row.get("input_tokens") is None))
        return {role: dict(values) for role, values in groups.items()}

    def close(self):
        self.log.close()
