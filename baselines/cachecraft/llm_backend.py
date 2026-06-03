"""VLLMBackend — OpenAI-compat wrapper for a vLLM server.

Extends OpenAICompat with a metrics helper that reads vLLM 0.21's Prometheus
/metrics endpoint to compute per-request prefix-cache hit rate from counter
deltas (vllm:prefix_cache_hits / vllm:prefix_cache_queries).
"""

from __future__ import annotations

import re

import requests

from attrhc.llm.openai_compat import OpenAICompat
from attrhc.llm.base import LLMResponse

# vLLM 0.21 (v1 engine) exposes these COUNTERS, not gauges.
_METRIC_HITS = "vllm:prefix_cache_hits"
_METRIC_QUERIES = "vllm:prefix_cache_queries"


def _parse_counter(text: str, name: str) -> float:
    """Extract the first numeric value for a Prometheus counter by name."""
    for line in text.splitlines():
        if line.startswith(name) and not line.startswith("#"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return float(parts[-1])
                except ValueError:
                    pass
    return 0.0


class VLLMBackend(OpenAICompat):
    """OpenAI-compat backend pointed at a local vLLM server.

    Wraps generate() to compute per-request prefix-cache hit rate by
    snapshotting vllm:prefix_cache_hits / vllm:prefix_cache_queries
    before and after each call.

    Args:
        base_url:    e.g. "http://127.0.0.1:8000/v1"
        model:       model ID served by vLLM
        metrics_url: Prometheus endpoint (default: inferred from base_url)
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        metrics_url: str | None = None,
        temperature: float = 0.1,
        max_new_tokens: int = 512,
    ) -> None:
        super().__init__(
            model_id=model,
            base_url=base_url,
            api_key_env="VLLM_API_KEY",  # vLLM ignores auth by default
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
        if metrics_url is None:
            base = base_url.rstrip("/")
            if base.endswith("/v1"):
                base = base[:-3]
            metrics_url = base + "/metrics"
        self._metrics_url = metrics_url
        # Track last seen counter values for delta calculation.
        self._last_hits: float = 0.0
        self._last_queries: float = 0.0
        self._last_request_hit_rate: float = 0.0

    # ── metrics ────────────────────────────────────────────────────────────────

    def raw_metrics(self) -> str:
        try:
            resp = requests.get(self._metrics_url, timeout=2.0)
            resp.raise_for_status()
            return resp.text
        except Exception:
            return ""

    def _snapshot(self) -> tuple[float, float]:
        """Return (hits_counter, queries_counter) from /metrics."""
        text = self.raw_metrics()
        if not text:
            return self._last_hits, self._last_queries
        return _parse_counter(text, _METRIC_HITS), _parse_counter(text, _METRIC_QUERIES)

    def prefix_cache_hit_rate(self) -> float:
        """Return the prefix-cache hit rate of the most recent generate() call.

        Computed as delta(hits) / delta(queries) between the snapshots taken
        immediately before and after the generate() call.  Returns 0.0 if
        there was no delta (metrics unavailable or no requests processed).
        """
        return self._last_request_hit_rate

    # ── override generate to bracket with metric snapshots ────────────────────

    def generate(self, prompt: str, *, system: str | None = None, **kw) -> LLMResponse:
        hits_before, queries_before = self._snapshot()
        result = super().generate(prompt, system=system, **kw)
        hits_after, queries_after = self._snapshot()

        delta_queries = queries_after - queries_before
        delta_hits = hits_after - hits_before
        self._last_request_hit_rate = (
            round(delta_hits / delta_queries, 4) if delta_queries > 0 else 0.0
        )
        self._last_hits = hits_after
        self._last_queries = queries_after
        return result
