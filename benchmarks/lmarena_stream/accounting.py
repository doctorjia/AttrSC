"""Evaluator-only metrics. Wrong hits never receive token savings credit."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, fields
from typing import Any

import numpy as np

from .contracts import Cost, Memory, UpdateReport
from .scoring import Score, TokenEstimate


class Ledger:
    def __init__(self) -> None:
        self.counts: Counter = Counter()
        self.costs: dict[str, Counter] = {}
        self.stop_reasons: Counter = Counter()
        self.peak_memory = {field.name: None for field in fields(Memory)}
        self.serving_latencies: list[float] = []
        self.online_latencies: list[float] = []
        self.seconds: Counter = Counter()

    def charge(self, cost: Cost) -> None:
        bucket = self.costs.setdefault(cost.category, Counter())
        bucket.update({key: value for key, value in asdict(cost).items() if key != "category"})

    def record_score(self, *, hit: bool, score: Score, baseline: TokenEstimate) -> None:
        self.counts["requests"] += 1
        self.counts["hits" if hit else "misses"] += 1
        self.counts["wrong_answers"] += int(not score.equivalent)
        self.counts["estimated_baseline_input_tokens"] += baseline.input_tokens
        self.counts["estimated_baseline_output_tokens"] += baseline.output_tokens
        if hit:
            self.counts["correct_hits" if score.equivalent else "wrong_hits"] += 1
            self.counts["gross_avoided_tokens"] += baseline.total
            if score.equivalent:
                self.counts["correct_hit_avoided_tokens"] += baseline.total
        else:
            self.counts["backend_replay_calls"] += 1
            self.counts["estimated_miss_generation_tokens"] += baseline.total

    def record_report(self, report: UpdateReport) -> None:
        self.counts["entry_admissions"] += report.admissions
        self.counts["synthetic_anchors"] += report.synthetic_anchors
        self.stop_reasons.update(report.training_stop_reasons)
        for key, value in asdict(report.memory).items():
            if value is not None:
                previous = self.peak_memory[key]
                self.peak_memory[key] = value if previous is None else max(previous, value)

    def summary(self, *, status: str) -> dict[str, Any]:
        names = ("requests", "hits", "misses", "correct_hits", "wrong_hits", "wrong_answers",
                 "backend_replay_calls", "entry_admissions", "synthetic_anchors", "real_observations",
                 "update_calls", "estimated_baseline_input_tokens", "estimated_baseline_output_tokens",
                 "estimated_miss_generation_tokens", "gross_avoided_tokens", "correct_hit_avoided_tokens")
        result = {name: self.counts[name] for name in names}
        extra_tokens = sum(bucket["input_tokens"] + bucket["output_tokens"] for bucket in self.costs.values())
        net = self.counts["correct_hit_avoided_tokens"] - extra_tokens
        result.update({
            "status": status, "costs": {key: dict(value) for key, value in self.costs.items()},
            "live_generation_calls": 0,
            "verification_calls": (self.costs.get("verification", Counter())["calls"]
                                   + self.costs.get("judge", Counter())["calls"]),
            "gold_access_verification_calls": self.costs.get("verification", Counter())["calls"],
            "semantic_judge_calls": self.costs.get("judge", Counter())["calls"],
            "actual_extra_llm_tokens": extra_tokens,
            "net_correct_hit_token_savings": net,
            "net_tokens_per_request": net / self.counts["requests"] if self.counts["requests"] else None,
            "wrong_hit_fraction": self.counts["wrong_hits"] / self.counts["hits"] if self.counts["hits"] else None,
            "training_steps": self.costs.get("training", Counter())["optimizer_steps"],
            "training_updates": self.costs.get("training", Counter())["calls"],
            "training_seconds": self.costs.get("training", Counter())["seconds"],
            "reindex_seconds": self.costs.get("reindex", Counter())["seconds"],
            "gpu_seconds": sum(bucket["gpu_seconds"] for bucket in self.costs.values()),
            "training_stop_reasons": dict(self.stop_reasons), "peak_memory": dict(self.peak_memory),
            "phase_seconds": dict(self.seconds),
            "serving_latency_p50": self._percentile(self.serving_latencies, 50),
            "serving_latency_p95": self._percentile(self.serving_latencies, 95),
            "online_latency_p50": self._percentile(self.online_latencies, 50),
            "online_latency_p95": self._percentile(self.online_latencies, 95),
        })
        return result

    @staticmethod
    def _percentile(values: list[float], percentile: int) -> float | None:
        return float(np.percentile(values, percentile)) if values else None
