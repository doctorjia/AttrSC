#!/usr/bin/env python3
"""Structural all-MISS control over all P1 seeds; no models or benchmark claims.

This checks data/engine integration only. Synthetic zero token estimates are
deliberately excluded from the output. No production method or training is run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.lmarena_stream.contracts import Decision, PolicyStep, UpdateReport  # noqa: E402
from benchmarks.lmarena_stream.runner import BundleSource  # noqa: E402
from benchmarks.lmarena_stream.scoring import CosineAnswerScorer, GenerationEstimator  # noqa: E402


class AllMissControl:
    def initialize(self, seed):
        self.next_position = 0
        return UpdateReport()

    def decide(self, query):
        assert query.position == self.next_position
        return PolicyStep(Decision("miss"))

    def update(self, event):
        assert event.query.position == self.next_position
        assert event.feedback is not None and event.feedback.reason == "miss"
        self.next_position += 1
        return UpdateReport()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path,
                        default=REPO_ROOT / "results/attrsc_lmarena_streaming_v2/shared")
    args = parser.parse_args()
    source = BundleSource(args.bundle_dir)

    def unexpected_embedding(text):
        raise AssertionError("canonical replay must not need answer embeddings")

    scorer = CosineAnswerScorer(unexpected_embedding)
    estimator = GenerationEstimator(lambda _: 0, lambda _: 0, model="structural_control",
                                    tokenizer="none_not_a_cost_measurement")
    reports = []
    for seed in source.protocol["stream"]["seeds"]:
        engine = source.engine(seed, scorer=scorer, estimator=estimator)
        result = engine.run(AllMissControl, seed=seed)
        assert result.summary["requests"] == result.summary["misses"] == source.query_count
        assert result.summary["update_calls"] == source.query_count
        reports.append({key: result.summary[key] for key in ("seed", "status", "requests", "update_calls")})
    print(json.dumps({"kind": "P2_structural_control_not_benchmark_results",
                      "p1_manifest_sha256": source.verification["manifest_sha256"],
                      "runs": reports}, indent=2))


if __name__ == "__main__":
    main()
