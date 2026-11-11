"""Load the frozen streaming contract without importing any model or adapter."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any


METHODS = ("attrsc", "gptcache", "cortex", "krites", "gencache", "vcache", "mvr_cache_online")
PROTOCOL_ID = "attrsc_lmarena_streaming_v2"


def configurations(protocol: dict[str, Any], method: str) -> list[dict[str, Any]]:
    """Expand the preregistered grid, including the reference configuration."""
    spec = protocol["methods"][method]
    axes = spec["search_grid"]
    keys = sorted(axes)
    return [dict(spec["parameters"], **dict(zip(keys, values)))
            for values in itertools.product(*(axes[key] for key in keys))]


def validate_protocol(protocol: dict[str, Any]) -> None:
    def require(condition: bool, message: str) -> None:
        if not condition:
            raise ValueError(f"invalid protocol: {message}")

    require(protocol["protocol_id"] == PROTOCOL_ID, "unsupported protocol_id")
    require(protocol["schema_version"] == 1, "unsupported schema_version")
    stream = protocol["stream"]
    seeds = stream["seeds"]
    require(seeds == [42, 43, 44], "the shared seeds must be [42, 43, 44]")
    require(stream["permutation"] == "numpy.Generator(PCG64(seed)).permutation(sorted_query_ids)",
            "unsupported permutation algorithm")
    require(stream["passes_per_run"] == 1 and stream["score_from_position"] == 0,
            "every event must be scored exactly once, including cold start")
    require(stream["fresh_state_per_method_config_seed"] is True, "state must reset between runs")
    require(stream["extra_historical_qa"] is False and stream["task_trained_checkpoint"] is False,
            "external QA and task-trained checkpoints are forbidden")
    require(stream["event_order"] == ["decide", "score", "authorized_feedback", "update"],
            "test before update is required")
    require(stream["feedback"] == "miss_or_explicitly_paid_verification_only",
            "evaluation gold cannot be free training feedback")
    require(stream["future_query_access"] is False, "future queries must remain hidden")
    require(protocol["cache"]["capacity_entries"] is None and protocol["cache"]["eviction"] == "none",
            "the main experiment has unlimited entry capacity and no eviction")
    require(set(protocol["methods"]) == set(METHODS), "expected exactly seven methods")
    require(protocol["selection"]["label"] == "best_in_hindsight_not_unbiased_test",
            "post-hoc selection must be labelled explicitly")
    expected = protocol["dataset"]["expected"]
    require(all(type(value) is int and value >= 0 for value in expected.values()), "invalid dataset counts")
    require(expected["queries"] > 0, "empty stream")
    require(expected["positive_pairs"] + expected["negative_pairs"] == expected["pairs"],
            "pair counts do not add up")
    require(expected["isolated_queries"] <= expected["queries"], "invalid isolate count")
    require(protocol["dataset"]["canonical_answer_column"] == "response_gpt-4.1-nano",
            "canonical answer column changed")
    require(protocol["dataset"]["query_pair_threshold_exclusive"] == 0.8
            and protocol["dataset"]["answer_equivalence_threshold_inclusive"] == 0.8,
            "source label thresholds changed")
    for method in METHODS:
        spec = protocol["methods"][method]
        require(set(spec["search_grid"]) <= set(spec["parameters"]), f"unknown search axis: {method}")
        configs = configurations(protocol, method)
        encoded = [json.dumps(config, sort_keys=True) for config in configs]
        require(0 < len(configs) <= protocol["selection"]["max_configs_per_method"],
                f"invalid search budget: {method}")
        require(len(set(encoded)) == len(encoded), f"duplicate search configurations: {method}")
        require(spec["parameters"] in configs, f"reference configuration absent from grid: {method}")
    for method in ("vcache", "mvr_cache_online"):
        parameters = protocol["methods"][method]["parameters"]
        require(parameters["min_real_observations"] == 4 and parameters["synthetic_anchor_count"] == 2,
                "native observation gate is two anchors plus four real observations")
        require(parameters["fixed_cosine_fallback"] is False, "cold start must not use cosine fallback")
    require(protocol["storage"]["minimum_free_bytes"] >= 0
            and protocol["storage"]["max_bundle_bytes"] > 0, "invalid storage limits")
    require(all(protocol["storage"][key] is False for key in
                ("copy_source_parquet", "export_embeddings", "overwrite_existing_bundle")),
            "P1 must reference existing data and refuse overwrite")


def load_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    validate_protocol(protocol)
    return protocol
