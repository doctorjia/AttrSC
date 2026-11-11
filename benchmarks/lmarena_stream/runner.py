"""Evaluator-side connection to the verified P1 bundle; no data passed to policies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow.parquet as pq

from .data import file_record, verify_bundle
from .engine import OnlineEngine, PrivateExample
from .protocol import load_protocol
from .scoring import CosineAnswerScorer, GenerationEstimator


class BundleSource:
    """Read original Parquet in memory, reuse small P1 orders; never copy vectors/data.

    This object belongs exclusively to the evaluator. It must never be included
    in policy factories, policy constructors or update messages.
    """

    def __init__(self, bundle_dir: Path):
        self.bundle_dir = bundle_dir.resolve()
        self.verification = verify_bundle(self.bundle_dir)
        self.protocol = load_protocol(self.bundle_dir / "protocol.json")
        manifest = json.loads((self.bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        self._artifact_records = manifest["artifacts"]
        query_file = manifest["source"]["files"]["queries"]
        self._table = pq.read_table(query_file["path"],
                                    columns=["prompt", self.protocol["dataset"]["canonical_answer_column"]])
        if file_record(Path(query_file["path"])) != {key: query_file[key] for key in ("bytes", "sha256")}:
            raise ValueError("source changed while loading evaluator snapshot")
        inventory = pq.read_table(self.bundle_dir / "query_inventory.parquet")
        self._row_by_id = dict(zip(inventory["query_id"].to_pylist(),
                                  inventory["source_row_index"].to_pylist()))

    @property
    def query_count(self) -> int:
        return self.protocol["dataset"]["expected"]["queries"]

    def examples(self, seed: int) -> Iterator[PrivateExample]:
        if seed not in self.protocol["stream"]["seeds"]:
            raise ValueError("seed absent from frozen P1 protocol")
        name = f"order_seed_{seed}.npy"
        order = np.load(self.bundle_dir / name, allow_pickle=False)
        if file_record(self.bundle_dir / name) != self._artifact_records[name]:
            raise ValueError("order changed after P1 verification")
        for query_id in order:
            row = self._row_by_id[int(query_id)]
            yield PrivateExample(int(query_id), self._table["prompt"][row].as_py(),
                                 self._table[self.protocol["dataset"]["canonical_answer_column"]][row].as_py())

    def engine(self, seed: int, *, scorer: CosineAnswerScorer, estimator: GenerationEstimator,
               **options) -> OnlineEngine:
        dataset = self.protocol["dataset"]
        if (scorer.model != dataset["equivalence_embedding_model"]
                or scorer.dimensions != dataset["equivalence_embedding_dimensions"]
                or scorer.threshold != dataset["answer_equivalence_threshold_inclusive"]):
            raise ValueError("answer scorer differs from the frozen P1 protocol")
        if seed not in self.protocol["stream"]["seeds"]:
            raise ValueError("seed absent from frozen P1 protocol")
        metadata = dict(options.pop("run_metadata", {}))
        metadata.update({"protocol_sha256": self.verification["protocol_sha256"],
                         "p1_manifest_sha256": self.verification["manifest_sha256"]})
        return OnlineEngine(self.examples(seed), scorer=scorer, estimator=estimator,
                            expected_requests=self.query_count, expected_seed=seed,
                            run_metadata=metadata, **options)
