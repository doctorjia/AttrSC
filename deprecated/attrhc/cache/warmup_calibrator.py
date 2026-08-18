"""DEPRECATED — warmup calibrator is ablation-only in AttrSC v5
(`docs/AttrSC_design_v5.md` §2.2.6).

Reason: `WarmupCalibrator` pre-populates `PerEntryOnlineLearner` from a
held-out calibration set so that serving starts with data-driven τ_i.
v5 replaces the per-entry learner with the closed-form τ(e, q) formula
(`attrhc.cache.tau_v5`), which needs no warmup calibration.

Kept in place because `experiments/exp_v7_main.py` and the
`attrsc_adaptive` ablation runner still call `WarmupCalibrator`. Do not
use in new code.

---

Warmup-integrated calibration — eliminates cold start in online serving
(historical reference).

During the warmup phase, WarmupCalibrator runs a single offline pass over
calibration queries (paraphrases + hard negatives *not* in the eval split)
to pre-populate PerEntryOnlineLearner.  When serving begins, every cache
entry already has a data-driven threshold instead of the fixed FALLBACK.

Calibration data split (avoids eval leakage):
  warmup.jsonl      → 100 original QA pairs → CacheEntry population
  calibration.jsonl → para_idx 2-9 + hard_neg pool → this module
  test.jsonl        → para_idx 0-1 + novel → evaluation only

Calibration flow per query:
  1. decompose + embed query
  2. Tier 1 hard gate → find best_entry + raw cosine  (no threshold applied)
  3. retrieve docs
  4. AEJ(cached_answer, docs, sub_goals) → (correct, score)
  5. learner.warmup_update(entry, (cos, phi_attr, phi_pres), correct)
After all queries:
  6. learner.fit_all_after_warmup(cache)  → per-entry τ_i + population prior τ_pop
"""
from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, TYPE_CHECKING

import numpy as np

warnings.warn(
    "attrhc.cache.warmup_calibrator is DEPRECATED — warmup calibrator is "
    "ablation-only in AttrSC v5 (see docs/AttrSC_design_v5.md §2.2.6).",
    DeprecationWarning,
    stacklevel=2,
)

if TYPE_CHECKING:
    from .attrhc import AttrSC
    from .aej import AttributeEnhancedJudge
    from .online_learner import PerEntryOnlineLearner
    from ..decompose.schema import SubGoal

log = logging.getLogger(__name__)


@dataclass
class CalibrationQuery:
    qid: str
    question: str
    answers: list[str]
    type: str = "paraphrase"       # "paraphrase" | "hard_negative"
    original_qid: str = ""


@dataclass
class CalibrationRecord:
    entry_id: str
    qid: str
    query_type: str
    cos: float
    phi_attr: float
    phi_pres: float
    correct: bool
    aej_score: float


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    an = a / (np.linalg.norm(a) + 1e-9)
    bn = b / (np.linalg.norm(b) + 1e-9)
    return float(np.dot(an, bn))


class WarmupCalibrator:
    """Offline calibration pass during warmup.

    Args:
        cache:      populated AttrSC instance (entries already inserted)
        learner:    PerEntryOnlineLearner to pre-populate
        aej:        AttributeEnhancedJudge
        decomposer: callable str → Decomposition
        embedder:   callable str → np.ndarray
        retriever:  callable str → list[str]  (document texts)
                    May be None; if None, AEJ receives empty docs → neutral score.
    """

    def __init__(
        self,
        cache: "AttrSC",
        learner: "PerEntryOnlineLearner",
        aej: "AttributeEnhancedJudge",
        decomposer: Callable[[str], object],
        embedder: Callable[[str], np.ndarray],
        retriever: Callable[[str], list[str]] | None = None,
    ) -> None:
        self.cache = cache
        self.learner = learner
        self.aej = aej
        self.decomposer = decomposer
        self.embedder = embedder
        self.retriever = retriever
        self._calibrated = False

    def run(self, calibration_queries: list[CalibrationQuery]) -> list[CalibrationRecord]:
        """Execute offline calibration and fit learner thresholds.

        Returns a list of CalibrationRecord for diagnostics / serialisation.
        """
        if self._calibrated:
            log.warning(
                "WarmupCalibrator.run() called a second time — skipping. "
                "Create a new instance to re-calibrate."
            )
            return []

        records: list[CalibrationRecord] = []

        for cq in calibration_queries:
            decomp = self.decomposer(cq.question)
            sub_goals: list["SubGoal"] = list(decomp.sub_goals)
            q_emb = np.asarray(self.embedder(cq.question), dtype=np.float32)

            # Tier 1 gate only — no threshold applied, just find best entry
            candidates = [
                e for e in self.cache.entries.values()
                if self.cache._passes_hard_gate(e, sub_goals)
            ]
            if not candidates:
                log.debug("[calibrate] %s: no Tier-1 candidates, skip", cq.qid)
                continue

            best_entry = max(
                candidates,
                key=lambda e: _cosine(q_emb, e.query_embedding),
            )
            cos = _cosine(q_emb, best_entry.query_embedding)

            # Compute three-signal features for this (query, entry) pair
            from .three_signal import phi_attr as compute_phi_attr
            from .three_signal import phi_pres as compute_phi_pres
            from ..retrieval.skyline_retriever import _key_terms
            phi_a = compute_phi_attr(best_entry, sub_goals)
            phi_p = compute_phi_pres(best_entry, _key_terms(sub_goals))

            # Retrieve docs (pass empty list if no retriever)
            retrieved_docs: list[str] = []
            if self.retriever is not None:
                try:
                    retrieved_docs = self.retriever(cq.question)
                except Exception as exc:
                    log.warning("[calibrate] retrieval error for %s: %s", cq.qid, exc)

            correct, score = self.aej.judge(
                str(best_entry.answer) if not isinstance(best_entry.answer, str)
                else best_entry.answer,
                retrieved_docs, sub_goals
            )

            self.learner.warmup_update(best_entry, (cos, phi_a, phi_p), correct)
            records.append(CalibrationRecord(
                entry_id=best_entry.entry_id,
                qid=cq.qid,
                query_type=cq.type,
                cos=cos,
                phi_attr=phi_a,
                phi_pres=phi_p,
                correct=correct,
                aej_score=score,
            ))

        # Fit per-entry thresholds + population prior
        self.learner.fit_all_after_warmup(self.cache)
        self._calibrated = True
        self._log_summary(records)
        return records

    @staticmethod
    def load_jsonl(path: str | Path) -> list[CalibrationQuery]:
        """Load calibration queries from a JSONL file.

        Expected fields per line: qid, question, answers, type (optional),
        original_qid (optional).
        """
        queries: list[CalibrationQuery] = []
        with Path(path).open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                queries.append(CalibrationQuery(
                    qid=obj["qid"],
                    question=obj["question"],
                    answers=obj.get("answers", []),
                    type=obj.get("type", "paraphrase"),
                    original_qid=obj.get("original_qid", ""),
                ))
        return queries

    @staticmethod
    def save_records(records: list[CalibrationRecord], path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            for r in records:
                f.write(json.dumps({
                    "entry_id": r.entry_id,
                    "qid": r.qid,
                    "type": r.query_type,
                    "cos": r.cos,
                    "phi_attr": r.phi_attr,
                    "phi_pres": r.phi_pres,
                    "correct": r.correct,
                    "aej_score": r.aej_score,
                }, ensure_ascii=False) + "\n")
        log.info("Saved %d calibration records to %s", len(records), path)

    def _log_summary(self, records: list[CalibrationRecord]) -> None:
        if not records:
            log.warning("[calibrate] No calibration records produced")
            return
        total = len(records)
        n_correct = sum(r.correct for r in records)
        by_type: dict[str, int] = {}
        for r in records:
            by_type[r.query_type] = by_type.get(r.query_type, 0) + 1
        n_distinct_entries = len({r.entry_id for r in records})
        st = self.learner.stats(self.cache)
        log.info(
            "[calibrate] %d records | %d correct (%.0f%%) | "
            "%d distinct entries | types=%s | "
            "per-entry fitted=%d | τ_pop=%.4f",
            total, n_correct, 100 * n_correct / total,
            n_distinct_entries, by_type,
            st["entries_fitted"], st["population_threshold"],
        )
