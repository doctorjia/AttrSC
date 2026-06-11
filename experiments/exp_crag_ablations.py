"""CRAG ablation study entry point.

Ablation studies A1/A2/A3/A4/P1/A8 from `docs/experiments/experiment-plan-crag.md`.
Each invocation runs ONE variant of ONE ablation; use a shell loop or
`nohup` batch to run all variants of an ablation.

Examples
--------
  # A1: 3 variants of ω signal control
  python -m experiments.exp_crag_ablations --ablation A1 --variant full         --out results/ablation_A1_full
  python -m experiments.exp_crag_ablations --ablation A1 --variant no-omega     --out results/ablation_A1_no_omega
  python -m experiments.exp_crag_ablations --ablation A1 --variant no-plateau   --out results/ablation_A1_no_plateau

  # A2: 3 variants of φ_attr mode
  python -m experiments.exp_crag_ablations --ablation A2 --variant full      --out results/ablation_A2_full
  python -m experiments.exp_crag_ablations --ablation A2 --variant no-attr   --out results/ablation_A2_no_attr
  python -m experiments.exp_crag_ablations --ablation A2 --variant text-only --out results/ablation_A2_text_only

  # A3: 2 variants of φ_pres mode
  python -m experiments.exp_crag_ablations --ablation A3 --variant full     --out results/ablation_A3_full
  python -m experiments.exp_crag_ablations --ablation A3 --variant no-pres  --out results/ablation_A3_no_pres

  # A4: 3 variants of scoring mode
  python -m experiments.exp_crag_ablations --ablation A4 --variant three-signal --out results/ablation_A4_three
  python -m experiments.exp_crag_ablations --ablation A4 --variant omega-only   --out results/ablation_A4_omega
  python -m experiments.exp_crag_ablations --ablation A4 --variant linear       --out results/ablation_A4_linear

  # P1: 8 thresholds for cosine_threshold
  python -m experiments.exp_crag_ablations --ablation P1 --variant 0.50 --out results/ablation_P1_t050
  python -m experiments.exp_crag_ablations --ablation P1 --variant 0.85 --out results/ablation_P1_t085

  # A8: 4 learner modes
  python -m experiments.exp_crag_ablations --ablation A8 --variant adaptive   --out results/ablation_A8_adaptive
  python -m experiments.exp_crag_ablations --ablation A8 --variant fixed-0.85 --out results/ablation_A8_fixed085
  python -m experiments.exp_crag_ablations --ablation A8 --variant fixed-0.90 --out results/ablation_A8_fixed090
  python -m experiments.exp_crag_ablations --ablation A8 --variant pop-prior  --out results/ablation_A8_pop_prior

  # A12: v5 strategy comparison (adaptive_v5 / static / adaptive-legacy)
  python -m experiments.exp_crag_ablations --ablation A12 --variant adaptive_v5    --out results/ablation_A12_v5
  python -m experiments.exp_crag_ablations --ablation A12 --variant static         --out results/ablation_A12_static
  python -m experiments.exp_crag_ablations --ablation A12 --variant adaptive-legacy --out results/ablation_A12_legacy

  # A13: τ(e,q) component ablation (α=0.07, β=0.07 default)
  python -m experiments.exp_crag_ablations --ablation A13 --variant full     --out results/ablation_A13_full
  python -m experiments.exp_crag_ablations --ablation A13 --variant no-alpha --out results/ablation_A13_no_alpha
  python -m experiments.exp_crag_ablations --ablation A13 --variant no-beta  --out results/ablation_A13_no_beta
  python -m experiments.exp_crag_ablations --ablation A13 --variant no-both  --out results/ablation_A13_no_both

  # A14: StructuralSubGoal (C1.6) ablation
  python -m experiments.exp_crag_ablations --ablation A14 --variant full        --out results/ablation_A14_full
  python -m experiments.exp_crag_ablations --ablation A14 --variant no-struct   --out results/ablation_A14_no_struct
  python -m experiments.exp_crag_ablations --ablation A14 --variant no-incompat --out results/ablation_A14_no_incompat

  # P11: α sweep (fixed β=0.07)
  python -m experiments.exp_crag_ablations --ablation P11 --variant 0.00 --out results/ablation_P11_a000
  python -m experiments.exp_crag_ablations --ablation P11 --variant 0.07 --out results/ablation_P11_a007

  # P12: β sweep (fixed α=0.07)
  python -m experiments.exp_crag_ablations --ablation P12 --variant 0.00 --out results/ablation_P12_b000
  python -m experiments.exp_crag_ablations --ablation P12 --variant 0.07 --out results/ablation_P12_b007
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Re-use every helper from exp_crag_main / exp_msmarco_balanced
from experiments.exp_crag_main import (
    _aggregate_crag,
    _print_summary_crag,
    _run_with_checkpoint,
    load_crag_dataset,
)
from experiments.exp_msmarco_balanced import (
    AttrHCAdaptiveRunner,
    AttrHCAdaptiveV5Runner,
    AttrHCOffRunner,
    AttrHCStaticRunner,
    _inject_warmup_attrhc,
    evaluate_attrhc,
    evaluate_attrhc_v5,
)
from attrhc.cache import AttrHC
from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.retrieval import ContentDB, DenseRetriever
from attrhc.retrieval.skyline_retriever import SkylineRetriever
from attrhc.utils import ensure_dir, set_seed
from data_pipeline.common import QAExample
from experiments.common import build_pipeline

log = logging.getLogger("exp_crag_ablations")


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CRAG ablation runner (A1/A2/A3/A4/A11/P1/P4/P8/P10)")
    p.add_argument("--ablation", required=True,
                   choices=["A1", "A2", "A3", "A4", "A7", "A8", "A9", "A10", "A11",
                            "A12", "A13", "A14",
                            "P1", "P2", "P4", "P5", "P6", "P7", "P10", "P11", "P12"],
                   help="Which ablation to run")
    p.add_argument("--variant", required=True,
                   help="Variant name (see module docstring for accepted values)")
    p.add_argument("--out", required=True,
                   help="Output directory (e.g. results/ablation_A2_no_attr)")
    p.add_argument("--crag-dir",  default="cache/crag_balanced")
    p.add_argument("--warmup-file", default=None,
                   help="Override warmup file (used by P10 to load warmup_50/100/200/400.jsonl). "
                        "Defaults to <crag-dir>/warmup.jsonl")
    p.add_argument("--db-cache",  default="cache/crag_enriched_local.pkl")
    p.add_argument("--capacity",  type=int,   default=200)
    p.add_argument("--top-k",     type=int,   default=8)
    p.add_argument("--threshold", type=float, default=0.85)
    p.add_argument("--seed",      type=int,   default=42)
    p.add_argument("--backend",   default="openai_compat")
    p.add_argument("--model",     default="gpt-4.1-mini")
    p.add_argument("--base-url",  default="https://api.openai.com/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--text-model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--warmup-generated", default="cache/crag_warmup_gold.jsonl")
    return p.parse_args()


# ── Variant resolution ───────────────────────────────────────────────────────

def _resolve_p1_threshold(variant: str) -> float:
    """P1: variant IS the threshold (0.50 / 0.60 / ... / 0.90)."""
    try:
        t = float(variant)
    except ValueError:
        raise SystemExit(f"P1 variant must be a float threshold, got {variant!r}")
    if not 0.0 <= t <= 1.0:
        raise SystemExit(f"P1 threshold out of [0,1]: {t}")
    return t


def _resolve_omega_mode(variant: str) -> str:
    allowed = {"full", "no-omega", "no-plateau"}
    if variant not in allowed:
        raise SystemExit(f"A1 variant must be one of {allowed}, got {variant!r}")
    return variant


def _resolve_phi_attr_mode(variant: str) -> str:
    allowed = {"full", "no-attr", "text-only"}
    if variant not in allowed:
        raise SystemExit(f"A2 variant must be one of {allowed}, got {variant!r}")
    return variant


def _resolve_phi_pres_mode(variant: str) -> str:
    allowed = {"full", "no-pres"}
    if variant not in allowed:
        raise SystemExit(f"A3 variant must be one of {allowed}, got {variant!r}")
    return variant


def _resolve_score_mode(variant: str) -> str:
    allowed = {"three-signal", "omega-only", "linear"}
    if variant not in allowed:
        raise SystemExit(f"A4 variant must be one of {allowed}, got {variant!r}")
    return variant


def _resolve_learner_mode(variant: str):
    """Returns (use_adaptive_runner, learner_mode_for_adaptive, fixed_threshold).
    A8 variants: adaptive, fixed-0.85, fixed-0.90, pop-prior.
    """
    if variant == "adaptive":
        return True, "adaptive", None
    if variant == "pop-prior":
        return True, "pop-prior", None
    if variant.startswith("fixed-"):
        try:
            t = float(variant.split("-", 1)[1])
        except ValueError:
            raise SystemExit(f"A8 fixed variant: {variant!r}")
        return False, None, t
    raise SystemExit(f"A8 variant must be adaptive/fixed-X/pop-prior, got {variant!r}")


def _resolve_a11_decomposer(variant: str) -> str:
    """A11: LLM vs rule-based decomposer at test time."""
    allowed = {"rule", "llm"}
    if variant not in allowed:
        raise SystemExit(f"A11 variant must be one of {allowed}, got {variant!r}")
    return variant


def _resolve_p4_capacity(variant: str) -> int:
    """P4: cache max_capacity (50 / 100 / 200 / 400 / 800)."""
    allowed = {50, 100, 200, 400, 800}
    try:
        c = int(variant)
    except ValueError:
        raise SystemExit(f"P4 variant must be int, got {variant!r}")
    if c not in allowed:
        raise SystemExit(f"P4 capacity must be one of {sorted(allowed)}, got {c}")
    return c


def _resolve_p10_warmup_size(variant: str) -> int:
    """P10: warmup file size (50 / 100 / 200 / 400)."""
    allowed = {50, 100, 200, 400}
    try:
        n = int(variant)
    except ValueError:
        raise SystemExit(f"P10 variant must be int, got {variant!r}")
    if n not in allowed:
        raise SystemExit(f"P10 warmup size must be one of {sorted(allowed)}, got {n}")
    return n


def _resolve_p2_bins(variant: str) -> int:
    """P2: SkylineRetriever score-plateau B (2 / 5 / 10 / 20 / 50)."""
    allowed = {2, 5, 10, 20, 50}
    try:
        b = int(variant)
    except ValueError:
        raise SystemExit(f"P2 variant must be int, got {variant!r}")
    if b not in allowed:
        raise SystemExit(f"P2 B must be one of {sorted(allowed)}, got {b}")
    return b


def _resolve_p5_grounding(variant: str) -> float:
    """P5: AEJ grounding_threshold (0.20 / 0.30 / ... / 0.80)."""
    allowed = {0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80}
    try:
        t = float(variant)
    except ValueError:
        raise SystemExit(f"P5 variant must be float, got {variant!r}")
    if t not in allowed:
        raise SystemExit(f"P5 grounding_threshold must be one of {sorted(allowed)}, got {t}")
    return t


def _resolve_p6_delta(variant: str) -> float:
    """P6: PerEntryOnlineLearner δ (0.01 / 0.05 / 0.10 / 0.15 / 0.20)."""
    allowed = {0.01, 0.05, 0.10, 0.15, 0.20}
    try:
        d = float(variant)
    except ValueError:
        raise SystemExit(f"P6 variant must be float, got {variant!r}")
    if d not in allowed:
        raise SystemExit(f"P6 δ must be one of {sorted(allowed)}, got {d}")
    return d


def _resolve_p7_decay(variant: str) -> float:
    """P7: CacheConfig decay_lambda (1e-5 / 5e-5 / 1e-4 / 5e-4 / 1e-3 / 1e-2)."""
    allowed = {1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 1e-2}
    try:
        l = float(variant)
    except ValueError:
        raise SystemExit(f"P7 variant must be float, got {variant!r}")
    if l not in allowed:
        raise SystemExit(f"P7 λ must be one of {sorted(allowed)}, got {l}")
    return l


def _resolve_a9_mode(variant: str) -> str:
    """A9: which calibration regime to use. Single variant 'calibrated'
    runs the warmup calibration flow (same as A8-pop-prior)."""
    allowed = {"calibrated"}
    if variant not in allowed:
        raise SystemExit(f"A9 variant must be one of {allowed}, got {variant!r}")
    return variant


def _resolve_a7_verifier(variant: str) -> str:
    """A7: cache-hit correctness verifier (REVIEW P0 #3).

    Variants:
      aej         — spaCy NER + fuzzy + attribute (default v6, zero LLM)
      llm-judge   — GPT-4o-mini oracle (1 LLM call per cache decision)
      entity-only — AEJ with w_ent=1, w_kw=0, w_attr=0
      no-aej      — skip verification (maximize FPR)
    """
    allowed = {"aej", "llm-judge", "entity-only", "no-aej"}
    if variant not in allowed:
        raise SystemExit(f"A7 variant must be one of {allowed}, got {variant!r}")
    return variant


def _resolve_a10_eviction(variant: str) -> str:
    """A10: cache eviction policy (REVIEW P0 #3).

    Variants:
      pareto — three-signal Pareto skyline (v6 default)
      lru    — LRU eviction (recency-weighted)
      fifo   — FIFO queue
      linear — linear geometric-mean task_phi (existing)
    """
    allowed = {"pareto", "lru", "fifo", "linear"}
    if variant not in allowed:
        raise SystemExit(f"A10 variant must be one of {allowed}, got {variant!r}")
    return variant


def _resolve_a12_strategy(variant: str) -> str:
    """A12: v5 strategy comparison (adaptive_v5 / static / adaptive-legacy)."""
    allowed = {"adaptive_v5", "static", "adaptive-legacy"}
    if variant not in allowed:
        raise SystemExit(f"A12 variant must be one of {allowed}, got {variant!r}")
    return variant


def _resolve_a13_component(variant: str) -> tuple[float, float]:
    """A13: τ(e,q) component ablation → returns (alpha, beta).

    Variants:
      full     — α=0.07, β=0.07 (default)
      no-alpha — α=0,    β=0.07
      no-beta  — α=0.07, β=0
      no-both  — α=0,    β=0 (cosine-only threshold)
    """
    mapping = {
        "full":     (0.07, 0.07),
        "no-alpha": (0.00, 0.07),
        "no-beta":  (0.07, 0.00),
        "no-both":  (0.00, 0.00),
    }
    if variant not in mapping:
        raise SystemExit(f"A13 variant must be one of {set(mapping)}, got {variant!r}")
    return mapping[variant]


def _resolve_a14_struct(variant: str) -> "set[str] | None":
    """A14: StructuralSubGoal / C1.6 ablation → returns enabled_checks or None.

    Variants:
      full        — all checks enabled (enabled_checks=None, i.e. C1.1–C1.6)
      no-struct   — disable C1.6 only (remove StructuralSubGoal check)
      no-incompat — disable C1.6 in hard gate; also set γ=0 in τ(e,q)
    """
    allowed = {"full", "no-struct", "no-incompat"}
    if variant not in allowed:
        raise SystemExit(f"A14 variant must be one of {allowed}, got {variant!r}")
    return variant


def _resolve_p11_alpha(variant: str) -> float:
    """P11: α sweep for τ(e,q) = τ_base + α·Ψ_exp + β·V(e)·(1−A_exp)."""
    allowed = {0.0, 0.03, 0.05, 0.07, 0.10, 0.15}
    try:
        a = float(variant)
    except ValueError:
        raise SystemExit(f"P11 variant must be float, got {variant!r}")
    if not any(abs(a - v) < 1e-9 for v in allowed):
        raise SystemExit(f"P11 α must be one of {sorted(allowed)}, got {a}")
    return a


def _resolve_p12_beta(variant: str) -> float:
    """P12: β sweep for τ(e,q) = τ_base + α·Ψ_exp + β·V(e)·(1−A_exp)."""
    allowed = {0.0, 0.03, 0.05, 0.07, 0.10, 0.15}
    try:
        b = float(variant)
    except ValueError:
        raise SystemExit(f"P12 variant must be float, got {variant!r}")
    if not any(abs(b - v) < 1e-9 for v in allowed):
        raise SystemExit(f"P12 β must be one of {sorted(allowed)}, got {b}")
    return b


# ── Warmup calibration for A8 pop-prior (C1 fix) ────────────────────────────

def _warmup_calibrate_for_pop_prior(
    learner,
    cache: "AttrHC",
    warmup_examples: list,
    text_enc,
    decomposer,
) -> None:
    """Pre-fit the population model so `learner.threshold()` returns a real τ_pop
    instead of the fallback 0.85.

    Cross-pairs each entry with every warmup query, computes the 3-signal
    (ω, φ_attr, φ_pres) feature vector, and labels each observation as
    correct=True iff the cached answer and warmup gold answer have F1 ≥ 0.5.
    The self-match (entry ↔ entry.question) is forced to (1.0, φ_attr, φ_pres, True).
    """
    import numpy as np
    from attrhc.cache.three_signal import phi_attr as compute_phi_attr, phi_pres as compute_phi_pres
    from attrhc.metrics import f1_score
    from attrhc.retrieval.skyline_retriever import _key_terms

    entries = list(cache.entries.values())
    log.info("A8 pop-prior calibration: %d entries × %d warmup queries ...",
             len(entries), len(warmup_examples))

    warmup_texts = [ex.question for ex in warmup_examples]
    warmup_embs = text_enc.encode(warmup_texts)
    warmup_answers = [ex.answers[0] if ex.answers else "" for ex in warmup_examples]
    warmup_sub_goals = []
    for ex in warmup_examples:
        try:
            decomp = decomposer(ex.question)
            warmup_sub_goals.append(list(decomp.sub_goals))
        except Exception:
            warmup_sub_goals.append([])

    n_obs = 0
    for entry in entries:
        e_emb = entry.query_embedding
        if e_emb is None:
            continue
        e_ans = str(entry.answer) if entry.answer is not None else ""
        # self-match
        try:
            self_sub_goals = list(decomposer(entry.question).sub_goals)
        except Exception:
            self_sub_goals = []
        if self_sub_goals:
            phi_a_self = compute_phi_attr(entry, self_sub_goals)
            phi_p_self = compute_phi_pres(entry, _key_terms(self_sub_goals))
        else:
            phi_a_self, phi_p_self = 1.0, 1.0
        learner.warmup_update(entry, (1.0, phi_a_self, phi_p_self), True)
        n_obs += 1

        # cross-entry
        for j, (w_emb, w_ans, sub_goals) in enumerate(zip(warmup_embs, warmup_answers, warmup_sub_goals)):
            cos = float(np.dot(e_emb, np.asarray(w_emb, dtype="float32")))
            if cos < 0.50:
                continue
            correct = f1_score(e_ans, [w_ans]) >= 0.5
            if sub_goals:
                phi_a = compute_phi_attr(entry, sub_goals)
                phi_p = compute_phi_pres(entry, _key_terms(sub_goals))
            else:
                phi_a, phi_p = 0.0, 0.0
            learner.warmup_update(entry, (cos, phi_a, phi_p), correct)
            n_obs += 1

    learner.fit_all_after_warmup(cache)
    st = learner.stats(cache)
    log.info(
        "A8 pop-prior: %d obs → %d entries fitted, τ_pop=%.4f, pop_model=%s",
        n_obs, st["entries_fitted"], st["population_threshold"], st["has_pop_model"],
    )


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out)
    ensure_dir(out_dir)

    # Resolve ablation → SkylineRetriever / runner parameters
    sky_attr_mode = "full"
    sky_pres_mode = "full"
    sky_score_mode = "three-signal"
    sky_omega_mode = "full"
    plateau_bins = 10
    grounding_threshold = 0.5
    learner_delta = 0.05
    cache_decay_lambda = 1e-4
    a7_verifier = "aej"
    a10_eviction = "pareto"
    threshold = args.threshold
    use_adaptive = False
    learner_mode = "adaptive"
    # v5-specific parameters
    v5_alpha = 0.07
    v5_beta = 0.07
    v5_gamma = 0.0
    v5_tau_min = 0.75
    v5_tau_max = 0.97
    a14_enabled_checks = None   # None = all checks (C1.1–C1.6)

    if args.ablation == "A1":
        sky_omega_mode = _resolve_omega_mode(args.variant)
        config_to_run = "attrhc_off"
        log.info("A1 variant=%s → omega_mode=%s", args.variant, sky_omega_mode)
    elif args.ablation == "A2":
        sky_attr_mode = _resolve_phi_attr_mode(args.variant)
        config_to_run = "attrhc_off"
        log.info("A2 variant=%s → phi_attr_mode=%s", args.variant, sky_attr_mode)
    elif args.ablation == "A3":
        sky_pres_mode = _resolve_phi_pres_mode(args.variant)
        config_to_run = "attrhc_off"
        log.info("A3 variant=%s → phi_pres_mode=%s", args.variant, sky_pres_mode)
    elif args.ablation == "A4":
        sky_score_mode = _resolve_score_mode(args.variant)
        config_to_run = "attrhc_off"
        log.info("A4 variant=%s → score_mode=%s", args.variant, sky_score_mode)
    elif args.ablation == "P1":
        threshold = _resolve_p1_threshold(args.variant)
        config_to_run = "attrhc_static"
        log.info("P1 variant=%s → cosine_threshold=%.2f", args.variant, threshold)
    elif args.ablation == "A8":
        use_adaptive, learner_mode, fixed_t = _resolve_learner_mode(args.variant)
        if fixed_t is not None:
            threshold = fixed_t
            config_to_run = "attrhc_static"
        else:
            config_to_run = "attrhc_adaptive"
        log.info("A8 variant=%s → config=%s learner_mode=%s threshold=%.2f",
                 args.variant, config_to_run, learner_mode, threshold)
    elif args.ablation == "A11":
        a11_decomp = _resolve_a11_decomposer(args.variant)
        config_to_run = "attrhc_off"
        log.info("A11 variant=%s → decomposer=%s", args.variant, a11_decomp)
    elif args.ablation == "P4":
        cap = _resolve_p4_capacity(args.variant)
        args.capacity = cap
        config_to_run = "attrhc_static"
        log.info("P4 variant=%s → cache_capacity=%d", args.variant, cap)
    elif args.ablation == "P10":
        warmup_n = _resolve_p10_warmup_size(args.variant)
        # Override warmup file path
        if args.warmup_file is None:
            args.warmup_file = f"{args.crag_dir}/warmup_{warmup_n}.jsonl"
        config_to_run = "attrhc_static"
        log.info("P10 variant=%s → warmup_file=%s", args.variant, args.warmup_file)
    elif args.ablation == "P2":
        p2_bins = _resolve_p2_bins(args.variant)
        plateau_bins = p2_bins
        config_to_run = "attrhc_off"
        log.info("P2 variant=%s → plateau_bins=%d", args.variant, p2_bins)
    elif args.ablation == "P5":
        p5_g = _resolve_p5_grounding(args.variant)
        grounding_threshold = p5_g
        # AEJ is only used in adaptive runner (feedback loop), so P5 must run there
        config_to_run = "attrhc_adaptive"
        log.info("P5 variant=%s → grounding_threshold=%.2f (attrhc_adaptive)", args.variant, p5_g)
    elif args.ablation == "P6":
        p6_d = _resolve_p6_delta(args.variant)
        learner_delta = p6_d
        config_to_run = "attrhc_adaptive"
        log.info("P6 variant=%s → learner_delta=%.2f", args.variant, p6_d)
    elif args.ablation == "P7":
        p7_l = _resolve_p7_decay(args.variant)
        cache_decay_lambda = p7_l
        config_to_run = "attrhc_static"
        log.info("P7 variant=%s → decay_lambda=%g", args.variant, p7_l)
    elif args.ablation == "A9":
        a9_mode = _resolve_a9_mode(args.variant)
        config_to_run = "attrhc_adaptive"
        # A9-calibrated: enable warmup calibration (pop-prior style)
        learner_mode = "pop-prior"
        log.info("A9 variant=%s → learner_mode=%s (warmup calibration enabled)",
                 args.variant, learner_mode)
    elif args.ablation == "A7":
        a7_verifier = _resolve_a7_verifier(args.variant)
        config_to_run = "attrhc_adaptive"
        log.info("A7 variant=%s → verifier=%s", args.variant, a7_verifier)
    elif args.ablation == "A10":
        a10_eviction = _resolve_a10_eviction(args.variant)
        config_to_run = "attrhc_static"
        log.info("A10 variant=%s → eviction=%s", args.variant, a10_eviction)
    elif args.ablation == "A12":
        a12_strategy = _resolve_a12_strategy(args.variant)
        if a12_strategy == "adaptive_v5":
            config_to_run = "attrhc_adaptive_v5"
        elif a12_strategy == "static":
            config_to_run = "attrhc_static"
        else:  # adaptive-legacy
            config_to_run = "attrhc_adaptive"
        log.info("A12 variant=%s → config=%s", args.variant, config_to_run)
    elif args.ablation == "A13":
        v5_alpha, v5_beta = _resolve_a13_component(args.variant)
        config_to_run = "attrhc_adaptive_v5"
        log.info("A13 variant=%s → α=%.2f β=%.2f", args.variant, v5_alpha, v5_beta)
    elif args.ablation == "A14":
        a14_variant = _resolve_a14_struct(args.variant)
        if a14_variant == "full":
            a14_enabled_checks = None  # all checks
        elif a14_variant in ("no-struct", "no-incompat"):
            # Remove C1.6 from hard gate; keep C1.1–C1.5
            a14_enabled_checks = {"C1.1", "C1.2", "C1.3", "C1.4", "C1.5"}
            v5_gamma = 0.0  # also disable γ·Ψ_struct in τ(e,q)
        config_to_run = "attrhc_adaptive_v5"
        log.info("A14 variant=%s → enabled_checks=%s γ=%.2f",
                 args.variant, a14_enabled_checks, v5_gamma)
    elif args.ablation == "P11":
        v5_alpha = _resolve_p11_alpha(args.variant)
        config_to_run = "attrhc_adaptive_v5"
        log.info("P11 variant=%s → α=%.4f (β=%.2f fixed)", args.variant, v5_alpha, v5_beta)
    elif args.ablation == "P12":
        v5_beta = _resolve_p12_beta(args.variant)
        config_to_run = "attrhc_adaptive_v5"
        log.info("P12 variant=%s → β=%.4f (α=%.2f fixed)", args.variant, v5_beta, v5_alpha)

    # ── Load dataset + ContentDB + LLM (re-use exp_crag_main setup) ─────
    warmup_examples, test_examples = load_crag_dataset(args.crag_dir)
    # P10: replace warmup with size-specific file
    if args.ablation == "P10" and args.warmup_file is not None:
        with open(args.warmup_file) as f:
            warmup_examples = [QAExample(
                qid=json.loads(l)["qid"],
                question=json.loads(l)["question"],
                answers=json.loads(l)["answers"],
                meta=json.loads(l).get("meta", {}),
            ) for l in f]
        log.info("P10: reloaded %d warmup entries from %s",
                 len(warmup_examples), args.warmup_file)

    encoder_cfg = EncoderConfig(text_model=args.text_model)
    llm_cfg = LLMConfig(
        backend=args.backend,
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        seed=args.seed,   # OpenAI-compatible seed for reproducibility
    )
    cache_cfg = CacheConfig(
        max_capacity=args.capacity,
        decay_lambda=cache_decay_lambda,    # P7
        score_plateau_bins=plateau_bins,   # not used by SkylineRetriever but kept for cache
        skyline_mode=a10_eviction,         # A10 (pareto/lru/fifo/linear)
    )
    bundle = build_pipeline(
        encoder_cfg=encoder_cfg, llm_cfg=llm_cfg, cache_cfg=cache_cfg,
        decomp_llm_cfg=llm_cfg, enrich_docs=False,
    )
    bundle.pipeline.write_back = False
    prebuilt = ContentDB.load(args.db_cache)
    bundle.db.add_many(prebuilt._docs.values())
    log.info("ContentDB: %d docs loaded", len(bundle.db))

    dense_retriever = DenseRetriever(db=bundle.db, encoder=bundle.text_enc)
    gen_llm = bundle.pipeline.gen_llm

    # A11: swap test-time decomposer. A11-rule keeps RuleBasedDecomposer
    # (default); A11-llm uses the LLM Decomposer (costs 1 extra LLM call/query).
    if args.ablation == "A11" and a11_decomp == "llm":
        from attrhc.decompose import Decomposer
        attrhc_decomposer = Decomposer(llm=gen_llm)
        log.info("A11-llm: test-time decomposer = LLM (1 extra LLM call/query)")
    else:
        attrhc_decomposer = RuleBasedDecomposer()

    # ── Build gold warmup pairs (no LLM) ────────────────────────────────
    warmup_pairs = [
        (ex.question, ex.answers[0] if ex.answers else "")
        for ex in warmup_examples
    ]
    log.info("Gold warmup: %d entries", len(warmup_pairs))

    # ── Build runner according to ablation ──────────────────────────────
    if config_to_run in ("attrhc_off", "attrhc_static", "attrhc_adaptive",
                         "attrhc_adaptive_v5"):
        # All use SkylineRetriever — but with potentially different ablation modes
        skyline = SkylineRetriever(
            db=bundle.db, encoder=bundle.text_enc,
            B=plateau_bins,                 # P2
            phi_attr_mode=sky_attr_mode,
            phi_pres_mode=sky_pres_mode,
            score_mode=sky_score_mode,
            omega_mode=sky_omega_mode,
        )
        # Replace the bundle's retriever with our ablation-tuned one
        bundle.pipeline.retriever = skyline
        bundle.retriever = skyline

        # Cache (only needed for static/adaptive/adaptive_v5)
        attrhc_cache = None
        warmup_with_gen = [
            QAExample(qid=ex.qid, question=q, answers=[a], meta=ex.meta)
            for (q, a), ex in zip(warmup_pairs, warmup_examples) if a
        ]
        if config_to_run in ("attrhc_static", "attrhc_adaptive", "attrhc_adaptive_v5"):
            attrhc_cache = AttrHC(
                max_capacity=args.capacity,
                decay_lambda=cache_decay_lambda,        # P7
                skyline_mode=a10_eviction,             # A10
            )
            n_inj = _inject_warmup_attrhc(
                attrhc_cache, attrhc_decomposer, bundle.text_enc, warmup_with_gen,
            )
            log.info("AttrHC cache: %d warmup entries injected", n_inj)

        if config_to_run == "attrhc_off":
            runner = AttrHCOffRunner(
                pipeline=bundle.pipeline, decomposer=attrhc_decomposer,
                top_k=args.top_k,
            )
        elif config_to_run == "attrhc_static":
            runner = AttrHCStaticRunner(
                skyline, gen_llm, cache=attrhc_cache,
                decomposer=attrhc_decomposer, text_enc=bundle.text_enc,
                cosine_threshold=threshold,
                top_k=args.top_k,
                grounding_threshold=grounding_threshold,   # P5
                # A10: force eviction by writing LLM answers back on miss
                write_back=(args.ablation == "A10"),
            )
        elif config_to_run == "attrhc_adaptive":
            # A8 / A9 / A7 / P6 / A12-legacy: same runner, different learner_mode + verifier + delta
            runner = AttrHCAdaptiveRunner(
                skyline, gen_llm, cache=attrhc_cache,
                decomposer=attrhc_decomposer, text_enc=bundle.text_enc,
                fallback_threshold=threshold,
                top_k=args.top_k,
                learner_mode=learner_mode,
                learner_delta=learner_delta,                # P6
                verifier_mode=a7_verifier,                  # A7
            )
        elif config_to_run == "attrhc_adaptive_v5":
            # A12-v5 / A13 / A14 / P11 / P12: closed-form τ(e,q), no online learning
            runner = AttrHCAdaptiveV5Runner(
                skyline, gen_llm, cache=attrhc_cache,
                decomposer=attrhc_decomposer, text_enc=bundle.text_enc,
                tau_base=threshold,
                alpha=v5_alpha,
                beta=v5_beta,
                tau_min=v5_tau_min,
                tau_max=v5_tau_max,
                top_k=args.top_k,
                enabled_checks=a14_enabled_checks,  # A14: None=all, set=subset
            )
            if a14_enabled_checks is not None:
                log.info("A14: hard gate restricted → enabled_checks=%s", a14_enabled_checks)

    # ── I1: clear stale per_query.jsonl from prior runs of the same config ──
    pq_file = out_dir / f"{config_to_run}_per_query.jsonl"
    if pq_file.exists():
        log.warning("Removing stale per-query file: %s", pq_file)
        pq_file.unlink()

    # ── C1: A8 pop-prior needs a fitted population model ─────────────────
    # Without warmup calibration, _pop_coefs is None and _population_threshold
    # stays at fallback_threshold=0.85, making pop-prior identical to fixed-0.85.
    if config_to_run == "attrhc_adaptive" and learner_mode == "pop-prior":
        _warmup_calibrate_for_pop_prior(
            runner.learner, attrhc_cache, warmup_examples, bundle.text_enc,
            attrhc_decomposer,
        )

    if config_to_run == "attrhc_adaptive_v5":
        rows, agg = _run_with_checkpoint(evaluate_attrhc_v5, runner, test_examples,
                                          config_to_run, out_dir)
    else:
        rows, agg = _run_with_checkpoint(evaluate_attrhc, runner, test_examples,
                                          config_to_run, out_dir)
    summary = {config_to_run: agg}
    _print_summary_crag(config_to_run, agg)

    # ── Add ablation metadata to summary.json ──────────────────────────
    summary["ablation"] = {
        "ablation_id": args.ablation,
        "variant": args.variant,
        "phi_attr_mode": sky_attr_mode,
        "phi_pres_mode": sky_pres_mode,
        "score_mode": sky_score_mode,
        "omega_mode": sky_omega_mode,
        "threshold": threshold,
        "learner_mode": learner_mode,
        "config": config_to_run,
        "decomposer": a11_decomp if args.ablation == "A11" else "rule",
        "cache_capacity": args.capacity,
        "warmup_size": len(warmup_examples),
        "v5_alpha": v5_alpha,
        "v5_beta": v5_beta,
        "v5_gamma": v5_gamma,
        "v5_tau_min": v5_tau_min,
        "v5_tau_max": v5_tau_max,
        "a14_enabled_checks": sorted(a14_enabled_checks) if a14_enabled_checks else None,
    }
    summary["warmup_generation"] = {
        "mode": "gold",
        "source": "gold",
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log.info("Summary saved → %s", summary_path)


if __name__ == "__main__":
    main()
