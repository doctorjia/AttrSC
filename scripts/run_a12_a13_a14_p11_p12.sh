#!/usr/bin/env bash
# Launch A12 / A13 / A14 / P11 / P12 ablation variants.
# Each variant runs in background with nohup.
# Model: gpt-4.1-mini (default)
set -euo pipefail

CRAG_DIR="cache/crag_balanced"
DB="cache/crag_enriched_local.pkl"
LOG_DIR="logs"
mkdir -p "$LOG_DIR"

run_variant() {
    local ablation="$1"
    local variant="$2"
    local out_tag="$3"
    local out_dir="results/ablation_${out_tag}"

    if [ -f "${out_dir}/summary.json" ]; then
        echo "[SKIP] ${ablation} ${variant} — summary.json exists"
        return
    fi
    echo "[LAUNCH] ${ablation} ${variant} → ${out_dir}"
    nohup python -m experiments.exp_crag_ablations \
        --ablation "${ablation}" \
        --variant  "${variant}" \
        --out      "${out_dir}" \
        --crag-dir "${CRAG_DIR}" \
        --db-cache "${DB}" \
        > "${LOG_DIR}/ablation_${out_tag}.log" 2>&1 &
    echo "  PID=$!"
}

# ── A12: v5 strategy comparison ──────────────────────────────────────────────
run_variant A12 adaptive_v5     A12_adaptive_v5
run_variant A12 static          A12_static
run_variant A12 adaptive-legacy A12_legacy

# ── A13: τ(e,q) component ablation ───────────────────────────────────────────
run_variant A13 full     A13_full
run_variant A13 no-alpha A13_no_alpha
run_variant A13 no-beta  A13_no_beta
run_variant A13 no-both  A13_no_both

# ── A14: StructuralSubGoal (C1.6) ablation ───────────────────────────────────
run_variant A14 full        A14_full
run_variant A14 no-struct   A14_no_struct
run_variant A14 no-incompat A14_no_incompat

# ── P11: α sweep (β=0.07 fixed) ──────────────────────────────────────────────
for alpha in 0.00 0.03 0.05 0.07 0.10 0.15; do
    tag="P11_a$(echo $alpha | sed 's/\.//')"
    run_variant P11 "$alpha" "$tag"
done

# ── P12: β sweep (α=0.07 fixed) ──────────────────────────────────────────────
for beta in 0.00 0.03 0.05 0.07 0.10 0.15; do
    tag="P12_b$(echo $beta | sed 's/\.//')"
    run_variant P12 "$beta" "$tag"
done

echo ""
echo "All variants launched. Monitor with:"
echo "  tail -f logs/ablation_A12_adaptive_v5.log"
echo "  ps aux | grep exp_crag_ablations"
