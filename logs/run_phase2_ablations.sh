#!/bin/bash
# Sequencer for Phase 2 ablations: A9 + P2 + P5 + P6 + P7
# Plan 1 from 2026-06-06 progress doc.
# NOTE: no `set -e` — individual failures must not abort the rest.
cd /root/AttrSC
LOG_DIR=logs
RES_DIR=results
SEED=42

declare -a JOBS
# A9: WarmupCalibrator enabled (1 variant)
JOBS+=("A9-calibrated:--ablation A9 --variant calibrated")
# P2: score plateau B (5 variants, attrsc_off)
JOBS+=("P2-2:--ablation P2 --variant 2")
JOBS+=("P2-5:--ablation P2 --variant 5")
JOBS+=("P2-10:--ablation P2 --variant 10")
JOBS+=("P2-20:--ablation P2 --variant 20")
JOBS+=("P2-50:--ablation P2 --variant 50")
# P5: AEJ grounding_threshold (7 variants, attrsc_adaptive)
JOBS+=("P5-0.20:--ablation P5 --variant 0.20")
JOBS+=("P5-0.30:--ablation P5 --variant 0.30")
JOBS+=("P5-0.40:--ablation P5 --variant 0.40")
JOBS+=("P5-0.50:--ablation P5 --variant 0.50")
JOBS+=("P5-0.60:--ablation P5 --variant 0.60")
JOBS+=("P5-0.70:--ablation P5 --variant 0.70")
JOBS+=("P5-0.80:--ablation P5 --variant 0.80")
# P6: PerEntryOnlineLearner δ (5 variants, attrsc_adaptive)
JOBS+=("P6-0.01:--ablation P6 --variant 0.01")
JOBS+=("P6-0.05:--ablation P6 --variant 0.05")
JOBS+=("P6-0.10:--ablation P6 --variant 0.10")
JOBS+=("P6-0.15:--ablation P6 --variant 0.15")
JOBS+=("P6-0.20:--ablation P6 --variant 0.20")
# P7: recency decay λ (6 variants, attrsc_static)
JOBS+=("P7-1e-05:--ablation P7 --variant 1e-05")
JOBS+=("P7-5e-05:--ablation P7 --variant 5e-05")
JOBS+=("P7-1e-04:--ablation P7 --variant 1e-04")
JOBS+=("P7-5e-04:--ablation P7 --variant 5e-04")
JOBS+=("P7-1e-03:--ablation P7 --variant 1e-03")
JOBS+=("P7-1e-02:--ablation P7 --variant 1e-02")

for J in "${JOBS[@]}"; do
    NAME="${J%%:*}"
    FLAGS="${J#*:}"
    OUT=$RES_DIR/exp_crag_ablation_$NAME
    LOG=$LOG_DIR/exp_crag_ablation_$NAME.log
    if [ -f "$OUT/summary.json" ]; then
        echo "[$(date +%H:%M:%S)] $NAME already done, skipping"
        continue
    fi
    echo "[$(date +%H:%M:%S)] $NAME starting → $OUT"
    python -m experiments.exp_crag_ablations $FLAGS \
        --out $OUT --seed $SEED > $LOG 2>&1
    EXIT=$?
    if [ $EXIT -ne 0 ]; then
        echo "[$(date +%H:%M:%S)] $NAME FAILED exit=$EXIT, continuing"
        continue
    fi
    echo "[$(date +%H:%M:%S)] $NAME done"
done
echo "[$(date +%H:%M:%S)] Phase 2 sequence complete (24 variants)"
