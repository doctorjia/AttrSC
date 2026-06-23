#!/bin/bash
cd /root/AttrSC
echo "[$(date +%H:%M:%S)] Starting A11/P4 retry"

JOBS=(
  "A11-rule:--ablation A11 --variant rule"
  "A11-llm:--ablation A11 --variant llm"
  "P4-50:--ablation P4 --variant 50"
  "P4-100:--ablation P4 --variant 100"
  "P4-200:--ablation P4 --variant 200"
  "P4-400:--ablation P4 --variant 400"
  "P4-800:--ablation P4 --variant 800"
)
for J in "${JOBS[@]}"; do
  NAME="${J%%:*}"
  FLAGS="${J#*:}"
  OUT="results/exp_crag_ablation_${NAME}"
  LOG="logs/exp_crag_ablation_${NAME}.log"
  if [ -f "$OUT/summary.json" ]; then
    echo "[$(date +%H:%M:%S)] $NAME already done, skipping"
    continue
  fi
  echo "[$(date +%H:%M:%S)] $NAME starting"
  python -m experiments.exp_crag_ablations $FLAGS \
      --out "$OUT" --seed 42 > "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] $NAME done, exit=$?"
done
echo "[$(date +%H:%M:%S)] A11/P4 retry complete"
