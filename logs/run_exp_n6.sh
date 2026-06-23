#!/usr/bin/env bash
# EXP-N6 — AEJ weight grid sweep [REVIEW m5]
# Plan: docs/experiments/2026-06-07-exp-n6-plan.md
# 5x5 main grid (25 cells) + 2 corner cells = 27 cells total.
# Single process amortises LLM client + DB + encoder init.
#
# NOTE: no `set -e` — harness manages its own skip-existing via per-cell summary.json.
cd /root/AttrSC
LOG_DIR=logs
RES_DIR=results/exp_n6_aej_weight_grid
LOG="${LOG_DIR}/exp_n6_aej_weight_grid.log"
mkdir -p $LOG_DIR

# v6 baseline defaults (pinned here so future default changes don't silently drift)
TEXT_MODEL=BAAI/bge-base-en-v1.5
CRAG_DIR=cache/crag_balanced
DB_CACHE=cache/crag_enriched_local.pkl
CAPACITY=200
TOP_K=8
THRESHOLD=0.85
SEED=42

echo "=== [$(date '+%H:%M:%S')] EXP-N6 starting ===" | tee -a $LOG
python -m experiments.exp_aej_weight_grid \
    --crag-dir $CRAG_DIR \
    --db-cache $DB_CACHE \
    --capacity $CAPACITY \
    --top-k $TOP_K \
    --threshold $THRESHOLD \
    --text-model $TEXT_MODEL \
    --seed $SEED \
    --out $RES_DIR 2>&1 | tee -a $LOG
EXIT=$?
echo "=== [$(date '+%H:%M:%S')] EXP-N6 exit=$EXIT ===" | tee -a $LOG
exit $EXIT
