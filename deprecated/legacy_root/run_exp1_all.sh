#!/bin/bash
# Run full exp1 experiments for all datasets

BASE_URL="http://127.0.0.1:6388/v1"
DATASETS=("crag" "popqa" "hotpotqa" "timeqa" "loong")
OUT_DIR="results/exp1"
WARMUP=50
TOP_K=8
CAPACITY=1000

# CRAG data path
CRAG_PATH="/root/datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2"

echo "Starting full exp1 experiments at $(date)"
echo "============================================"

for DATASET in "${DATASETS[@]}"; do
    echo ""
    echo "[$(date)] Starting dataset: $DATASET"
    echo "------------------------------------------------"

    # Build command common args
    CMD="python -m experiments.exp1_e2e \
        --dataset $DATASET \
        --backend ollama \
        --model qwen2.5:7b-instruct \
        --decomp-model qwen2.5:1.5b-instruct \
        --base-url $BASE_URL \
        --top-k $TOP_K \
        --out $OUT_DIR \
        --warmup $WARMUP"

    # Add dataset-specific args
    if [ "$DATASET" == "crag" ]; then
        CMD="$CMD --data-path $CRAG_PATH"
    fi

    # Run with cache ON
    echo "[$(date)] Running $DATASET with cache ON..."
    $CMD --cache on 2>&1 | tee -a "${OUT_DIR}/${DATASET}_cache_on.log"
    echo "[$(date)] $DATASET cache ON completed at $(date)"

    # Run with cache OFF (capacity=0)
    echo "[$(date)] Running $DATASET with cache OFF..."
    $CMD --cache off 2>&1 | tee -a "${OUT_DIR}/${DATASET}_cache_off.log"
    echo "[$(date)] $DATASET cache OFF completed at $(date)"

    echo "[$(date)] Finished dataset: $DATASET"
done

echo ""
echo "============================================"
echo "All experiments completed at $(date)"