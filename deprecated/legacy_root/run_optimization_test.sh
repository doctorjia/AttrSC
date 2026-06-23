#!/bin/bash
# Test script for AttrHC optimizations
# Runs 100 hotpotqa queries with cache ON and OFF, then compares results
# Usage: ./run_optimization_test.sh

set -e

OUT_DIR="${OUT_DIR:-results/exp_optimization_test}"
LOG_FILE="optimization_test.log"
DATASET="hotpotqa"
LIMIT=100

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo "=================================================="
echo "AttrHC Optimization Test"
echo "=================================================="
echo "Dataset: $DATASET"
echo "Limit: $LIMIT queries per configuration"
echo "Output: $OUT_DIR"
echo "=================================================="

# Check API key
if [ -z "$OPENAI_API_KEY" ]; then
    echo -e "${RED}ERROR: OPENAI_API_KEY not set${NC}"
    exit 1
fi

# Create output directory
mkdir -p "$OUT_DIR"

# Backend configuration
BACKEND="openai_compat"
MODEL="gpt-4o-mini"
BASE_URL="https://api.deepseek.com/v1"
ENCODER_TYPE="openai"
EMBEDDING_MODEL="text-embedding-3-small"
EMBEDDING_BASE_URL="https://api.openai.com/v1"

# Common args
COMMON_ARGS=(
    --dataset "$DATASET"
    --limit "$LIMIT"
    --backend "$BACKEND"
    --model "$MODEL"
    --base-url "$BASE_URL"
    --encoder-type "$ENCODER_TYPE"
    --embedding-model "$EMBEDDING_MODEL"
    --embedding-base-url "$EMBEDDING_BASE_URL"
    --out "$OUT_DIR"
    --warmup 30
)

echo ""
echo -e "${YELLOW}[1/4] Running AttrHC with cache OFF (baseline)...${NC}"
echo "--------------------------------------------------"
python -m experiments.exp1_e2e \
    "${COMMON_ARGS[@]}" \
    --cache off \
    2>&1 | tee -a "$LOG_FILE"

echo ""
echo -e "${YELLOW}[2/4] Running AttrHC with cache ON (optimized)...${NC}"
echo "--------------------------------------------------"
python -m experiments.exp1_e2e \
    "${COMMON_ARGS[@]}" \
    --cache on \
    2>&1 | tee -a "$LOG_FILE"

echo ""
echo -e "${YELLOW}[3/4] Comparing results...${NC}"
echo "--------------------------------------------------"

# Extract and compare results
OFF_SUMMARY="$OUT_DIR/exp1/$DATASET/summary_off.json"
ON_SUMMARY="$OUT_DIR/exp1/$DATASET/summary_on.json"

if [ ! -f "$OFF_SUMMARY" ] || [ ! -f "$ON_SUMMARY" ]; then
    echo -e "${RED}ERROR: Summary files not found${NC}"
    echo "OFF: $OFF_SUMMARY"
    echo "ON: $ON_SUMMARY"
    exit 1
fi

echo ""
echo "=================================================="
echo "RESULTS COMPARISON"
echo "=================================================="
echo ""
echo "| Metric           | Cache OFF | Cache ON  | Delta |"
echo "|------------------|-----------|----------|-------|"

# Function to extract JSON value
get_val() {
    local file=$1
    local key=$2
    python3 -c "import json; d=json.load(open('$file')); print(d.get('$key', 'N/A'))"
}

# Extract metrics
off_em=$(python3 -c "import json; print(json.load(open('$OFF_SUMMARY')).get('em', 0))")
off_f1=$(python3 -c "import json; print(json.load(open('$OFF_SUMMARY')).get('f1', 0))")
off_p50=$(python3 -c "import json; print(json.load(open('$OFF_SUMMARY')).get('latency', {}).get('p50', 0))")
off_cache_hit=$(python3 -c "import json; print(json.load(open('$OFF_SUMMARY')).get('cache_hit_rate', 0))")

on_em=$(python3 -c "import json; print(json.load(open('$ON_SUMMARY')).get('em', 0))")
on_f1=$(python3 -c "import json; print(json.load(open('$ON_SUMMARY')).get('f1', 0))")
on_p50=$(python3 -c "import json; print(json.load(open('$ON_SUMMARY')).get('latency', {}).get('p50', 0))")
on_cache_hit=$(python3 -c "import json; print(json.load(open('$ON_SUMMARY')).get('cache_hit_rate', 0))")
on_cache_states=$(python3 -c "import json; print(json.load(open('$ON_SUMMARY')).get('cache_state_counts', {}))")

# Calculate deltas
em_delta=$(python3 -c "print(round($on_em - $off_em, 4))")
f1_delta=$(python3 -c "print(round($on_f1 - $off_f1, 4))")
p50_delta=$(python3 -c "print(round(($on_p50 - $off_p50) / $off_p50 * 100, 1))")

echo "| EM               | $(printf '%.4f' $off_em)  | $(printf '%.4f' $on_em)  | $(printf '%+.4f' $em_delta) |"
echo "| F1               | $(printf '%.4f' $off_f1)  | $(printf '%.4f' $on_f1)  | $(printf '%+.4f' $f1_delta) |"
echo "| P50 Latency (ms) | $(printf '%.0f' $off_p50)   | $(printf '%.0f' $on_p50)   | $(printf '%+.1f%%' $p50_delta) |"
echo "| Cache Hit Rate   | N/A      | $(printf '%.2f%%' $(python3 -c "print($on_cache_hit * 100)"))  | -     |"

echo ""
echo "Cache States (ON):"
echo "$on_cache_states"

echo ""
echo "=================================================="
echo -e "${GREEN}Test complete!${NC}"
echo "=================================================="
echo "Full results:"
echo "  - Cache OFF: $OFF_SUMMARY"
echo "  - Cache ON:  $ON_SUMMARY"
echo "  - Log: $LOG_FILE"
echo ""
echo "Run 'python -m experiments.exp_batch --datasets $DATASET --limit $LIMIT --cache-modes off on --out results/exp_full' for full experiment"