#!/usr/bin/env bash
# P1 AttrSC ablation/sensitivity queue for CRAG Repeat v2 / VLDB.
#
# Runs the 10 full GPT cells requested after the P0 queue:
#   - missing Tier-1 gate ablations: without C1.1 / C1.2
#   - tau_base low endpoints: 0.78 / 0.80 under the promoted no-C1.5 gate
#   - tau_min endpoints: 0.70 / 0.80 under the promoted no-C1.5 gate
#   - alpha/beta interaction corners under the promoted no-C1.5 gate
#
# Existing summary.json files are skipped, so the queue is safe to resume.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
WARMUP_STATE="${WARMUP_STATE:-cache/attrsc_warmup_v5_cap620.pkl}"
OUT_ROOT="${OUT_ROOT:-results/vldb_ablation/p1_full_gpt}"
LOG_DIR="${LOG_DIR:-logs/vldb_ablation/p1_full_gpt}"
CAPACITY="${CAPACITY:-620}"
THRESHOLD="${THRESHOLD:-0.85}"
TOP_K="${TOP_K:-8}"
BACKEND="${BACKEND:-openai_compat}"
MODEL="${MODEL:-gpt-4.1-mini}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4.1-mini}"
BASE_URL="${BASE_URL:-https://api.openai.com/v1}"
API_KEY_ENV="${API_KEY_ENV:-OPENAI_API_KEY}"
TEXT_MODEL="${TEXT_MODEL:-BAAI/bge-base-en-v1.5}"
PROMOTED_CHECKS="${PROMOTED_CHECKS:-C1.1,C1.2,C1.3,C1.4,C1.6}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "$OUT_ROOT" "$LOG_DIR"

COMMON_ARGS=(
  --hn-set /dev/null
  --warmup-file "$DATA_DIR/warmup_620.jsonl"
  --warmup-paraphrase-file "$DATA_DIR/warmup/calibration_paras.jsonl"
  --warmup-hn-file "$DATA_DIR/warmup/calibration_hn.jsonl"
  --test-paraphrase "$DATA_DIR/test/test_paraphrase.jsonl"
  --test-hn "$DATA_DIR/test/test_hn.jsonl"
  --test-novel "$DATA_DIR/test/test_novel.jsonl"
  --crag-dir "$DATA_DIR"
  --db-cache "$DATA_DIR/content_db.pkl"
  --warmup-state "$WARMUP_STATE"
  --capacity "$CAPACITY"
  --threshold "$THRESHOLD"
  --top-k "$TOP_K"
  --backend "$BACKEND"
  --model "$MODEL"
  --judge-model "$JUDGE_MODEL"
  --base-url "$BASE_URL"
  --api-key-env "$API_KEY_ENV"
  --text-model "$TEXT_MODEL"
  --systems attrsc_adaptive
)

run_cell() {
  local name="$1"
  shift
  local out_dir="$OUT_ROOT/$name"
  local log="$LOG_DIR/${name}.log"
  mkdir -p "$out_dir"
  if [ -f "$out_dir/summary.json" ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SKIP  $name"
    return 0
  fi
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] START $name"
  python -m experiments.exp_v7_main \
    "${COMMON_ARGS[@]}" \
    --out "$out_dir" \
    "$@" \
    > "$log" 2>&1
  local code=$?
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] DONE  $name exit=$code"
  return "$code"
}

{
  echo "P1 queue started at $(date -u +%Y-%m-%dT%H:%M:%SZ)"

  # Complete Tier-1 gate ablation table. These mirror the P0 G1 cells and
  # intentionally keep C1.5 enabled because each G1 cell removes only one gate.
  run_cell "G1_without_C1_1_entity" \
    --attrsc-enabled-checks "C1.2,C1.3,C1.4,C1.5,C1.6"
  run_cell "G1_without_C1_2_geo" \
    --attrsc-enabled-checks "C1.1,C1.3,C1.4,C1.5,C1.6"

  # Lower tau_base endpoints under the promoted C1.5-disabled gate.
  for tau in 0.78 0.80; do
    run_cell "P1_T1_tau_base_${tau}_no_C15" \
      --attrsc-enabled-checks "$PROMOTED_CHECKS" \
      --attrsc-tau-base "$tau"
  done

  # tau_min sensitivity under the promoted C1.5-disabled gate.
  for tau_min in 0.70 0.80; do
    run_cell "P1_T3_tau_min_${tau_min}_no_C15" \
      --attrsc-enabled-checks "$PROMOTED_CHECKS" \
      --attrsc-tau-min "$tau_min"
  done

  # Alpha/beta interaction corners under the promoted C1.5-disabled gate.
  for alpha in 0.00 0.14; do
    for beta in 0.10 0.14; do
      run_cell "P1_T2_alpha_${alpha}_beta_${beta}_no_C15" \
        --attrsc-enabled-checks "$PROMOTED_CHECKS" \
        --attrsc-alpha "$alpha" \
        --attrsc-beta "$beta"
    done
  done

  echo "P1 queue finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee "$LOG_DIR/driver.log"
