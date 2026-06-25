#!/usr/bin/env bash
# P0 AttrSC ablation/sensitivity queue for CRAG Repeat v2 / VLDB.
#
# Runs full GPT write-back evaluations for promoted AttrSC settings and
# write-back / eviction policy variants. Existing summary.json files are skipped.
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
WARMUP_STATE="${WARMUP_STATE:-cache/attrsc_warmup_v5_cap620.pkl}"
OUT_ROOT="${OUT_ROOT:-results/vldb_ablation/p0_full_gpt}"
LOG_DIR="${LOG_DIR:-logs/vldb_ablation/p0_full_gpt}"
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
  echo "P0 queue started at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "Promoted control already available at results/vldb_ablation/full_gpt_writeback/G1_without_C1_5_predicate"

  # Tier-1 gate ablations. C1.5-disabled is the promoted control and is not rerun here.
  run_cell "G1_strict_all" \
    --attrsc-enabled-checks all
  run_cell "G1_without_C1_3_time_numeric_content" \
    --attrsc-enabled-checks "C1.1,C1.2,C1.4,C1.5,C1.6"
  run_cell "G1_without_C1_4_type_coverage" \
    --attrsc-enabled-checks "C1.1,C1.2,C1.3,C1.5,C1.6"
  run_cell "G1_without_C1_6_struct" \
    --attrsc-enabled-checks "C1.1,C1.2,C1.3,C1.4,C1.5"

  # Parameter sensitivity under the promoted C1.5-disabled gate.
  for tau in 0.82 0.84 0.85 0.86; do
    run_cell "P0_T1_tau_base_${tau}_no_C15" \
      --attrsc-enabled-checks "$PROMOTED_CHECKS" \
      --attrsc-tau-base "$tau"
  done

  run_cell "P0_T2_alpha_0_00_beta_0_07_no_C15" \
    --attrsc-enabled-checks "$PROMOTED_CHECKS" \
    --attrsc-alpha 0.00 --attrsc-beta 0.07
  run_cell "P0_T2_alpha_0_14_beta_0_07_no_C15" \
    --attrsc-enabled-checks "$PROMOTED_CHECKS" \
    --attrsc-alpha 0.14 --attrsc-beta 0.07
  for beta in 0.00 0.05 0.10 0.14; do
    run_cell "P0_T2_alpha_0_07_beta_${beta}_no_C15" \
      --attrsc-enabled-checks "$PROMOTED_CHECKS" \
      --attrsc-alpha 0.07 --attrsc-beta "$beta"
  done

  for tau_max in 0.90 0.93 0.95; do
    run_cell "P0_T3_tau_max_${tau_max}_no_C15" \
      --attrsc-enabled-checks "$PROMOTED_CHECKS" \
      --attrsc-tau-max "$tau_max"
  done

  # Write-back policy and ASR threshold ablations under promoted gate.
  run_cell "P0_WB_off_no_C15" \
    --attrsc-enabled-checks "$PROMOTED_CHECKS" \
    --no-write-back
  for asr in 0.50 0.60 0.80; do
    run_cell "P0_WB_asr_${asr}_lookup_no_C15" \
      --attrsc-enabled-checks "$PROMOTED_CHECKS" \
      --attrsc-write-back-mode asr \
      --attrsc-write-back-threshold "$asr" \
      --attrsc-eviction-policy lookup_aligned
  done
  run_cell "P0_WB_all_lookup_no_C15" \
    --attrsc-enabled-checks "$PROMOTED_CHECKS" \
    --attrsc-write-back-mode all \
    --attrsc-eviction-policy lookup_aligned

  # Classic replacement policies for write-back cache pressure.
  for policy in fifo lru lfu; do
    run_cell "P0_WB_asr_0_70_${policy}_no_C15" \
      --attrsc-enabled-checks "$PROMOTED_CHECKS" \
      --attrsc-write-back-mode asr \
      --attrsc-write-back-threshold 0.70 \
      --attrsc-eviction-policy "$policy"
    run_cell "P0_WB_all_${policy}_no_C15" \
      --attrsc-enabled-checks "$PROMOTED_CHECKS" \
      --attrsc-write-back-mode all \
      --attrsc-eviction-policy "$policy"
  done

  echo "P0 queue finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee "$LOG_DIR/driver.log"
