#!/usr/bin/env bash
# VLDB reviewer-critical sequential experiment queue.
#
# Goal:
#   Run the VLDB ablation/sensitivity suite in a dependency-aware order with
#   exactly one active experiment stage at a time.  This script is intended to
#   be launched once via nohup; it stops at the first failing stage unless
#   CONTINUE_ON_ERROR=1 is set.
#
# Order:
#   00 data validation
#   01 extractor cache artifacts
#   02 budget calibration
#   03 hard-gate calibration/sweep
#   04 matched offline baselines
#   05 oracle/end-to-end track split prerequisite: INJ1 LLM warmup injection
#   06 track split evaluation
#   07 larger capacity sensitivity
#   08 domain-shift sensitivity
#   09 cache-entry scale stress
set -u -o pipefail

cd "$(dirname "$0")/.."

RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
QUEUE_ROOT="${QUEUE_ROOT:-logs/vldb_ablation/sequential_queue/$RUN_ID}"
STATUS_JSONL="$QUEUE_ROOT/status.jsonl"
DRIVER_LOG="$QUEUE_ROOT/driver.log"

DATA_DIR="${DATA_DIR:-cache/crag_repeat_v2}"
MODEL="${MODEL:-gpt-4.1-mini}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4.1-mini}"
BASE_URL="${BASE_URL:-https://api.openai.com/v1}"
API_KEY_ENV="${API_KEY_ENV:-OPENAI_API_KEY}"
TEXT_MODEL="${TEXT_MODEL:-BAAI/bge-base-en-v1.5}"
CAPACITY="${CAPACITY:-620}"
PROMOTED_CHECKS="${PROMOTED_CHECKS:-C1.1,C1.2,C1.3,C1.4,C1.6}"
ALPHA_SYS="${ALPHA_SYS:-0.01,0.03,0.05,0.10}"
HG_ALPHA_SYS="${HG_ALPHA_SYS:-0.05}"
CALIB_SOURCE_FRAC="${CALIB_SOURCE_FRAC:-0.5}"

# Cost/coverage knobs.  Defaults are the paper-facing full queue, but every
# high-cost branch can be disabled from the nohup command line if needed.
RUN_EXT_LLM="${RUN_EXT_LLM:-1}"
RUN_API_STAGES="${RUN_API_STAGES:-1}"
INJ_GENERATE="${INJ_GENERATE:-1}"
INJ_RUN_ASR="${INJ_RUN_ASR:-1}"
INCLUDE_PAIRWISE="${INCLUDE_PAIRWISE:-0}"
CAPACITIES="${CAPACITIES:-620 800 1000 1240 1983 4000}"
SCALES="${SCALES:-1000 10000 100000}"
SCALE_LIMIT="${SCALE_LIMIT:-500}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
START_STAGE="${START_STAGE:-00}"

export DATA_DIR MODEL JUDGE_MODEL BASE_URL API_KEY_ENV TEXT_MODEL CAPACITY PROMOTED_CHECKS
export ALPHA_SYS CALIB_SOURCE_FRAC
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "$QUEUE_ROOT"

timestamp() {
  date -u +%Y-%m-%dT%H:%M:%SZ
}

json_escape() {
  python -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$1"
}

emit_status() {
  local stage_id="$1"
  local name="$2"
  local status="$3"
  local code="${4:-0}"
  local ts
  ts="$(timestamp)"
  printf '{"ts":"%s","run_id":"%s","stage_id":"%s","name":%s,"status":"%s","exit_code":%s}\n' \
    "$ts" "$RUN_ID" "$stage_id" "$(json_escape "$name")" "$status" "$code" \
    >> "$STATUS_JSONL"
}

need_api_key() {
  local key_name="${API_KEY_ENV:-OPENAI_API_KEY}"
  if [ -z "${!key_name:-}" ]; then
    echo "ERROR: $key_name is not set, but the queue includes GPT-4.1-mini stages." >&2
    return 1
  fi
}

run_stage() {
  local stage_id="$1"
  local name="$2"
  shift 2
  local stage_num="${stage_id%%_*}"
  if [ "$((10#$stage_num))" -lt "$((10#$START_STAGE))" ]; then
    echo "[$(timestamp)] SKIP  $stage_id $name because START_STAGE=$START_STAGE"
    emit_status "$stage_id" "$name" "skipped_before_start_stage" 0
    return 0
  fi
  local log="$QUEUE_ROOT/${stage_id}.log"
  echo "[$(timestamp)] START $stage_id $name"
  echo "[$(timestamp)] command: $*" > "$log"
  emit_status "$stage_id" "$name" "started" 0
  "$@" >> "$log" 2>&1
  local code=$?
  if [ "$code" -eq 0 ]; then
    echo "[$(timestamp)] DONE  $stage_id $name"
    emit_status "$stage_id" "$name" "completed" "$code"
    return 0
  fi
  echo "[$(timestamp)] FAIL  $stage_id $name exit=$code"
  emit_status "$stage_id" "$name" "failed" "$code"
  if [ "$CONTINUE_ON_ERROR" = "1" ] || [ "$CONTINUE_ON_ERROR" = "true" ]; then
    return 0
  fi
  return "$code"
}

write_manifest() {
  cat > "$QUEUE_ROOT/manifest.md" <<EOF
# VLDB Sequential Experiment Queue

- Run ID: $RUN_ID
- Started: $(timestamp)
- Data: $DATA_DIR
- Model: $MODEL
- Text encoder: $TEXT_MODEL
- Capacity: $CAPACITY
- Promoted checks: $PROMOTED_CHECKS
- Alpha budgets: $ALPHA_SYS
- Hard-gate alpha budget: $HG_ALPHA_SYS
- Continue on error: $CONTINUE_ON_ERROR
- Run API stages: $RUN_API_STAGES
- Run LLM extractor: $RUN_EXT_LLM
- Start stage: $START_STAGE

## Overall Goals

1. Establish the budget-driven calibration story: user \`alpha_sys\` -> derived threshold -> held-out error.
2. Separate oracle cache-decision quality from end-to-end generated-answer stream behavior.
3. Run fair matched baselines under the same encoder/capacity/validation split.
4. Cover reviewer-requested sensitivity: domain shift, larger capacities, alternative extractors, LLM-based injection, and cache-entry scale.
5. Preserve sequential execution: one stage must finish before the next starts.

## Stage Order

| Stage | Experiment | Target output |
|---|---|---|
| 00 | data validation | \`cache/crag_repeat_v2/validation_report.md\` |
| 01 | alternative extractor cache artifacts | \`cache/crag_repeat_v2/decomp/*.jsonl\` |
| 02 | budget calibration | \`results/vldb_ablation/budget_calibration/summary.json\` |
| 03 | hard-gate sweep/calibration | \`results/vldb_ablation/hard_gate_sweep/summary.json\` |
| 04 | matched baselines | \`results/vldb_ablation/matched_baselines/*/summary.json\` |
| 05 | LLM-based injection | \`results/vldb_ablation/inj1_full_gpt/*/summary.json\` |
| 06 | Track A/B split | \`results/vldb_ablation/tracks/*\` |
| 07 | larger capacity sensitivity | \`results/vldb_ablation/cap2_full_gpt/*/summary.json\` |
| 08 | domain shift | \`results/vldb_ablation/domain_shift_full_gpt/*/summary.json\` |
| 09 | scale stress | \`results/vldb_ablation/scale_lookup/*/summary.json\` |

When \`RUN_API_STAGES=0\`, GPT-dependent evaluation cells are skipped, but the
queue still runs Track A plus CAP2/DS1 build-only preparation before SCALE1.
Stage 01 should usually run with \`RUN_EXT_LLM=0\` in this mode.

Logs and status are under \`$QUEUE_ROOT\`.
EOF
}

main() {
  write_manifest
  echo "[$(timestamp)] VLDB sequential queue run_id=$RUN_ID"
  echo "[$(timestamp)] manifest=$QUEUE_ROOT/manifest.md"
  if [ "$RUN_API_STAGES" = "1" ] || [ "$RUN_API_STAGES" = "true" ] || \
     [ "$RUN_EXT_LLM" = "1" ] || [ "$RUN_EXT_LLM" = "true" ]; then
    need_api_key || exit 2
  fi

  run_stage "00_validate_data" "Validate CRAG Repeat v2 data" \
    python -m scripts.validate_vldb_data \
      --data-dir "$DATA_DIR" \
      --out "$DATA_DIR/validation_report.md" || exit $?

  run_stage "01_ext1_extractors" "Alternative extractor cache artifacts" \
    env RUN_LLM="$RUN_EXT_LLM" \
      BACKEND=openai_compat MODEL="$MODEL" BASE_URL="$BASE_URL" API_KEY_ENV="$API_KEY_ENV" \
      bash scripts/run_vldb_ext1_cache.sh || exit $?

  run_stage "02_budget_calibration" "Budget-driven threshold calibration" \
    env OUT_ROOT=results/vldb_ablation/budget_calibration \
      LOG_DIR=logs/vldb_ablation/budget_calibration \
      SOURCE_SPLIT=by-src-qid \
      bash scripts/run_vldb_budget_calibration.sh || exit $?

  run_stage "03_hard_gate_sweep" "Hard-gate validation selection and sensitivity" \
    env OUT_DIR=results/vldb_ablation/hard_gate_sweep \
      LOG_DIR=logs/vldb_ablation/hard_gate_sweep \
      SOURCE_SPLIT=by-src-qid \
      ALPHA_SYS="$HG_ALPHA_SYS" \
      bash scripts/run_vldb_hard_gate_sweep.sh || exit $?

  run_stage "04_matched_baselines" "Matched offline baselines under BGE/ALBERT" \
    env OUT_ROOT=results/vldb_ablation/matched_baselines \
      LOG_DIR=logs/vldb_ablation/matched_baselines \
      SOURCE_SPLIT=by-src-qid \
      bash scripts/run_vldb_matched_baselines.sh || exit $?

  if [ "$RUN_API_STAGES" = "1" ] || [ "$RUN_API_STAGES" = "true" ]; then
    run_stage "05_inj1_llm_injection" "GPT-4.1-mini warmup injection variants" \
      env GENERATE="$INJ_GENERATE" RUN_ASR="$INJ_RUN_ASR" \
        OUT_ROOT=results/vldb_ablation/inj1_full_gpt \
        LOG_DIR=logs/vldb_ablation/inj1_full_gpt \
        bash scripts/run_vldb_inj1_ablation.sh || exit $?

    run_stage "06_tracks" "Track A oracle decision and Track B stream write-back" \
      env OUT_ROOT=results/vldb_ablation/tracks \
        LOG_DIR=logs/vldb_ablation/tracks \
        bash scripts/run_vldb_tracks.sh || exit $?

    run_stage "07_cap2" "Larger cache capacity sensitivity" \
      env CAPACITIES="$CAPACITIES" \
        OUT_ROOT=results/vldb_ablation/cap2_full_gpt \
        LOG_DIR=logs/vldb_ablation/cap2_full_gpt \
        bash scripts/run_vldb_cap2_ablation.sh || exit $?

    run_stage "08_domain_shift" "Domain-shift sensitivity" \
      env INCLUDE_PAIRWISE="$INCLUDE_PAIRWISE" \
        OUT_ROOT=results/vldb_ablation/domain_shift_full_gpt \
        LOG_DIR=logs/vldb_ablation/domain_shift_full_gpt \
        bash scripts/run_vldb_domain_shift.sh || exit $?
  else
    echo "[$(timestamp)] SKIP  05 INJ1 GPT/API stage because RUN_API_STAGES=$RUN_API_STAGES"
    emit_status "05_inj1_llm_injection" "GPT-4.1-mini warmup injection variants" "skipped_api_disabled" 0

    run_stage "06_trackA_oracle_only" "Track A oracle cache-decision evaluation" \
      env RUN_TRACK_B=0 \
        OUT_ROOT=results/vldb_ablation/tracks \
        LOG_DIR=logs/vldb_ablation/tracks \
        bash scripts/run_vldb_tracks.sh || exit $?

    run_stage "07_cap2_build_only" "Larger cache capacity state preparation" \
      env BUILD_ONLY=1 CAPACITIES="$CAPACITIES" \
        OUT_ROOT=results/vldb_ablation/cap2_full_gpt \
        LOG_DIR=logs/vldb_ablation/cap2_full_gpt \
        bash scripts/run_vldb_cap2_ablation.sh || exit $?

    run_stage "08_domain_shift_build_only" "Domain-shift state preparation" \
      env BUILD_ONLY=1 INCLUDE_PAIRWISE="$INCLUDE_PAIRWISE" \
        OUT_ROOT=results/vldb_ablation/domain_shift_full_gpt \
        LOG_DIR=logs/vldb_ablation/domain_shift_full_gpt \
        bash scripts/run_vldb_domain_shift.sh || exit $?
  fi

  run_stage "09_scale" "Synthetic cache-entry scale stress" \
    env SCALES="$SCALES" LIMIT="$SCALE_LIMIT" \
      OUT_ROOT=results/vldb_ablation/scale_lookup \
      LOG_DIR=logs/vldb_ablation/scale_lookup \
      bash scripts/run_vldb_scale_ablation.sh || exit $?

  echo "[$(timestamp)] VLDB sequential queue completed"
  emit_status "queue" "VLDB sequential queue" "completed" 0
}

main "$@" 2>&1 | tee -a "$DRIVER_LOG"
