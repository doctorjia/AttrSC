#!/usr/bin/env bash
# Run only the GPT/API-gated VLDB stages:
#   05 INJ1 -> 06 Track A/B -> 07 CAP2 -> 08 DS1
#
# This runner intentionally does not run SCALE1, so it can be launched while an
# existing offline scale job is finishing without creating duplicate 100k builds.
set -u -o pipefail

cd "$(dirname "$0")/.."

RUN_ID="${RUN_ID:-api_05_08_$(date -u +%Y%m%dT%H%M%SZ)}"
QUEUE_ROOT="${QUEUE_ROOT:-logs/vldb_ablation/api_stages_05_08/$RUN_ID}"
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
CAPACITIES="${CAPACITIES:-620 800 1000 1240 1983 4000}"
INCLUDE_PAIRWISE="${INCLUDE_PAIRWISE:-0}"
INJ_GENERATE="${INJ_GENERATE:-1}"
INJ_RUN_ASR="${INJ_RUN_ASR:-1}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"

export DATA_DIR MODEL JUDGE_MODEL BASE_URL API_KEY_ENV TEXT_MODEL CAPACITY PROMOTED_CHECKS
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
  printf '{"ts":"%s","run_id":"%s","stage_id":"%s","name":%s,"status":"%s","exit_code":%s}\n' \
    "$(timestamp)" "$RUN_ID" "$stage_id" "$(json_escape "$name")" "$status" "$code" \
    >> "$STATUS_JSONL"
}

need_api_key() {
  local key_name="${API_KEY_ENV:-OPENAI_API_KEY}"
  if [ -z "${!key_name:-}" ]; then
    echo "ERROR: $key_name is not set." >&2
    return 1
  fi
}

run_stage() {
  local stage_id="$1"
  local name="$2"
  shift 2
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

main() {
  need_api_key || exit 2
  cat > "$QUEUE_ROOT/manifest.md" <<EOF
# VLDB API Stages 05-08

- Run ID: $RUN_ID
- Started: $(timestamp)
- Data: $DATA_DIR
- Model: $MODEL
- Judge model: $JUDGE_MODEL
- Text encoder: $TEXT_MODEL
- Capacity: $CAPACITY
- CAP2 capacities: $CAPACITIES
- Promoted checks: $PROMOTED_CHECKS

This runner covers INJ1, Track A/B, CAP2 GPT evaluation, and DS1 GPT
evaluation. It intentionally skips SCALE1.
EOF

  run_stage "05_inj1_llm_injection" "GPT-4.1-mini warmup injection variants" \
    env GENERATE="$INJ_GENERATE" RUN_ASR="$INJ_RUN_ASR" \
      OUT_ROOT=results/vldb_ablation/inj1_full_gpt \
      LOG_DIR=logs/vldb_ablation/inj1_full_gpt \
      bash scripts/run_vldb_inj1_ablation.sh || exit $?

  run_stage "06_tracks" "Track A oracle decision and Track B stream write-back" \
    env RUN_TRACK_A=1 RUN_TRACK_B=1 \
      OUT_ROOT=results/vldb_ablation/tracks \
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

  python -m scripts.audit_vldb_queue_status \
    > "$QUEUE_ROOT/final_audit.log" 2>&1 || true
  echo "[$(timestamp)] VLDB API stages 05-08 completed"
  emit_status "api_05_08" "VLDB API stages 05-08" "completed" 0
}

main "$@" 2>&1 | tee -a "$DRIVER_LOG"
