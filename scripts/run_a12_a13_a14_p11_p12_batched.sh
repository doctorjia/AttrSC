#!/usr/bin/env bash
# 分批运行 A12/A13/A14/P11/P12，每批最多 BATCH_SIZE 个并发。
# 用轮询方式等待每批完成（summary.json 出现），再启动下一批。
set -euo pipefail

CRAG_DIR="cache/crag_balanced"
DB="cache/crag_enriched_local.pkl"
LOG_DIR="logs"
BATCH_SIZE=${1:-1}
POLL_INTERVAL=30   # 每隔 30 秒检查一次是否完成
mkdir -p "$LOG_DIR"

VARIANTS=(
  "A12 adaptive_v5     A12_adaptive_v5"
  "A12 static          A12_static"
  "A12 adaptive-legacy A12_legacy"
  "A13 full            A13_full"
  "A13 no-alpha        A13_no_alpha"
  "A13 no-beta         A13_no_beta"
  "A13 no-both         A13_no_both"
  "A14 full            A14_full"
  "A14 no-struct       A14_no_struct"
  "A14 no-incompat     A14_no_incompat"
  "P11 0.00            P11_a000"
  "P11 0.03            P11_a003"
  "P11 0.05            P11_a005"
  "P11 0.07            P11_a007"
  "P11 0.10            P11_a010"
  "P11 0.15            P11_a015"
  "P12 0.00            P12_b000"
  "P12 0.03            P12_b003"
  "P12 0.05            P12_b005"
  "P12 0.07            P12_b007"
  "P12 0.10            P12_b010"
  "P12 0.15            P12_b015"
)

# 把所有未完成的 variant 收集成队列
queue=()
for entry in "${VARIANTS[@]}"; do
  read -r ablation variant tag <<< "$entry"
  if [ -f "results/ablation_${tag}/summary.json" ]; then
    echo "[SKIP] ${tag} (already done)"
  else
    queue+=("$entry")
  fi
done

echo "待运行: ${#queue[@]} 个 variant，每批 ${BATCH_SIZE} 个"

i=0
total=${#queue[@]}

while [ $i -lt $total ]; do
  # 启动这一批
  batch_tags=()
  batch_end=$((i + BATCH_SIZE))
  [ $batch_end -gt $total ] && batch_end=$total

  for (( j=i; j<batch_end; j++ )); do
    read -r ablation variant tag <<< "${queue[$j]}"
    out_dir="results/ablation_${tag}"
    echo "[LAUNCH] ${ablation} ${variant} → ${out_dir}"
    nohup python -m experiments.exp_crag_ablations \
      --ablation "${ablation}" --variant "${variant}" \
      --out "${out_dir}" \
      --crag-dir "${CRAG_DIR}" --db-cache "${DB}" \
      > "${LOG_DIR}/ablation_${tag}.log" 2>&1 &
    batch_tags+=("$tag")
  done

  echo "[BATCH $((i/BATCH_SIZE + 1))] 启动: ${batch_tags[*]}"

  # 轮询等待这批全部完成
  while true; do
    done_count=0
    for tag in "${batch_tags[@]}"; do
      [ -f "results/ablation_${tag}/summary.json" ] && done_count=$((done_count+1))
    done
    echo "[POLL $(date '+%H:%M:%S')] 这批完成 ${done_count}/${#batch_tags[@]}"
    [ $done_count -eq ${#batch_tags[@]} ] && break
    sleep $POLL_INTERVAL
  done

  echo "[BATCH $((i/BATCH_SIZE + 1))] 全部完成，继续下一批"
  i=$batch_end
done

done_total=$(ls results/ablation_*/summary.json 2>/dev/null | wc -l)
echo "=== 全部完成: ${done_total}/${total} ==="
