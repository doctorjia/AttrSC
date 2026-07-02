# v6-v2 Subagent 调度 + 后台化 Design

> **Spec date:** 2026-06-08
> **Status:** approved
> **Supersedes/adds to:** [2026-06-08-v6v2-data-gen-attr-constrained-design.md](2026-06-08-v6v2-data-gen-attr-constrained-design.md) — adds execution-mode section only

## 背景

[`docs/superpowers/plans/2026-06-08-v6v2-data-gen-attr-constrained.md`](../plans/2026-06-08-v6v2-data-gen-attr-constrained.md) 写了 10 个 task,产物 spec 跟代码路径已定。但 user 问了一个调度问题: **subagent 方式下,90 min 的 full run (Task 10) 还能后台跑吗?** 不会阻塞 subagent 本身 / main session 吗?

确认两个独立维度的选择:

| 维度 | 选项 | 选择 |
|---|---|---|
| Subagent 调度模型 | A1: 主 agent 顺序 dispatch(同 session) / A2: 每 task fresh subagent + 两阶段 review | **A1** |
| 长任务后台化机制 | B1: `Bash(run_in_background=True)` + `TaskOutput` 监控 / B2: subagent 同步 `sleep + tail` 阻塞 90 min / B3: subagent 只产 plan command,主 agent 启 nohup | **B1** |

## 目标

不改 plan 骨架;只把 Task 10 从 inline `nohup &` 改为 harness 机制化的 `Bash(run_in_background=True)` 启动 + `TaskOutput` 监控。

## 调度方案

### Subagent 模型 — A1

- **主 session 顺序 dispatch**: 同一 session 内,Task 1-9 顺序跑,主 agent 自己 commit。
- **不复用 plan 自带的 "Subagent-Driven" 标题**: user 已选 A1(顺序自跑),plan header 不变,只是去掉了 subagent 推荐的"two-stage review"路径。
- **Token 友好**: 不用每 task 开 fresh subagent,只在 Task 10 用一个 subagent 跑 90 min 阶段(见下)。

### 长任务后台化 — B1

Task 10 (3400 LLM call, 90 min) 是 subagent 内部一个 `run_in_background` 的 Bash 任务:

1. Subagent 调用 `Bash(command="nohup bash scripts/run_v6v2_pipeline.sh > logs/v6v2_pipeline.log 2>&1", run_in_background=True)` — **立即返回** task_id
2. Subagent 调 `TaskOutput(task_id, block=True, timeout=...)` 同步 tail log,主 session 此时可并行其他事(Code review / 文档)
3. 90 min 后 `TaskOutput` 显示 process exit
4. Subagent 收尾: 验证 summary.json + commit data

**为什么选 B1 而非 B2 同步 sleep**:
- B1 的 Bash 本身在 harness 进程层 background,subagent 调 `TaskOutput` block 是**主动 poll 流**,不是 sleep 占着 context
- B1 失败恢复好: 如果中途 main session 中断,后台 Bash 任务在 OS 层依然跑着
- B1 不烧 subagent token 时间 — `TaskOutput block` 等价于 tail -f,不消耗思考

**为什么选 B1 而非 B3 (subagent 只产 plan)**:
- B3 把 launch 权交给主 agent,需要主 agent 再读 plan 文件 → 间接
- B1 是 harness 原生机制,简单

## Task 10 diff vs v1 plan

替换原 plan 的 Task 10 (Step 1-6):

```markdown
### Task 10: Full 200-warmup run (Stage 2+3)

**Files:** no code changes
**Output:** cache/crag_balanced_v2/ (full data)

- [ ] **Step 1: Launch full run via Bash(run_in_background=True)**

Subagent 调用:
  Bash(
    command="nohup bash scripts/run_v6v2_pipeline.sh > logs/v6v2_pipeline.log 2>&1",
    run_in_background=True,
    description="Run full 200-warmup pipeline in background",
  )
Returns a task_id immediately. 后续步骤都基于这个 task_id。

- [ ] **Step 2: 5 min 进度 check**

  TaskOutput(task_id=<Step 1 拿到的>, block=True, timeout=300s)
  Bash:
    tail -5 logs/v6_v2_main/stage23.log
    wc -l cache/crag_balanced_v2/warmup/calibration_paras.jsonl
    ps aux | grep gen_v6v2 | grep -v grep | head -1
  Expected: paraphrase mode producing items, file growing, process alive.

- [ ] **Step 3: 等待 paraphrase warmup 完**

  Bash:
    while ! [[ $(wc -l < cache/crag_balanced_v2/warmup/calibration_paras.jsonl) -ge 1500 ]]; do
      sleep 120
    done
  Expected: ≥ 1500 (2000 目标减去 inevitabel reject)。

- [ ] **Step 4: 等待 pipeline 全完**

  TaskOutput(task_id, block=True) 等到 process exit (无 timeout)。
  Expected: 5 mode 全跑完, summary.json 非零。

- [ ] **Step 5: 验证 summary vs spec targets**

  Bash:
    python -c "<v1 plan 里的验证脚本>"
  Expected: 每 mode ≥ 80% target, attribute_satisfaction_rate ≥ 0.85。

- [ ] **Step 6: 最终 commit**

  Bash:
    git add cache/crag_balanced_v2/
    git commit -m "data: v6-v2 full generation result (200 warmup, 3400 calls)

    Summary: 200 warmup × (10 para + 2 hn) + 200 src × (2 para + 2 hn + 1
    novel) = 3400 LLM calls. See cache/crag_balanced_v2/summary.json for
    yields and attribute_satisfaction_rate per mode.

    Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

## 不变

- 全部 10 task 的代码 / 产物 / 测试 跟 v1 plan 一致
- 90 min 时长不变(3400 calls × ~1.5s/call + verify)
- nohup 在 OS 层、run_in_background 在 harness 层,两者并存(nohup 让进程在 main session 断时仍能跑)

## 风险

- **Harness 行为依赖**: `Bash(run_in_background=True)` 必须真的返回 task_id(已知行为,但 5.1.x 后有可能改)。如果失效,fallback B3 (subagent 只产 plan,主 agent 启 nohup)。
- **TaskOutput 频繁 tail**: 每 2 min tail 一次,90 min ~45 次 tail,token 消耗 < 5k,可忽略。
- **90 min 中途 API 错误**: pipeline 内已 retry 3 次 + audit;不是新风险。

## 不实现(YAGNI)

- ❌ 每 mode 拆 5 subagent fire-and-forget — token ×2-3,粒度细但不值
- ❌ 用 ScheduleWakeup 跨 turn 唤醒 — TaskOutput 同步 tail 更直接
- ❌ 两阶段 review(plan v1 header 提到的 subagent-driven 推荐) — 跟 A1 选型冲突,弃

## 实施步骤

1. 修改 `docs/superpowers/plans/2026-06-08-v6v2-data-gen-attr-constrained.md` 的 Task 10 (替换 Step 1-6 为上面版本)
2. 修改 plan header 备注(去掉 "Subagent-Driven (recommended)" 措辞,改为 "A1 — main agent sequential self-execute")
3. 提交 spec + plan 修改
4. 用 `superpowers:executing-plans` skill 执行 plan
