# AnswerReuse-Arena paper v1：八方法 runner、有效性指标与校准选点

协议更新（2026-11-06，香港时间）：现行 [实验计划](experiment-plan-linux.md) 已将人审全部改为 [Codex Terra AI 审核](attrsc-lmarena-codex-terra-ai-audit-v2.md)。本文描述 paper-v1 实现及历史验收；人审流程和来源字段须由后续工程适配为显式 `ai_terra`，A/B/C 执行器与新协议 acceptance 尚未因文档修订而完成。旧配置、源码归档和收据保留身份。

本次完成实验计划中后两项 P0 的实现：七个 baseline 加 AttrSC 的统一回放、独立有效性评价接口、完整账本与恢复，以及 calibration-only 选点。入口为 `scripts/run_attrsc_lmarena_paper.py`，配置为 `configs/attrsc_lmarena_paper_runtime_v1.json`；它读取已经验证的 `results/attrsc_lmarena_paper_v1/data/`。原有冻结数据配置、streaming v2 和暂停控制文件保持各自身份。

开发验收使用合成外部服务、真实本地缓存实现及独立 MVR 环境的原生测试。它不产生正式的风险、质量或收益结论。校准 pilot、人审概率抽样设计、在线模型计费 pilot 和最终 M2 acceptance 是正式校准的进入条件；不能把 synthetic 费用或标签当作正式测量。执行收据位于 `analysis/attrsc_lmarena_paper_v1/p0_runtime_receipt.json`。

## 八方法接口

| 方法 | paper-v1 行为与保留的身份 |
| --- | --- |
| GPTCache | local single-vector，稳定选择第一个最高分候选，MISS 写入 |
| Filtered GPTCache | 与 AttrSC 共用 extractor、typed-compatible gate、候选范围、分数、tie-break 和写入规则 |
| GenCache | 历史 exemplar 建 guard/program；HIT 返回并保存实际程序输出，附程序源码、hash、bootstrap 身份和 exemplar keys |
| Cortex | 当前公开请求与历史 QA 的付费 verifier；严格 YES/NO，最多两次重试；unresolved 走 MISS |
| Krites | 前 512 个请求也计分、计费；真实 MISS 构建 static，之后写 dynamic；灰区 promotion 只影响后续请求 |
| vCache | 原生 Bayesian gate；m 是真实观察数，另有两个 anchors；m=0 仍走 Bayesian；候选 MISS 后才计算反馈 |
| MVR-Cache-online | 原生 BGE、多向量、从零训练、同步 model/index 发布；保留 actor、calibrator、optimizer、replay 和索引恢复 |
| AttrSC | typed-compatible hard gate 加固定 cosine；共享纯只读 selector，不使用 closed-form tau |

策略只收到 `query_id/query/context_json/temporal_reference/application_scope` 和当前位置。共享七方法的向量由 evaluator 逐个暴露；策略能保留已见查询，无法枚举私有未来向量表。GenCache 对已获得答案的额外 encoding 经独立计量 backend 完成。MVR 的 BGE 表示仍是明确例外。

运行顺序为 `decide -> committed HIT/MISS -> MISS replay -> authorized feedback -> update -> durable event/checkpoint`。本 runner 不接受离线 scorer 或有效性回调。普通 HIT 的 update 没有 reference、人工标签或离线 verdict；vCache/MVR 主轨反馈固定为 MISS 后的 answer cosine ≥ .8。独立 V/I/U 在导出的实际答案任务上离线计算。

在线 verifier 与构建 prompt 可以读取当前 context、时间和范围。query embedding、属性提取及程序参数仍使用 query 本身；context-aware matching 不隐式加入主配置。Cortex/Krites 的格式异常、有限重试、未决与跳过 promotion 都留档。在线/离线 context overflow 使用本地 tokenizer 检查，不静默截断；跳过的调用不伪造收费，已发生的失败尝试保留 receipts。GenCache 程序错误/超时沿用 wrapper 的 MISS 退路，已经发生的构建费用继续保留。

项目核心 `AttrSCPipeline.run()` 的 MISS 也已按 AGENTS.md 改为仅发送原始 query；纸面主回放始终使用共享 source-answer replay。

## 审计与恢复

每个目录保存 `run_manifest.json`、`trace.jsonl`、实际文本 `answers.parquet`、`usage.jsonl`、`resources.jsonl`、`result.json` 以及 JSON/数值数组 checkpoint。不使用 pickle。manifest 绑定数据、split、实际顺序 hash、参数、训练配置、表示、注册及实现身份；修改实现或参数后不能接着运行同一个目录。

事件保留目标上下文、实际文本/hash、served/reference task ID、候选和分数、gate 原因、程序与来源、决策前逻辑状态 hash、反馈、更新和成本。状态 hash 排除不影响本协议选择的 wall-clock entry metadata，对 NumPy scalar 类型做一致化。完整状态按边界保存，完成后仍保留 checkpoint；`readonly_lookup` 可在同一快照上比较 none/compatible/strict，而不 touch entry 或累加计数。E5 全量快照诊断的正式运行属于下一阶段。

调用 journal 先写 start，再保存 receipt/end；回滚事件不会删除实际调用费用。未知 receipt、破碎 journal 尾部、无法测量的硬中断不能变成零费用。恢复保留失败 update 和回滚尾部的资源账本。已知重试 token 按实际请求位置归属；未知费用的运行保持不可排名。完成状态在实际答案和资源文件发布后才保存。

`lookup_seconds` 使用冻结向量输入，包含本次 extractor/cache/verifier 工作；它不代表一次 live Qwen query encoding 的完整部署延迟。原向量计算时间没有测量收据，不能声称为零。服务 RSS 和未测量峰值保存为 null；完整服务观测、隔离延迟窗口和磁盘增长预算在 calibration 工程 pilot 中完成。状态 hash 与日志额外开销也需纳入 pilot 预算。

## 指标与审计校正

实现 `H/HR`、`W/R_hit`、`WRP/VHR`、`Q/Q0`、配对 `quality_delta`、`S_valid/S_gross/S_cons`。三条顺序先合并可加总分子和 N/H/B，再计算比率；no-cache 分母为三次单遍 B，不随方法数增加。完整输入、context 和 source output 的 b_i 直接读取冻结基线，不恢复旧 token cap。

人审使用差值校正 `sum(t_judge) + sum((t_human-t_judge)/pi)`。任务去重仅减少判定次数，事件 exposure、N/H/B 和各次顺序不去重。输出同时保存 model totals、audit residual totals、corrected totals 和越界诊断；不裁剪到有利范围。当前实现将需要复核的越界估计标为 INCOMPLETE，不用于冻结或排名。

保守处理将 unresolved HIT 视为无效，token credit 取不利赋值。Q−Q0 对同一 task 恒为零；不同答案分别按 served 不利/reference 有利赋值。尚未判定的 NOT_SCORED 不等于 unresolved，缺失判定保持 INCOMPLETE。负 S_valid 保留。

概率人审文件的基本结构为：

```json
{
  "design_id": "registered-calibration-audit-design",
  "sample_kind": "probability",
  "complete": true,
  "frame": {
    "task-id": {"pi": 0.25, "stratum": "registered-stratum"}
  },
  "sample": {"task-id": "valid"},
  "replicate_design": "registered-joint-source-and-strata-replicates",
  "replicates": [
    {"group_counts": {"source-group-id": 1}, "audit_weights": {"task-id": 1.0}}
  ]
}
```

frame 必须包含所有待估计任务，pi 是去重后的**真实联合纳入概率**，不是抽样前某个重复事件的概率；所有目标任务 pi>0。sample 可以保存有 `verdict` 的完整人工记录。complete 表示注册审计方案已完成，不表示全量人审。挑战样本不能进入这个总体估计。人工来源需另外保留两位盲审者、仲裁和证据身份；这个 schema 不替代人工流程。

默认 2,000 次 source-group paired bootstrap，在各方法和顺序间使用相同来源组抽样。全量人审可直接做来源组 bootstrap；部分审计必须提供事先注册、同时尊重 source clustering、strata 和纳入概率的联合 replicate weights。每份 group_counts 总和等于组数，audit_weights 是对基础 `1/pi` 的乘数。缺少联合设计时输出 `MISSING_JOINT_AUDIT_REPLICATES`，不会用普通 cluster bootstrap 冒充完整人审不确定性。该接口接收抽样设计生成的权重，不自行替研究者杜撰设计。未决敏感性范围与 95% 区间分别保存。

## 注册、校准和冻结

八方法各 12 候选、三校准顺序，共注册 288 条校准轨迹；每方法上限 20 且搜索机会相同。默认网格与计划 §6.1 一致。register 保存完整参数、实际 order 身份、数据及实现 hash，不启动模型调用。登记文件和 operating points 均拒绝覆盖。

```bash
python scripts/run_attrsc_lmarena_paper.py register \
  --output results/attrsc_lmarena_paper_v1/runtime_p0/registration.json

python scripts/run_attrsc_lmarena_paper.py run \
  --registration results/attrsc_lmarena_paper_v1/runtime_p0/registration.json \
  --method gptcache --config-id CONFIG_ID_FROM_REGISTRATION \
  --split calibration --seed 142 --purpose pilot --stop-after 100 \
  --output results/attrsc_lmarena_paper_v1/pilots/gptcache_seed142
```

工程 pilot 只能使用 calibration，不进入正式选点。正式 run 另需 `--purpose formal --acceptance PATH`：acceptance 绑定 registration/implementation，逐方法记录 semantics、billing、recovery 的通过及有 hash 的证据文件；MVR 另需 cuda、training、reindex。真实服务须通过 frozen model digest 检查；有 LLM 的方法使用冻结本地 Qwen tokenizer，NER 缺失时 AttrSC/Filtered 立即失败。独立 MVR 环境使用自己的 Python 执行同一入口。

回放后依次使用 `export-tasks`、`judge`、`analyze`、`select`；各子命令 `--help` 显示必要路径。judge 读取盲化的唯一任务，使用主/第二模型及其本地 tokenizer；输出保留 rationale、evidence、有限重试与独立费用。analyze 校验实际 trace、冻结请求/基线和 physical billing，仅合并同一配置的三条正式顺序。无独立审计的 model-only 结果可检查链路，但保持 INCOMPLETE。

select 仅接受与注册相符的 calibration analyses，按保守点估计筛选 H>0、R_hit≤ε、Q−Q0≥−.01，最大化 pooled S_valid；并列取更低 R_hit，再按配置 ID。三个 ε 分别为 .01/.02/.05。无需把置信上界当作风险资格条件。每个方法完整注册网格都完成必要评价后，才允许冻结胜者或宣布无解；缺运行/费用/审计仍是 INCOMPLETE。

`frozen_operating_points.json` 保存 24 个位置、选中参数、校准结果与版本/hash，不保存缓存或任务学习状态。test 必须指定这份文件和 ε，不能替换其配置；每个测试顺序新建空状态。测试失败不会触发重新选阈值。

`export-table` 保留共同 no-cache 加 24 个 method-target 行，并导出 22 行共享 Qwen 视图、方法身份及包含 CI/未决范围/逐顺序结果的 JSON。TEST_PASS 才参与每个 ε 的点估计排序；TEST_FAIL 附风险/质量原因。ZERO_HIT、NO_CALIBRATION_FEASIBLE_POINT、INCOMPLETE 保留，未运行单元为 NA。共同 Q0 不一致时拒绝生成混用基准的主表。

## 验收边界

测试覆盖八方法上下文与恢复、Filtered/AttrSC 等价、纯只读 gate/tie、GenCache 实际程序输出、严格在线 verdict 与重试收费、未知 usage、独立 judge 重试/overflow、概率校正与未决、三档 ε、负收益、零 HIT、未完成网格、test 输入拒绝和 trace 篡改。

MVR 的合成后端测试与 opt-in 原生 GPU 测试分别执行。原生 paper-v1 验收使用合成 QA，完成实际 BGE encoding、两次 actor/calibrator 更新和同步 reindex，比较完整与恢复轨迹；它不等于正式 workload 的吞吐或 answer-cosine 服务 pilot。当前交付不填写正式指标，也不自动把开发测试收据标为八方法的正式 M2 acceptance。

本轮基础回归为 176 passed；默认跳过的 8 项原生测试在独立环境全部通过（既有 7 项，加新增 paper-v1 1 项）。基础回归与新增原生测试的 JUnit 文件保存在 `results/attrsc_lmarena_paper_v1/runtime_p0/`。真实冻结数据已再次全量验证；GPTCache/Filtered/AttrSC 分别完成 calibration seed 142 的前两条接线 smoke，均保存 cursor=2 的干净断点，生成式调用为零。正式 calibration/test 均未启动。

运行环境身份另保存 Python、包版本与线程/设备设置。三顺序分析要求同一方法使用相同环境；冻结点保存所选 calibration 的 environment ID，test 和正式 M2 acceptance 都须匹配该身份。MVR 可以使用独立环境，其身份在自己的 calibration/test 间保持一致。
