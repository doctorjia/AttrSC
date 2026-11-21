# AnswerReuse-Arena 核心实验：恢复 GenCache 的八方法计划

2026-11-13 新增 [calibration 统一资源与步数预算](attrsc-calibration-resource-budget-20261113.md)：八方法共用资源配置，每次 NN 更新最多 128 步、每条轨迹累计最多 4,096 步，不新增小时限制。原 288 个候选 job、数据划分及 test 训练设置不变；新配置和实现须重新注册验收，旧注册与冻结源码保留，不启动实验。

2026-11-10 用户指令：“把GenCache添加进这个实验计划中。”本修订将 GenCache 纳入容量 1000 的主比较、校准、审核、选点和结果表。当前为七个 baseline + AttrSC，共 M=8：GPTCache、Filtered GPTCache、GenCache、Cortex、Krites、Reference vCache、MVR-Cache-online、AttrSC。no-cache 为共同参照，不计入 M；正式概率审核覆盖九个顶层答案来源。

本次仅更新计划，状态保持 `CONFIGURED_NOT_STARTED`。用户终止的无限容量实验及旧 GenCache worker 保持停止。八方法全部从空缓存重新校准；不继承旧 checkpoint、程序、阈值选点、正式结果或 M2 acceptance。

后续用户指令：“删除E8步骤，本实验不需要CRAG。”现已删除 E8 及 CRAG 的数据准备、归档复核、运行和结果表要求。E4 的 Arena 有向 pair 实验保留；E9 外部效度沿用原编号，独立 workload 不选 CRAG。交付改为九表一图，原 Table X 不再属于验收条件。八方法、容量 1000、淘汰策略及主实验轨迹数不变。

## GenCache 设置

| 项目 | 当前设置 |
| --- | --- |
| 变体 | GenCache-program/local，历史 exemplar 构建 guard/program，HIT 评分实际程序输出 |
| 缓存容量与淘汰 | 1000；原生 FIFO exemplar 淘汰规则 |
| 表示 | 共享 `qwen3-embedding:8b`，4096 维；query-only |
| 参考配置 | prompt_sim=.80、output_sim=.75、min_examples=4、validation_threshold=.5、max_reflections=3 |
| 校准网格 | prompt_sim∈{.75,.80,.85} × min_examples∈{1,2,4,8}，共 12 配置 |
| Codegen | `qwen3.5:9b`，最大输出 2048；共同在线解码设置 temperature=0、thinking=false、context=32768 |
| 写入与更新 | 仅使用历史及当前提交 MISS 后取得的答案；程序构建不得追溯改变本次 HIT/MISS |
| 失败与费用 | 程序错误/超时按冻结规则退回共同 MISS；codegen、validator、guard、反思、重试、程序执行及失败成本保留 |
| 小样本配置 | min_examples=1 单独标注 constant-bootstrap，不把其效果全部归因于程序合成 |
| RQ1 代理 | 无唯一 source-class 的程序输出，其 class proxy 为 NA；保留实际答案有效性评价及覆盖率 |

GenCache 使用与其他方法相同的校准/测试数据、顺序、风险目标与质量门槛。最终 operating point 只在 calibration 上选择，不能把参考配置直接当作达标配置。

## 更新后的工作量

| 任务/产物 | 八方法计划 |
| --- | --- |
| E0 no-cache | 34,030 个唯一测试请求，三个顺序共 102,090 个事件 |
| E1 校准 | 8 × 12 × 3 = 288 条；每方法 36 条，每条 8,542 请求，共 2,460,096 事件 |
| 校准选点 | 8 × 3 风险目标 = 24 个位置，允许明确无合格点 |
| E2 测试 | 最多 8 × 3 × 3 = 72 条，每条 34,030 请求，共最多 2,450,160 事件 |
| E3 SemCache 固定轨迹 | 8 × 3 = 24 条 |
| E4 历史 pair | 保持 3 组历史配置 |
| E5 属性快照诊断 | 保持 4 规则 × 3 组快照 |
| E6 属性完整流 | 保持最多 12 条 |
| E7 vCache 反馈消融 | 保持最多 12 条 |
| E9 外部效度 | 最多 2 workloads × 8 方法 × 3 顺序 = 48 条 |
| E1+E2+E3+E6+E7+E9 | 逻辑上限 456 条；按严格身份规则扣除复用或无合格选点 |
| Table IV | 八方法 + no-cache，九个顶层答案来源 |
| Table V | SemCache 八方法 + Arena 三历史配置，共 11 行 |
| Table VI / Figure 3 | no-cache + 24 个 method-target 行；最多 24 聚合点 / 72 逐顺序点 |
| Table VII | 最多 72 个 operating-point/order 账本组 |
| Table XI | E4 的 Arena pair 三配置结果；编号暂沿用原 PDF，最终按 LaTeX label 定位 |
| 结果表图 | 9 张结果表 + 1 张风险—节省图 |
| 共享 Qwen 视图 | 七方法，MVR 保留原生 BGE 表示例外 |

本次比七方法计划增加 GenCache 的 36 条校准轨迹（307,512 事件）、最多 9 条主测试轨迹（306,270 事件）、3 条 SemCache 轨迹和最多 6 条外部效度轨迹。共同 no-cache 分母不随方法数增加；同一校准候选轨迹服务三个 ε，不重复乘三。

## 保持的协议与正式运行条件

数据仍为 AnswerReuse-Arena 的 42,572 个合格请求：calibration 8,542、test 34,030；来源组 split seed=20261105，校准 seeds=142/143/144，测试 seeds=42/43/44。所有方法容量为 1000，淘汰映射见 [容量修订](attrsc-lmarena-capacity-1000-20261110.md)。

ε∈{.01,.02,.05}，H>0、R_hit≤ε、Q−Q0≥−.01；在保守未决处理下最大化 pooled S_valid，并列先取较低风险再取配置 ID。校准后清空缓存和任务训练状态。Qwen 全量、Llama 同样本复核与 Terra A/B/C 盲审按 [审核协议](attrsc-lmarena-codex-terra-ai-audit-v2.md) 执行；正式样本量、九来源分层配额、预算及 2000 次联合重采样设计仍须冻结。已有 139 任务工程 pilot 不作为正式审核样本。

完整研究设计、指标、消融和九表一图交付见 [总实验计划](experiment-plan-linux.md)。本次不调整任何方法参数、模型、反馈、主实验数据或请求顺序，也不修改冻结实现；现有容量版注册本来就含八方法各 12 个候选。

当前机器计划为 `results/attrsc_lmarena_paper_ai_audit_v2_capacity1000_v1/restart-plan-active8-v2.json`，`status.json` 指向它。原 `restart-plan.json`、`restart-plan-active8-v1.json`、相应验证收据和历史 scope 保持原身份。v1 从原八方法排程恢复 GenCache 的位置，映射为已注册的容量 1000 配置；v2 保持全部 288 个校准工作项及其相对顺序逐字段不变，仅更新实验范围与交付清单。456 条逻辑轨迹上限不变，因为原计数未包含 E8 归档复核。

GenCache 恢复记录位于同目录的 `scope-amendments/20261110-include-gencache-v1/`；本次范围修订与修改前状态位于 `scope-amendments/20261110-remove-e8-v1/`，当前计划校验收据为 `validation-active8-v2.json`。正式启动前须取得绑定容量版注册的八方法 M2 acceptance，覆盖 GenCache 实际构建、计费、淘汰及恢复；不得借用无限容量旧验收。执行仍为一次一条轨迹、轨迹内严格顺序，未来控制器必须验证当前八方法计划；历史七方法控制器及其过滤规则不适用于此计划。
