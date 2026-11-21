# AttrSC 论文 Linux 服务器实验计划：八方法与 Codex Terra AI 审核

> 2026-11-13 预算补充：按用户要求用训练步数代替时间限额。八方法 calibration 共用资源配置，每次 NN 训练更新最多 128 步、每条轨迹累计最多 4,096 步；无此类训练的方法记 0 步。达限仅停止 NN 更新，继续完整回放。实现、恢复与计量见 [统一资源与步数预算](attrsc-calibration-resource-budget-20261113.md)。数据划分、候选配置、MVR-cache-online 名称和 test 训练设置不变；当前不启动实验。

> 当前计划修订（2026-11-10，用户授权）：GenCache 已重新纳入，活动范围为七个 baseline + AttrSC（M=8）。所有方法容量为 1000，采用原生默认淘汰策略，缺省使用 LRU。E1 为 288 条轨迹，E2 最多 72 条，审核覆盖八方法 + no-cache 九个答案来源。当前范围与机器计划见 [八方法恢复修订](attrsc-lmarena-active-eight-20261110.md)，容量语义见 [容量 1000 修订](attrsc-lmarena-capacity-1000-20261110.md)。本次仅更新计划，容量版仍为 CONFIGURED_NOT_STARTED，正式运行需新的容量版 M2 acceptance。

本计划用于在 Linux 服务器上完成论文的实验、独立审计和结果汇总，交付 9 张结果表与 1 张结果图。执行主线是：恢复数据与上下文、实现统一回放和日志接口、仅用校准集选择配置、冻结后运行测试、独立判定实际返回答案，最后生成论文所需结果。

2026-11-10 后续范围修订：按用户要求删除 E8，CRAG 不属于本实验的数据、运行、归档复核或验收要求。E4 的 Arena 有向 pair 回放保留；E9 外部效度保持原编号，其独立 workload 不选 CRAG。

本次修订交付实验计划，不启动或恢复实验。所有原定人工初审、仲裁、挑战样本审核及资格疑点复核均改由 Codex 的 **GPT-6.1 Terra（`gpt-6.1-terra`）** 执行，不安排人工答案标注。全量主离线 judge 和第二 judge 保留；原人审位置改为两路隔离的 Terra 盲审、第三路 Terra 仲裁及一致样本抽查。结果称为 AI 审核与 Terra 参照估计，不称为人工金标准或经过人工验证的真实风险。

最新范围修订日期：2026-11-10（香港时间）；AI 审核设计沿用 2026-11-06 版本。本版依据原附件实验计划、Linux checkout 的适配审计及用户确认的“七个 baseline + AttrSC”和“全部以 Codex GPT-6.1 Terra 代替人审”，定义 **M=8 个主比较方法**；no-cache 是共同参照，不计入 M。七个 baseline 为 GPTCache、Filtered GPTCache、GenCache、Cortex、Krites、Reference vCache、MVR-Cache-online。

本版保留源分组校准/测试、三档风险目标、质量约束、独立离线审计和完整成本账本，并保留 MVR 原生表示例外；风险、质量及排序的评价参照为 Terra 审核。协议 ID 为 `attrsc_lmarena_paper_ai_audit_v2`，当前容量版产物使用 `results/attrsc_lmarena_paper_ai_audit_v2_capacity1000_v1/`；旧 `results/attrsc_lmarena_paper_ai_audit_v2/` 保留原实验与 pilot 身份。具体 agent 输入、仲裁、工具权限、预算与迁移要求见 [Codex Terra AI 审核协议](attrsc-lmarena-codex-terra-ai-audit-v2.md)。

服务器已有 paper-v1 工程 pilot、旧协议结果和暂停的 streaming v2 campaign；冻结配置、注册、收据及结果保留原身份。paper-v1 已验证的数据、split 和 order 可按 hash 只读引用，正式运行须绑定新评价协议重新注册。本文不表示 AI 审核执行器或论文源码已经修改，也不覆盖现有冻结配置。

## 1 实验目标与交付范围

| 问题 | 要回答的内容 | 核心证据 |
| --- | --- | --- |
| RQ1 | 同一缓存轨迹换用答案有效性判定后，风险、有效 token 信用和方法排序改变多少 | SemCacheLMArena 与 Arena 有向配对回放的固定轨迹重评分 |
| RQ2 | 在相同命中风险目标和整体质量约束下，各策略能节省多少有效生成 token | 按源会话隔离的校准/测试集、共同回放、独立 Terra AI 审核和完整成本账本 |
| RQ3 | 属性过滤损失多少有效复用、避免多少无效返回；在线反馈在冷启动和后半程付出多少成本 | 相同缓存快照的过滤诊断，以及 vCache 反馈来源与观察数门槛的完整流式消融 |

完成标准是实验可追溯、估计可信、图表完整；不以 AttrSC 优于某个方法为验收条件。负收益、没有合格校准点、测试不达标及无法确定的排名都应如实保留。

范围分为三层：

- **核心交付**：输入审计、离线裁判与 Terra AI 审核、RQ1–RQ3、9 张结果表和风险—节省图。
- **外部效度交付**：未经过近邻筛选的 Arena 源样本与一个独立 workload，分别报告结果。论文第 III 节已提出这项要求，不能因为第 V 节尚无空表就省略。
- **扩展轨道**：真实生成、额外容量扫描/淘汰策略对照、额外谓词等扩展 gate。容量 1000 及已分配的淘汰策略已属于主回放；额外扩展只有要支持相应部署结论时才追加，单独命名。

## 2 冻结的实验协议

以下为本版统一协议。八方法及 MVR 表示例外沿用上一版，人工审计替换为 Codex Terra AI 审核；其余核心约束沿用原计划。全部设置均须在新正式校准选点和测试评分前注册，不能根据测试结果调整。

| 项目 | 协议 |
| --- | --- |
| Arena 起点 | 已筛选的 42,580 个唯一 query；先审计和排除，再划分。42,580 不是最终 test 请求数 |
| 划分单位 | 完整源会话或相关源家族；校准与测试互斥 |
| 测试顺序 | PCG64，seeds 42、43、44；保存实际 request ID 顺序及 hash |
| 缓存初态与容量 | 每个配置、每个顺序均空缓存；最多驻留 1000 条，Krites 静态/动态两区合计；原生默认淘汰，缺省 LRU，具体映射见容量修订 |
| 请求遍历 | 每个顺序完整遍历同一合格 test 集一次 |
| 查询表示 | GPTCache、Filtered GPTCache、GenCache、Cortex、Krites、vCache、AttrSC 共用 `qwen3-embedding:8b`；MVR 保留冻结 BGE token 级多向量表示，作为明确例外，见 §2.2；所有模型固定 digest、精度、tokenizer 与归一化 |
| MISS backend | 共享 adapter 回放同一 source answer；只在策略提交 MISS 后提供答案 |
| no-cache 参照 | 对每个请求保存共同答案、上下文和成本估计，得到 B 与 Q0 |
| 独立 AI 审核 | 主离线 Qwen 全量评分；概率样本由两个隔离的 `gpt-6.1-terra` agent 盲审，第三个 Terra agent 仲裁/抽查；第二离线 Llama judge 做同样本敏感性分析 |
| 方法 | 七个 baseline：GPTCache、Filtered GPTCache、GenCache、Cortex、Krites、Reference vCache、MVR-Cache-online；另加 standalone fixed-threshold AttrSC，共 M=8 |
| 风险目标 | ε ∈ {0.01, 0.02, 0.05} |
| 质量门槛 | Q − Q0 ≥ −0.01，即最多下降 1 个百分点 |
| 选点规则 | 在保守未决处理下，以点估计筛选 H > 0、R_hit ≤ ε 且满足质量门槛的配置，选择校准 S_valid 最大者 |
| 正式统计 | 汇总同一批事件的分子和分母后取比率；报告 95% 区间、逐顺序结果和未决敏感性范围 |

风险合格使用论文规定的点估计，不擅自改成“置信上界必须低于 ε”。95% 区间仍须报告；经验达标不表示获得部署风险保证。

**本计划建议的新增设置**：按源分组约 20% calibration / 80% test，划分 seed=20261105；校准使用独立的 PCG64 seeds 142、143、144；每方法先采用 §6.1 的 12 个候选配置，统一上限仍为 20 个；bootstrap 默认 2,000 次。以上参数在服务器预实验后、正式校准和 test 评分前写入注册文件。分组大小不一，实际请求占比可偏离 20/80，必须报告实际数目。


### 2.1 方法清单与变体身份

主表使用以下八行。名称中的 local、streaming、online 表示当前实现的适配身份；不能统一宣称为未经修改的上游算法。

| 角色 | 方法与主轨身份 | 冻结参考配置 | 允许的在线行为 |
| --- | --- | --- | --- |
| Baseline 1 | GPTCache，local single-vector cache | cosine τ=.85 | 历史缓存查询；MISS 后写入共同 replay answer |
| Baseline 2 | Filtered GPTCache，basic-compatible | τ=.85；与 AttrSC 相同 extractor、normalizer、gate、候选范围和 tie-break | 过滤候选后按相同余弦规则选择；MISS 后写入 |
| Baseline 3 | GenCache-program/local | prompt_sim=.8、output_sim=.75、min_examples=4、validation_threshold=.5、max_reflections=3 | 用历史样本构建 guard/program；HIT 返回实际程序输出；新 QA 仅在当前 MISS 后用于构建 |
| Baseline 4 | Cortex-local/paid-verifier | τ=.85；冻结在线 verifier | 候选通过相似度门后进行付费验证；验证只能读取当前请求及历史 cached QA，拒绝后走共享 MISS |
| Baseline 5 | Krites-stream-prefix512 | τ=.85、grey_width=.03、static_prefix_requests=512 | 前 512 个已计分请求中的真实 MISS 建 static cache，随后冻结 static；后续 MISS 写 dynamic，灰区验证/promotion 只影响未来 |
| Baseline 6 | Reference vCache-online | δ=.02、m=4、2 anchors、fixed_cosine_fallback=false | candidate MISS 后获取反馈并更新 Bayesian gate，保留原有 conditional admission |
| Baseline 7 | MVR-Cache-online/BGE/from-scratch | δ=.02、m=4、2 anchors、candidate_k=10、max_segments=8、mix_fullcos=true | 保留 BGE 多向量表示与 learned splitter/calibrator；只用本轨迹已获得反馈训练，更新后同步重建索引 |
| 本方法 | AttrSC-fixed/typed-compatible | τ=.85；fixed-threshold，非 closed-form tau | typed hard gate + fixed cosine；MISS 后写入共同答案 |

上述是参考配置及 E3 固定轨迹的起点，**不是预先宣称合格的主实验 operating point**。E2 仍按三个 ε 在独立 calibration 上选点。主轨 vCache 与 MVR 的反馈固定为获得 MISS answer 后计算 answer cosine ≥.8；其 embedding 成本必须记录。vCache 的 LLM feedback 变体保留在 E7，不混入本轮主网格，不用测试结果决定是否更换反馈来源。

需要调用 LLM 的 GenCache 构建/验证/反思、Cortex verifier、Krites 灰区验证，使用冻结的共同在线模型 `qwen3.5:9b` 作为起点，各自方法 prompt、输出上限、thinking、解码及失败规则分别注册。E7 的 LLM reuse judge 使用其专用 rubric。它们与独立离线 judge 分离，不向在线方法提供人工或离线有效性标签。

### 2.2 公平比较的共同项与表示例外

八个方法共享合格请求、必要 context、来源分组 split、实际 order、空初态、1000 条驻留容量、MISS replay、no-cache token baseline、独立有效性评价与候选配置预算。淘汰优先采用各自原生默认策略，无默认时使用 LRU；条目数相同不表示字节数或训练状态预算相同。各算法原有候选机制、验证、程序构建与在线学习保留，并完整计费。

共享 Qwen 的七方法组成统一 query-encoder 子集。MVR 现有实现依赖 `BAAI/bge-base-en-v1.5` 的 768 维 token 表征、学习分段与多向量检索，构造器不支持直接换成单个 Qwen 向量。因此主表保留 MVR 的原生表示，标记 `representation=native_bge_multivector`；另外七行标记 `representation=shared_qwen`。八方法主排名比较共同工作负载下的系统收益，不能把 MVR 与其他方法的差异全部归因于缓存策略。另导出共享 Qwen 子集视图，不新增轨迹；Figure 3 用不同标记展示 MVR。未来的 MVR-Qwen 迁移属于单独验证的变体，不在本版中悄悄替换原生方法。

MVR 主轨为在线从零训练的流式适配，不是已归档的 source-trained MVR。每个配置、split、order 都重新初始化 actor、calibrator、optimizer、缓存、观察和 replay；冻结的通用 BGE encoder 可复用，任务训练状态不能从 calibration 带入 test。初始训练参数沿用现有在线变体：首批 64 个已获得 pair 后更新，此后每 256 个新 pair 更新；reservoir 上限 10,000；仅在已获得历史内作稳定 80/20 train/monitor 划分；FP32、batch=8、梯度累积=2、lr=1e-4；monitor 改善小于 1e-4 连续 3 epoch、20 epoch 或 2,000 optimizer step 时停止。2026-11-13 的 calibration 专用预算覆盖单次上限为 128，并增加每条轨迹累计 4,096 步；test 仍用上述原值，详见统一步数预算修订。报告实际停止原因，达到 cap 不等于收敛。每次模型更新后重建 segment/index、重评分既有观察但不新增监督数量，并原子发布匹配的 model/index 版本。

主轨 answer-cosine 反馈是对称的答案等价代理，允许当前 MVR 的无序 pair 去重。面向 target query/context 的有效性判定具有方向性，不能直接作为无序等价训练标签；将来若增加 MVR LLM-feedback，需另开协议并先改造有向反馈身份与去重规则。

GenCache 的 HIT 可以是历史缓存程序生成的新文本，不要求等于某个 exemplar。所有指标都评分实际 served answer，不能用 exemplar 的 class ID、答案有效性或程序自身 validator 代替。统一记录 `served_kind=replay_reference|verbatim_cache|program_output`，其中 GenCache HIT 为 program_output，另区分 constant-bootstrap 与 synthesized program；程序输出所涉及的运行成本和额外 LLM 调用均进入相应账本。程序运行错误/超时按冻结规则退回共享 MISS；已发生的费用仍计入，不能将 MISS 后新建程序追溯算作当前 HIT。

## 3 数据准备与输入审计

### 3.1 数据清单

| 资源 | 用途 | 服务器必须具备的文件或信息 |
| --- | --- | --- |
| Arena 原始偏好会话与清理后 QA | 主实验、恢复上下文、no-cache 参照 | source row ID、conversation ID、角色与消息顺序、原始回答、偏好标签、模型元数据和可用时间戳 |
| AnswerReuse-Arena 42,580-query 快照 | 主实验的已选择总体 | 原始导出、选取阈值、精确去重规则、源行映射和构造脚本版本 |
| SemCacheLMArena 发布快照 | RQ1 类标签审计、挑战切片 | query、class ID、可用上下文、实际回答来源和数据版本 |
| Arena 历史 pair 回放 | RQ1 和历史 Table XI | 513,986 条有向事件或可精确重建的 pair 清单、两向回答、旧 verdict、阈值、tokenizer 及账本 |
| 未筛选源样本与独立 workload | 外部效度 | 独立于主 test 的抽样清单、上下文、来源、版本和判定依据 |

历史记录中的 63,796 行、3,500 类及跨类同文计数用于核对 SemCache 快照版本，不能当作新重算结果；1,236 个涉及跨类重复的行不是错误 hit 数。文件缺失或 hash 不同必须在 manifest 记录，不能靠论文中的汇总数字补造事件级数据。

### 3.2 冻结输入的步骤

1. 校验原始文件 hash，复核 42,580 条 query 的唯一性和源行映射。保留原构造信息：query cosine > 0.8 的近邻筛选、相同 query 取最低 source row ID、answer cosine ≥ 0.8 的旧 pair 标签。旧标签不参与新的 AI 答案有效性判定。
2. 根据 conversation ID 恢复所需前文，统一保存目标请求的 `query + context + temporal_reference + application_scope`。有时间敏感事实时保留证据来源和适用日期。
3. 将依赖上下文但无法恢复者按事先规则排除，记录互斥的主排除原因。请求可理解但答案证据不足者可保留为 unresolved；可评价而 source answer 错误者必须保留，进入 Q0 的质量评估。
4. 检查偏好源的 tie、both_bad、双回答与去重处理，固定最终 replay answer 的选择规则和原始生成模型。导出列 `response_gpt-4.1-nano` 不能作为生成模型证据。
5. 从**全部合格 query**构建流；去重后没有剩余近邻的 query 仍保留，不能再次只取 pair endpoints。
6. 按会话/源家族划分 calibration 与 test；对同源派生、跨类精确重复和共享来源建立分组或污染标记。不可按逐行随机拆分同一源会话。报告分组数、最大组、重复率、长度分布和排除前后样本量。
7. 冻结 eligibility、split、query/context、replay answer、embedding、token baseline 和三个 order 文件。后续发现的协议错误走版本升级并重跑受影响实验，不悄悄改数据。

Table II 的请求数满足：selected = unavailable-context excluded + other excluded + eligible；eligible = reference valid + invalid + unresolved。prefix-needed/recovered 是条件计数，不能再与上述互斥类别求和。全量 reference 判定应注明来自哪个离线 judge；Terra 参照估计的总体质量另报，注明全量 Qwen 与概率样本 Terra 的不同覆盖范围。

**上下文接口约定**：每个策略收到相同的请求对象；基础 AttrSC 的 embedding/属性提取按论文仍使用 query 文本，恢复的 context 用于共享 backend、在线判定及离线审计。未实现 context-aware matching 的策略因此可能出错，不能把这类错误剔除。任何将前文拼入 embedding 的版本须作为另一个明确配置。

产物：`dataset_manifest.json`、`input_audit.json`、`eligible_requests.parquet`、`split_manifest.json`、`orders/*.json`、`reference_answers.parquet`、`baseline_tokens.parquet`。

## 4 服务器执行前的工程任务

本版以 Linux 实现仓库 `/root/AttrSC` 为适配基线，分支 `vldb-revision`、HEAD `e0101bd`，但大量 streaming v2、MVR 和审计代码尚未提交。固定版本必须包含 tracked diff、untracked 源码和外部依赖身份，不能只记 HEAD。当前 `benchmarks/lmarena_stream/` 已有七方法框架；本版在该基础上增加 Filtered GPTCache 和新论文协议，不以旧 Track-B 为主入口重写。

| 优先级 | 当前实现与差距 | 工程工作 | 验收条件 |
| --- | --- | --- | --- |
| P0 | 已有七 adapters，缺 Filtered GPTCache；配置仍为旧代理实验 | 注册八方法和独立的新协议/config/output 目录；保留旧 v2 | 八方法身份、表示、反馈、写入及可调参数均可核对；旧结果不改名为新结果 |
| P0 | v2 已保留全部 42,580 query，但没有 eligibility/group split/context | 从合格 request manifest 载入，扩展 request/backend/judge/baseline 接口 | 每轨迹 ID 恰好等于对应 split/order；孤立请求不丢失 |
| P0 | 真实 m 门槛、2 anchors、禁 fixed-cosine fallback 已实现 | 冻结 Bayesian 低观察数规则并披露 n=2..5 variance-table 扩展；补回归验收 | m=4 是 4 real+2 anchors；m=0 仍走 Bayesian，而非无条件 HIT |
| P0 | 现有 score 主要是答案 cosine；当前 selection 为 hindsight | 增加独立 V/I/U、Q/Q0、差值校正与 source-group 校准 selector | pooled totals、H>0、三个 ε、质量门槛、S_valid 和失败状态可重算 |
| P0 | checkpoint/RNG/调用 journal 已有主体；GenCache 历史失败有 unknown usage | 扩展程序、训练、重索引及 pending-call 事务；统一完整性判定 | 中断恢复和完整执行决策/账本一致；未知费用标 incomplete |
| P0 | GenCache HIT 为程序输出；旧事件主要存 hash | 保存实际答案、程序/guard hash、exemplar 来源、候选 ID/score、pre-state 和 gate 原因 | 新文本可由隔离的 Terra agent 审核，程序构建/运行/反思/失败成本可追溯 |
| P0 | Cortex/Krites 有在线 LLM 验证；方法间获取反馈时机不同 | 区分 pre-decision nongold verification 与 post-MISS feedback；实现 unresolved 行为 | 决策前无当前 reference；未决不变成正/负监督；promotion 不改变当前事件 |
| P0 | MVR 原生 BGE、任务训练、reindex 已有实现，运行环境需验证 | 固定 native encoder/训练变体，检查 CUDA；保存 actor/calibrator/optimizer/replay/model-index 状态 | 新流从零训练、无未来标签、更新提交前不推进、索引版本一致 |
| P0 | Filtered GPTCache 与 AttrSC 的基础语义必须一致；lookup 有副作用 | 统一候选/过滤/tie-break，并为 E5 提供纯只读 lookup 或隔离快照 | 相同状态同规则同决策，四规则诊断不污染共同快照 |
| P0 | paper-v1 审核元数据仍预期 human 来源，尚无 Terra A/B/C 执行器 | 新增隔离 AI 任务导出、agent 调度、证据/usage 收据、仲裁和分析来源校验；重新注册 | 明确 `audit_reference_kind=ai_terra`；不得把 `census_human` 或旧 human_status 改名后当作新验收 |
| P1 | 已有线程限制及部分资源记录，尚缺完整服务观测 | 补 runner/service RSS、GPU 峰值、分段 lookup 时间和独占延迟窗口 | 在线所有尝试有归属；共享服务时延不冒充独占测量 |

现有入口与边界：

- 主适配入口为 `benchmarks/lmarena_stream/`、`scripts/run_attrsc_lmarena_streaming.py` 和 `scripts/run_vcache_llm_judge.py`。已有状态恢复、receipt 和测试可复用，但旧 hindsight selector、proxy 指标和无 context 请求不能沿用为新协议。
- `scripts/eval_attrsc_lmarena_track_b_native.py` 的 pair-endpoint 选择及旧 1,024-token cap 仅用于理解历史结果。新 streaming 已按完整答案计 token，需补必要 context。
- 原始 `attrsc.pipeline.build_prompt` 仍加入 subgoals，与 AGENTS 的 raw-query 约定不一致。项目契约应修复；主回放使用共享 replay，不走该方法私有生成 prompt。
- 在线 policy 不能获得全量 answer vectors、pair graph、未来 order 或离线标签。在线 cosine feedback 与离线 scorer 分离记录，不能统一记为 private_scoring 后遗漏在线成本。
- 主实验继续遵守 no-RAG，不依赖 deprecated RAG 代码。MVR 的缓存索引不构成外部文档检索，不引入到 `attrsc/` 的受支持核心包中。
- 旧 campaign 的暂停 hold、失败账本和完整结果保留。不得通过筛选旧 trace 的 test IDs 替代新空缓存测试；此前请求已经影响了旧轨迹状态。

### 4.1 Linux 环境与调度

使用独立实验工作目录，例如 `$EXPERIMENT_ROOT=/srv/attrsc-experiments`；这是服务器示例位置，实际路径按可写磁盘确定。实现代码、数据与结果分开存放：

```text
attrsc-experiments/
  code/                 固定 revision 的实现及必要补丁
  environment/          Python/OS/驱动/库/模型版本、锁文件和硬件清单
  data/raw/             只读源数据
  data/frozen/          合格请求、split、orders、embedding、token baseline
  configs/              预注册协议、候选网格和最终冻结配置
  runs/<run_id>/        manifest、trace、usage、checkpoint、stdout/stderr
  audit/                抽样概率、盲审包、判定、证据、仲裁记录
  analysis/             聚合指标、区间、切片、敏感性分析
  exports/              论文表格、图与完整复现实验包
```

服务器启动时完成 OS/CPU/RAM/磁盘、GPU 型号/显存/驱动、模型服务与存储位置清单。代码声明 Python ≥3.10；每个隔离运行环境固定经兼容性验证的 Python 版本与依赖锁，允许主 runner 和 MVR worker 使用分别验收的环境，manifest 记录对应关系。依赖至少覆盖 NumPy/SciPy、spaCy 及其模型、Parquet 读写、embedding 和推理客户端、各 baseline 的独立依赖、统计与绘图工具；不能只安装主包就假定全部实验脚本可用。

正式启动对 spaCy NER 模型缺失采取立即失败处理；当前 extractor 可能只警告后关闭 NER，不能让这种退化混入结果。固定外部 vCache 上游版本；将旧 shell 中的 `/root/miniforge3/lib` 和模型端口默认值改为部署配置，并确认 CPU/BLAS 线程数等性能设置。

模型名称之外还需固定权重 digest/revision、量化、推理后端、prompt、最大上下文/输出、thinking 与解码设置。主实验沿用 `qwen3-embedding:8b`；vCache LLM feedback 以记录中的 `qwen3.5:9b` 为起点，启动前验证接口与 usage receipts。第二离线 judge 沿用 `llama3.1:8b`，Terra 审核 agent 固定 `gpt-6.1-terra`，均在新注册中绑定身份；冻结 Codex 版本、reasoning effort、提示和工具配置。托管模型若无不可变权重标识，明确记录该限制与服务返回的版本，模型变化后另开评价版本。

资源分配遵循以下约束：

- 单条在线轨迹严格顺序执行；feedback/admission/state update 完成后才推进下一请求。可并行不同 run 和离线审计，不能靠并发同一轨迹改变在线学习语义。
- 单 GPU 可分阶段完成 embedding、在线反馈、离线 judge；多 GPU 可以按轨迹或角色拆分。显存需求由冻结模型、精度、上下文长度及 batch 的服务器预实验决定，不预先承诺某张卡足够。
- lookup 延迟对比使用同一硬件和相同并发，建议独占测量窗口、并发 1；共享 GPU 抢占或后台 judge 的时间不混入可比的延迟结果。
- 冻结的 Qwen 向量及 BGE 底层特征可预计算或 memoize 用于回放，但 MVR 学习后的分段/多向量表示随模型版本变化，必须按版本重算并重建索引。另测包含 encoding/属性提取到 HIT/MISS 决定的完整 lookup 延迟，同时保存仅 cache-search 的时间；预计算不能使相应开销在账本中消失。
- 有 Slurm 的部署可使用 Slurm；本机未发现 Slurm，沿用受控 supervisor/队列、锁与 tmux 等现有能力。每条任务有唯一目录、日志、退出码和资源预算，不能相互覆盖 cache 或结果。
- 模型服务通常独立于 runner 进程：除 runner RSS 外，分别记录服务 RSS、GPU 峰值显存、进程归属和是否共享，避免把 Python 进程内存误报成整个系统开销。

本机 2026-11-05 15:00–15:04 HKT 只读采样：Ubuntu 20.04.6 容器、8 vCPU、约 38 GiB RAM、单 V100 32 GB，磁盘余量约 92 GiB；`/srv` 与仓库同盘，换目录不会扩容。Ollama 0.17.6 的三个端口共用同一 GPU，采样时无模型加载、无 benchmark runner。长任务前重新采样并估算每事件/检查点存储增长，优先引用只读原始数据，避免重复复制。

base Python 3.11.11 已能加载 spaCy NER，但其他现存环境依赖不齐；base PyTorch 的 CUDA 检查失败，不能据此宣称 Ollama 也不可用。**MVR 已纳入主实验，其本地 Torch/CUDA/BGE 兼容性现在是 M2 的 P0 验收项**，不能再延后到可选扩展。独立环境须固定 Python、CUDA/Torch 与依赖组合，通过小样本训练/reindex/恢复；保留旧环境以保护历史复现。上游 vCache 当前为 editable `/tmp/vCache`，应将实际 commit 与源码快照保存至持久受控位置。

GenCache 构建、Cortex/Krites 验证、vCache LLM 消融和离线 judge 竞争同一模型服务；MVR 训练另需 GPU。按阶段或经新 calibration pilot 验证的跨轨迹并发调度，不能仅凭三个服务端口宣称资源隔离。吞吐测量与论文并发 1 的独占 lookup 延迟分开。

### 4.2 服务器预实验与通过条件

先用 synthetic fixtures 检查核心语义，再只在 calibration 数据上进行工程 pilot。建议 100 条用于检查端到端链路，500–1,000 条估算推理耗时、判定异常率、hit 数、内存及 AI 审核 token/工具用量与耗时；这些是计划规模，可按资源调整，不能拿 test 做开发样本。

必须覆盖：空缓存首请求 MISS、无候选 MISS、不同候选替换、compatible/strict 缺失属性差异、确定 tie-break、答案不可提前读取、相同答案 ΔQ=0、m=0 Bayesian 行为、judge 格式错误/超时、重试计费和中断恢复。还需覆盖 GenCache 实际程序输出/错误/超时及构建重试账本、Cortex 验证前不能读取 reference、Krites prefix 全计分及 promotion 延后生效、MVR fresh model 与同步 reindex、Filtered GPTCache/AttrSC 选择等价、所有方法 unknown usage 的 INCOMPLETE 状态。预实验不计入正式结果；正式轨迹从空状态开始。

模型调用失败后采用事先锁定的有限重试策略；建议最多 2 次重试。在线 verdict 仍无效时记录 unresolved、不作为有效正/负监督更新，记录是否跳过 admission；离线 verdict 记 unresolved。Reference vCache 原生失败行为与这一约定不同的，须披露适配改动并在冻结前确定统一规则。所有尝试计费。

## 5 实验矩阵与运行数量

设 M=8，最终 test 请求数为 n_test，calibration 请求数为 n_calibration。以下是逻辑轨迹数，未扣除严格相同配置的复用；AI 审核及每次在线调用成本另计。12 候选是建议首版网格，20 候选是统一上限。

| 任务 | 配置矩阵 | 规模 | 说明 |
| --- | --- | --- | --- |
| E0 no-cache | 共同 replay reference | n_test 个唯一请求；按三个 order 对齐 | 汇总表使用 3n_test 个事件及 3 倍单遍 B，不把三遍当独立人群 |
| E1 主实验校准 | 8 方法 × 12 配置 × 3 校准 order；统一上限 20 配置 | 建议 288 条；上限 480 条 | 同一候选轨迹服务三个 ε，不再乘 3；实际 K 在冻结前统一注册 |
| E2 RQ2 正式测试 | 8 方法 × 3 ε × 3 test order | 最多 72 条完整测试轨迹 | 每方法/目标冻结一个配置；无合格校准点时保留 NA 状态 |
| E3 SemCache RQ1 | 8 方法 × 3 共同 order | 计划 24 条固定轨迹 | 独立 workload；只重评分固定轨迹；程序输出的 class-proxy 缺失按 §8 处理 |
| E4 Arena pair RQ1 | GPTCache .85、AttrSC .85、历史 matched-FP GPTCache | 3 组既有有向事件轨迹 | 优先使用完整归档；缺失时精确重建；不重新按 AI 审核标签调阈值 |
| E5 属性快照诊断 | no gate、basic compatible、basic strict、threshold-only | 4 规则 × 3 组冻结快照 | 只改变 lookup，不写回；控制候选、状态、分数和顺序 |
| E6 属性完整流补充 | 与 E5 相同四规则 | 最多 12 条完整轨迹 | 用于观察 admission 和缓存演化；相同配置可复用 E2 |
| E7 vCache 反馈消融 | 2 feedback × m∈{4,0} × 3 order | 最多 12 条完整轨迹 | δ=.02、两个 anchors 固定，改变 feedback 必须重新跑 |
| E9 外部效度 | 2 workload × 8 方法 × 3 order | 计划最多 48 条完整轨迹 | 迁移主实验 2% 目标的冻结参数；无合格校准点保留 NA，不在外部 test 调参 |

E2/E6/E7 只有 dataset、order、配置、初态、代码、模型与 feedback 设置完全一致时才可复用轨迹，保留所有目标映射。确定性重复的 no-cache 答案及相同 request-context-answer 审计任务可复用，但总体事件的权重与分母不能因去重而减少。

E3 的配置单独预注册，使用 §2.1 八方法的参考配置：GPTCache、Filtered GPTCache、AttrSC、Cortex τ=.85；Krites τ=.85/grey_width=.03/prefix=512；GenCache .8/.75/min_examples=4/validation=.5/reflections=3；vCache 与 MVR δ=.02/m=4/2 anchors。MVR 从零初始化任务模型。它是标签偏差诊断，不在 SemCache 上重新进行 matched-risk 调参；在线反馈同样冻结，重评分不向策略提供任何离线审核标签。

E4 的三条历史 pair 配置、E5/E6 的四种属性规则、E7 的 vCache 2×2 保持原范围。Arena pair 的归档核对统一归入 E4。增加 baseline 不意味着为 GenCache/MVR 虚构旧 pair 轨迹，或自动把 E7 扩成八方法消融。

E9 只迁移参数、冻结通用模型与在线规则；每个外部 workload/order 重新建立空缓存、观察、程序和任务训练状态，不迁移主 test 生成的缓存、GenCache programs、Krites static entries 或 MVR task checkpoints。

## 6 RQ2 校准与正式回放

### 6.1 公平校准

每个方法预先列出可调参数、候选网格和 search scope。建议首版统一 K=12，如下表；参考配置均包含在网格中。实际计算成本不必相等，但搜索机会相同，逐方法公开 token、训练/reindex 时间、运行时和 AI 校准审核量。

| 方法 | 12 个候选配置 | 固定项 |
| --- | --- | --- |
| AttrSC、GPTCache、Filtered GPTCache、Cortex，各自 12 个 | τ∈{.70,.75,.80,.82,.84,.85,.86,.88,.90,.92,.95,.98} | 各自 gate/verifier；Filtered 与 AttrSC 的 basic-compatible 规则相同 |
| GenCache | prompt_sim∈{.75,.80,.85} × min_examples∈{1,2,4,8} | output_sim=.75、validation_threshold=.5、max_reflections=3、冻结 codegen/validator 模型、输出上限 2048 |
| Krites | τ∈{.80,.85,.90,.95} × grey_width∈{0,.03,.06} | prefix=512；sigma_min=τ−grey_width；static/dynamic 查找及 promotion 规则固定 |
| Reference vCache | m∈{0,1,2,4,8,16} × δ∈{.01,.02} | 2 anchors、无固定阈值 bypass、answer-cosine 反馈固定 |
| MVR-Cache-online | m∈{0,1,2,4,8,16} × δ∈{.01,.02} | BGE、多向量/训练/reindex 参数按 §2.2 固定；answer-cosine 反馈固定 |

GenCache 的 min_examples=1 在当前 local wrapper 中启用单 exemplar 常量程序 bootstrap；该配置须单独标注，不能将其效果全部解释为程序合成收益。主参考配置仍为 min_examples=4。不能以新标注在 test 上决定保留或删除某类候选。

Filtered GPTCache 与 AttrSC 使用相同基础 extractor、compatible gate、候选范围、tie-break 和写入规则；若在统一接口下等价，应报告一致结果，不人为加入不同设置制造优势。Reference vCache/MVR 保留各自的反馈、admission、update 与 Bayesian 规则，内部 δ 与外部 ε 分别记录。

每方法首版 12 个候选、上限 20 个。若调整 K 或新增候选，须在正式选点前向全部方法开放同等预算，并更新矩阵与版本；禁止看完 test 后补网格。还应报告实际轨迹数、在线 token、运行时和 AI 校准审核任务/调用量。不能让某个方法在 test 上无限扫描阈值。

对每候选完成三校准顺序，使用**独立的 calibration Terra audit**估计 Terra 参照的风险、有效信用和 Q。对每个 ε：

1. 排除 H=0 或无法完成成本/审计的候选；缺失不能当作合格。
2. 用未决保守点估计检查 R_hit≤ε 与 Q−Q0≥−.01。
3. 在合格候选中选择 S_valid 最大者；并列时按预注册确定顺序处理，例如先更低 R_hit，再配置 ID。
4. 将配置、校准结果、判定版本与 hash 写入 `frozen_operating_points.json`。无合格候选写 `NO_CALIBRATION_FEASIBLE_POINT`。

校准后清除缓存、观察、反馈、GenCache programs、Krites static/dynamic entries 和 MVR actor/calibrator/optimizer/replay/index；test 不能继承校准缓存或任务在线学习状态。基础模型和已冻结的超参数可以复用。冻结之后才启动正式 test 评分与测试 AI 审核。

### 6.2 正式测试与状态

每条测试轨迹记录候选、实际 served answer 与输出类型；共享 MISS 只读固定 source answer。普通 HIT 不获取离线正确性标签。Cortex 的 pre-decision 付费验证只读取可见请求及历史 cached QA，不读取当前 reference；Krites 的灰区验证/promotion 在 MISS 后提交；vCache/MVR 仅在 candidate MISS 获得共同答案后取得反馈。GenCache 可以返回历史程序的实际输出，但新 QA 仅在 MISS 后用于构建，构建/训练不得追溯改变当前 HIT/MISS。

按三顺序合并的点估计确定主表状态，同时附各顺序达标情况：

- `NO_CALIBRATION_FEASIBLE_POINT`：没有冻结配置，测试指标为 NA，不填 0。
- `TEST_FAIL`：冻结配置完成，但合并后的命中风险或质量约束失败；注明是哪项失败。
- `TEST_PASS`：H>0，合并后的两个约束均满足，参与主排名。
- `ZERO_HIT`：冻结配置在 test 没有命中，R_hit=NA；不作为可靠复用的证据。
- `INCOMPLETE`：轨迹、审计或账本不完整，等待补跑，不参与排名。

ZERO_HIT 与 INCOMPLETE 是对论文三种主要资格状态的补充说明。校准候选因环境、调用、账本或审计缺失而无法完成时应标校准 INCOMPLETE，不能据此声称已经证实 NO_CALIBRATION_FEASIBLE_POINT；只有按冻结搜索计划完成必要评价后才作无合格点结论。冻结配置测试失败后不替换阈值；需要新配置时必须另开探索分析，不能替换该次 held-out 结果。

## 7 独立判定与 Codex Terra AI 审核

### 7.1 角色、盲化与判定对象

数据资格审查判断输入是否可评价；在线 feedback 按策略声明获取并计费；离线评价读取实际返回答案，不能改变缓存运行。确定性资格规则继续由程序执行，需语义判断的资格疑点由同一 Terra 审核流程处理，证据不足保留未决并按预注册规则处理。所有离线标签均对 policy 隔离。

主离线 judge 使用已冻结的 `qwen3.5:9b` 对全部去重任务给出 V/I/U；第二 judge 使用 `llama3.1:8b` 对同一概率审核样本评分，用于跨模型敏感性分析。两者的权重、prompt 和解码身份继承已有记录并在新注册中重新绑定。主 judge 与部分在线方法同模型的局限保留。

原人审环节全部替换为 Codex `gpt-6.1-terra`：A、B 在互不可见输出的全新会话中分别审核同一任务，C 在另一个全新会话中仲裁分歧、任一路 unresolved 以及随机抽中的一致任务。初审只读目标 query、必要 context、temporal_reference、application_scope、实际 answer、可用证据和 rubric；隐藏方法、HIT/MISS、proxy、在线/离线模型 verdict、源偏好及 split。agent 不继承开发会话，不得浏览实验仓库中的私有标签、其他判定或汇总结果。会话隔离不代表三个同模型 agent 的错误在统计上独立。

所有审核仍判断实际答案能否满足当前请求，检查事实、实体、时间、数字、关系/否定、完整性和指令/格式。允许不同但正确的表述，不能默认 reference 或偏好胜者正确。GenCache 判定实际程序输出。每次输出保留 valid / invalid / unresolved、原因类别、理由、证据及适用日期；另存模型、会话、prompt/tool 配置、耗时与 usage。证据不足、上下文超限或调用失败不得强行给出 V/I。

A/B 共享同一判定准则，B 额外检查可证伪的错误；先用 calibration 示例检验准则与工具流程，冻结后不借 test 修改。第三路 C 先独立判断，再读取匿名 A/B 理由和证据作最终裁决；不能只按多数票或重复调用到同意为止。未经 C 的 A/B 一致 V/I 直接采用；C 处理过的任务使用其证据支持的最终 V/I/U，无法消解的冲突为 unresolved。若使用双答案对比，执行预注册的顺序交换检验。

### 7.2 概率样本、抽查与规模

概率样本覆盖共同 no-cache 与八方法的九个顶层答案来源，细分配置/顺序/HIT/MISS、主 judge 类别和长度段；保留 GenCache 程序类型、Cortex verifier、Krites static/dynamic/promotion、MVR 版本/冷暖阶段等标签。允许过抽稀少无效类，所有目标任务的纳入概率 π_i>0 且可计算。跨方法相同的 request-context-answer 任务共享审核，但保留事件映射与真实联合纳入概率；总体 exposure、N/H/B 不去重。

C 审核全部分歧及任一路 unresolved；一致 V/I 任务的抽查资格在完整任务框上按固定 seed 和 task ID 的随机散列预先分配，比例期望为 10%，记录资格映射与抽查概率。该资格不随任务是否入选 A/B 样本或判定结果改变，避免由样本组成改变每个任务的最终判定流程。最终 Terra 参照标签是这套固定流程的输出。一致样本抽查用于报告稳定性与可能的共同错误；未抽查部分不能宣称都经过 C。若另行估计“全部任务均经过 C”的反事实指标，须再按第二阶段抽查概率校正，不能直接把局部 C 改判外推给所有一致任务。正式阶段不根据某方法的结果临时加审或删样本。

先只用 calibration pilot 已抽出的 **139 个唯一任务**运行 A/B/C，已有抽样框含 1,054 个任务。旧盲审任务可按原映射和 hash 重新导出为 AI 包，旧 reviewer 文件、human_status 和注册均不覆盖。已有 64 个双 judge 工程任务仅提供历史费用参照，不能算作完成了 Terra 审核。记录实际 token、工具查询、尝试数、分歧/未决率、C 改判率及 Terra-minus-Qwen 残差。

正式配额依据 pilot 的残差方差、来源成簇、任务重叠、HIT 数、配对质量精度及 AI 费用确定。独立二项规划尺度仍为 p=.01、95% 区间半宽 .005/.003 时约 1,522/4,226 个独立 HIT；配对质量半宽 .005、假设差值方差 .01/.05/.10 时约需 1,537/7,684/15,367 个独立配对。这些只描述固定 AI 评价参照下的抽样规划，不提供真实错误率保证，也不能直接均分给 24 个报告点。风险与质量采用更严格的预算，正式 test 评分前注册分层配额、非响应规则与联合 replicate weights。低 HIT 时可全审 HIT，MISS/no-cache 仍需足够覆盖。

挑战样本另列，覆盖跨类同文、角色反转、数字变化、关系、否定、指令和格式冲突，全部按同一 Terra 流程审核。Table III 的 Exposure 来自概率样本的加权占比，V/I/U 来自挑战样本，挑战样本不进入总体随机样本分母。第二离线 judge 评分完整概率样本，不能只挑模型分歧或对某方法有利的任务。

### 7.3 Terra 参照校正与不确定性

对可加总统计量 t（无效 HIT、有效 token 信用、满意答案数），执行两阶段 AI 差值估计：

```text
T_Terra_est = Σ_all t_Qwen(i)
              + Σ_AI_sample [t_Terra_protocol(i) − t_Qwen(i)] / π_i
```

π_i 是任务进入 A/B 审核的真实联合概率，t_Terra_protocol 是 §7.1–7.2 固定流程产生的标签贡献。分别以已知 H、B、N 计算 R_hit、信用、Q 和 Q0。输出同时保留 Qwen 原始总量、Terra 残差、Terra 参照估计及越界诊断，不能把未抽中任务说成经 Terra 验证，也不能将该估计称为真实风险的无偏人审校正。越出物理范围的估计保留诊断并标 INCOMPLETE，不能通过截断获得达标。

Table IV 改为模型间一致性：FA_AI = 加权的 Terra invalid 且 Qwen valid / 加权的 Terra invalid；FR_AI = 加权的 Terra valid 且 Qwen invalid / 加权的 Terra valid。它们是相对于 Terra 的接受/拒绝差异，不是已知真实误判率。Qwen unresolved 保留在相应 Terra 类别分母并单列，Terra unresolved 不并入 V/I。报告 U_T/U_J、仲裁前 Agr_AI、完整 V/I/U 混淆矩阵、C 路由率及一致样本改判率。第二 judge 的对照使用同样口径。

对 AI unresolved 作乐观、保守赋值，单独给出敏感性范围。Q−Q0 必须配对：served/reference 是同一任务时差恒为 0，包括共同未决；不同答案保守取 served 不利、reference 有利赋值。共享任务与未决身份在所有指标、方法和重复事件中保持一致。

95% 区间使用尊重来源簇、分层、任务纳入概率的联合 replicate weights/paired bootstrap；固定已记录的 AI 标签，source group 在各方法与顺序中共同重采样。部分审核缺少联合设计则保持 INCOMPLETE；全量 Terra 审核可免除第一阶段抽样误差，但仍有来源抽样与模型判定局限。若要对 C 抽查本身作推断，须包含相应抽查概率。pair 反向事件与共享端点保持依赖，三个 order 不作为三个独立总体做 t 检验。

这些区间反映固定评价协议下的抽样不确定性，不覆盖 Terra 与其他模型共同误判、模型更新或证据错误。论文需披露全程没有人工金标准，分别报告 Qwen/Terra/Llama 的风险、质量、信用、排序敏感性及 unresolved；同模型 A/B 的高一致率不能作为正确性证明。

## 8 RQ1 固定轨迹重评分

SemCacheLMArena 的历史 proxy 是 source-class agreement；Arena 历史 pair 的 proxy 是归档 answer-cosine 标签。先固定轨迹、候选、决策、实际输出和成本，再比较 proxy 与独立判定。不改变策略、不更新缓存，也不使用 AI 审核标签重新选择阈值。

扩充后必须记录 `proxy_available`、`proxy_kind` 和 `answer_origin`。对 GenCache 新程序输出，若没有可审计的唯一 source-class 来源，class proxy 记 NA，不能借 exemplar/cluster 的 class 给新文本贴正确标签。此类事件保留在 Terra 参照有效性风险、Q、信用和覆盖统计中；原 class-proxy 四格、Δrisk/Δcredit/rank 仅在 proxy 有定义的共同子总体上计算，明确其 H/N/B 及占比，与总体指标分开。若某方法整个 proxy 比较点不可识别，该单元为 NA；可另列明确命名的 answer-cosine 辅助代理，但不得替换历史 class-proxy 口径。

Table V 保留 SemCache 八个方法行与 Arena 三个历史配置行，共 11 行。两 workload 各自排名；proxy 与 Terra 的排序改变只在同一可比方法集合、相同事件覆盖口径下解释。所有八方法的总体 Terra 排名另外报告，不把无 proxy 的方法强行纳入 proxy 排名。

对每策略生成加权 hit 混淆表：+/V、+/I、−/V、−/I、U；计算 Terra-minus-proxy 的 ΔR_hit（百分点）、Δ gross valid tokens/event、proxy rank 和 Terra rank。表格的四类与 U 采用同一权重分母，合计 100%；AI 审核覆盖或精度不足以判断唯一名次时报告并列或不确定性。

Arena pair 每一方向在各自的 target context 判定。旧 513,986 有向事件保留重复 query 和反向事件；若上下文不可恢复，保留 unresolved 或按冻结的资格规则明确报告变更，不能继续声称是完整历史总体的 Terra 审核结果。该轨道的 B 和分母均按有向事件计算，不能除以 42,580。

RQ1 的 credit 是 gross valid generation tokens/event；只有完整在线成本账本的流式轨迹才支持 S_valid。旧 matched-FP 阈值只用于重评分归档配置，不升级成 held-out matched-risk 结果。

## 9 RQ3 属性过滤与反馈消融

### 9.1 相同快照上的属性过滤

建议预注册 ε=2% 作为核心诊断目标。以 no-gate 的完整 test 轨迹为载体，保存或由“检查点 + 状态增量”重建每个事件的 pre-decision cache；四规则读取同一快照。

- No gate：候选中最高 cosine，采用基准阈值 τ_base。
- Basic compatible：同一 τ_base、候选和 tie order；缺失属性不直接拒绝。
- Basic strict：同一 τ_base、候选和 tie order；按论文严格检查缺失及 entry-side coverage。
- Threshold only：无属性 gate，阈值只在 calibration 上调到 compatible gate 的相同外部风险目标，不能在 test 上匹配观察到的 FP 数。

τ_base 及 threshold-only 控制均在 calibration 冻结；建议 τ_base 取 compatible 主配置在 2% 目标下的阈值。若该目标无合格点，则仍报告“无合格控制”，另按预注册 τ=.85 作探索诊断，不能事后挑有利阈值。

每个 baseline HIT 被拒绝或换成另一答案时，记录原答案的有效性、b_i 和新答案判定。Table VIII 的 removed counts/tokens 描述被 displaced 的**原答案**；若新规则选出替代 survivor，净 credit 改变须包含替代答案。统计覆盖 baseline MISS 被变为 HIT 的情况，若阈值降低可发生，不能只从被拒绝组推导总差值：

```text
Δvalid_credit/B = Σ_i b_i [h_variant(i)y_variant(i)
                         − h_no_gate(i)y_no_gate(i)] / B
```

no-gate 行相对自身为 0。未全量 Terra 判定时按抽样方案估计相应总量，标明估计计数；保留 unresolved 界限。snapshot lookup 只隔离即时选择影响；另运行 E6 的四规则完整顺序轨迹评估长期缓存差异，单独导出，不能把快照诊断称作完整系统收益。

### 9.2 vCache 反馈二乘二消融

| 配置 | 在线 feedback | 最低真实观察 m | 合成 anchors | 内部 δ |
| --- | --- | --- | --- | --- |
| A | answer cosine ≥ .8 | 4 | 2 | .02 |
| B | LLM reuse verdict | 4 | 2 | .02 |
| C | answer cosine ≥ .8 | 0 | 2 | .02 |
| D | LLM reuse verdict | 0 | 2 | .02 |

四配置均保持 Bayesian rule。m=0 不表示无条件 HIT，也不表示改用全局 cosine threshold；δ=.02 不是已达到 2% 实测 R_hit 的证明。

每配置在每共同 order 从空缓存重新运行。feedback 仅在有 candidate 的 MISS 后、获得 miss answer 后计算。答案 cosine 的 answer embedding 也必须在允许看到答案后使用，记录调用和计算成本；不能让预计算未来答案向量对策略可见。

按请求索引将 n 个事件分为前 floor(n/2) 与其余事件，分别计算 HR、R_hit 与 V（在线 verifier 输入+输出 token/该半程请求数，含重试）。全程报告 S_valid。若 cosine feedback 无生成式 verifier，V 可为 0，但其 embedding/计算资源另计，不能据此称该反馈无成本。

## 10 指标、成本与日志契约

设 h_i 为 HIT 指示，y_i 为命中答案的有效性，z_i 为所有 served answers 的满意度；b_i 是同一请求无缓存生成的输入+输出 token 估计，B=Σb_i。miss 的 cache-validity y_i 设 0，但整体质量 z_i 仍判定。

| 指标 | 定义和分母 |
| --- | --- |
| H / HR | Σh_i；H/N |
| W / R_hit | Σh_i(1−y_i)；W/H，H=0 时 NA |
| WRP / VHR | W/N；Σh_i y_i/N |
| Q / Q0 | served / no-cache answer 满意比例，分母都是相同请求数 |
| S_valid | (Σh_i y_i b_i − T_extra)/B |
| S_gross | Σh_i b_i/B |
| S_cons | 1 − (T_gen + T_extra)/B；replay 的 T_gen=Σ(1−h_i)b_i |
| 历史 pair FPR | FP/(FP+TN)，不等于 R_hit |

正式结果使用 §7.3 的 Terra 参照总量估计，并明确 `evaluation_reference=ai_terra`；这些分子由 AI 标签定义，不冒充已知真实分子。三 order 汇总先累加 W/H/B 等原始总量再取比值，不能平均三个比率。

**b_i 的建议新口径**：使用冻结的共同 prompt/template，对 query+必要 context 的输入和完整实际 replay answer 输出做 tokenization；历史 1,024 token cap 只保留在历史 pair 表中。若主回放也需要截断，必须先统一实际返回文本和对应成本，并重新判定截断答案，不能用完整答案评分却只记 capped 输出成本。baseline/tokenizer 版本在正式运行前锁定。

T_extra 包括验证、额外分解、admission、更新、答案变换、hit 上生成、重试及方法专有准备的摊销。各角色互斥，不重复收费。方法准备的摊销 horizon 必须明确，建议主表按单条完整部署流 n_test 个请求摊销；三个随机 order 是三次重复实验，不能把重复次数当部署流量摊薄准备成本。共享 embedding、解析、索引和训练的时间/调用/内存另列；跨模型 token 总和是工作量度量，不能直接当同价货币或同等算力。

方法账本必须至少区分以下项目：

| 方法 | 专有线上成本与状态 |
| --- | --- |
| GPTCache / Filtered GPTCache / AttrSC | query encoding、属性提取、过滤/检索、写入和存储；无调用时才记生成式额外 token 为 0 |
| GenCache | codegen、validator、guard 的实际 LLM 调用、反思/重试、程序执行/超时、簇与程序存储、构建版本；HIT 上额外生成全部计费 |
| Cortex | 每次候选验证的输入/输出 token、失败/重试、验证时延；拒绝后仍计已用验证成本 |
| Krites | prefix 所有请求成本、static/dynamic 检索、灰区 verifier 和 promotion；不把 prefix 当免费 warmup |
| vCache | answer-cosine embedding 或 E7 LLM feedback、Bayesian fit、admission、重试；反馈与离线评价分开 |
| MVR-Cache-online | BGE token encoding、训练/monitor、optimizer steps、replay、segment/index 重建、观察重评分、model/index 内存及 GPU 时间 |

普通 replay miss 的 generation token 是反事实估计；在线 verifier/construction token 使用真实 receipt；离线 judge 与 Terra 初审/仲裁/工具成本单独报告、不计入 policy 的 T_extra。校准搜索成本也独立列出；若最终方法有训练/构建，冻结版本的一次构建成本属于方法准备。

每次 run 至少保存：

| 文件 | 必需内容 |
| --- | --- |
| `run_manifest.json` | dataset/split/order hash、revision/diff/untracked snapshot hash、方法变体与 representation、配置、随机数状态、模型/提示/tokenizer、容量/写入规则、硬件与服务设置 |
| `trace.jsonl` | event/request/source/conversation ID、顺序索引、候选 ID/分数/来源、gate 原因、HIT/MISS、served answer 引用、决策前状态 hash、反馈和状态更新 |
| `answers.parquet` | target context、实际文本和 hash、served_kind、程序/guard 版本及 source/exemplar 来源；保存不可变文本，hash 本身不足以支持 AI 审核 |
| `usage.jsonl` | call ID、event ID、模型、角色、input/output tokens、重试次数、状态、时间、异步归属、receipt 是否完整 |
| `checkpoints/` | 缓存/程序/static-dynamic/Bayesian 状态、MVR actor/calibrator/optimizer/replay/model-index、RNG、下一事件、已提交账本、pending calls；E5 另保留可重建 pre-state 的快照/增量 |
| `resources.jsonl` | lookup 分段时间、端到端决策 p50/p95 的原始样本、runner/service RSS、GPU 峰值、并发及服务状态 |
| `judgments.parquet` | 独立离线 verdict、rubric/judge 版本、理由、证据日期、π_i、A/B/C 判定及最终 Terra verdict、模型/会话/prompt/tool 身份；不供 policy 读取 |

中断时先完成或标记在途调用；只恢复已完整提交的事件。远程调用实际发生但 receipt 缺失的费用记 unknown/incomplete，不能记 0。所有 run 完成后需核对日志事件数、实际请求顺序、账本归属和未完成调用，再准许进入正式汇总。

## 11 论文图表与结果产物逐项对应

编号沿用原 PDF 作为定位标识，已删除原 Table X；保留的 paired replay 暂沿用 Table XI，论文重新编译时再自动编号。导出程序按 LaTeX label 定位，避免编号变化造成回填错误。下面九张表与一张图为服务器端拟生成的产物。

| 当前图表 | LaTeX label | 来源任务 | 必交产物与核对点 |
| --- | --- | --- | --- |
| Table II | `tab:input_audit` | 数据审计 | `input_audit.csv`；9 类请求状态与计数守恒 |
| Table III | `tab:challenge_slices` | E3 + 独立审计 | `challenge_slices.csv`；按 policy 区分概率 exposure 与挑战 V/I/U |
| Table IV | `tab:judge_audit` | E0/E2 + 审计 | `judge_audit.csv`；9 个顶层答案来源（8 方法+no-cache）、n、Agr_AI、FA_AI/FR_AI、U_T/U_J、C 路由/抽查改判率；均注明 Terra 参照 |
| Table V | `tab:proxy_shift` | E3/E4 | `proxy_shift.csv`；11 个 workload-policy 行（SemCache 8+Arena 3）、加权四格、U、Δrisk、Δcredit、两种 rank；proxy 不可定义处保留 NA/coverage |
| Table VI | `tab:stream_main` | E0/E2 | `stream_main.csv`；共同 no-cache + 24 个 method-target 行、representation、evaluation_reference、计数、Terra 风险/质量/收益及 status |
| Figure 3 | `fig:stream_frontier` | E2 | `stream_frontier.pdf` 与绘图源数据；x=R_hit、y=S_valid；最多 24 聚合点/72 逐 order 点及 95%区间，质量失败为空心点，MVR 使用独立形状标记 |
| Table VII | `tab:stream_ledger` | E2 | `stream_ledger.csv`；最多 72 个 operating-point/order 组，逐 model/role 的输入输出、准备/构建/训练/reindex、p50/p95、RSS/GPU 和 offline cost |
| Table VIII | `tab:attribute_changes` | E5 | `attribute_changes.csv`；4 规则，displaced 有效/无效计数与 token，含替代答案的净 credit/B |
| Table IX | `tab:feedback_factorial` | E7 | `feedback_factorial.csv`；4 配置的前后半 HR、risk、V 和全程 S_valid；逐 order 附表 |
| Table XI | `tab:paired_replay` | E4 | `paired_replay.csv`；3 配置 Hit%、FPR%、gross proxy credit/event |

表格空间不足以展示的 95% 区间、未决范围、逐 order 数据和分模型 ledger 必须出现在配套结果表/附录中，不能省略计算。Figure 3 另加 ε 参考线，风险失败点保留并与质量失败标记区分。

主表额外导出 `stream_main_shared_qwen.csv` 与 `method_variants.csv`：前者为同一结果中共享 Qwen 的七方法视图，后者列出八方法的上游/本地版本、表示、反馈、训练、写入和预算。无需新增结果图表编号；正文、附录或补充数据保留完整 24 个 method-target 行，不因版面删除负结果或高成本方法。

外部效度另生成 `external_validity.csv`：未筛选 Arena 源样本不按近邻选择；独立 workload 与主实验不共享来源。各自报告输入审计、分布、覆盖、R_hit、Q−Q0、S_valid 和成本。有效时间戳可用则增加原时间顺序；无有效时间戳明确标为随机回放，不伪造时间线。额外调参须在外部 workload 内另建 calibration/test，作为另一轨道。

## 12 执行顺序、预算与里程碑

| 阶段 | 工作 | 进入下一阶段的条件 | 可并行部分 |
| --- | --- | --- | --- |
| M0 | 服务器预检、同步指定版本、数据/Arena pair 档案盘点 | 所需数据可用、环境可复现、版本清单完整 | E4 Arena pair 归档核对 |
| M1 | 上下文恢复、资格审计、分组划分、AI rubric | eligibility/split 冻结；排除原因和 Q0 评价口径明确 | 独立 workload 准备 |
| M2 | 八方法 runner、反馈/程序/MVR 边界、账本/恢复、Terra 审核执行器和统计来源适配 | 八方法语义/计费/恢复与 MVR 验收通过；139 任务 AI pilot、隔离/证据/usage/恢复验收完成，签发新协议 acceptance | calibration 示例检验 AI rubric、挑战切片整理 |
| M3 | 校准网格、calibration Qwen/Terra/Llama 判定、正式 AI 预算与抽样设计 | 正式配额/联合 replicate 设计注册，每方法/目标配置冻结或明确无合格点 | E3/E4 固定轨迹准备；E7 固定配置开发验收 |
| M4 | E2 正式测试、E5/E6 属性诊断、E7 feedback 消融 | 所有轨迹完整、无漏记费用，测试配置未改动 | 硬件隔离时跨轨迹并行；盲审包分批生成 |
| M5 | Terra A/B 隔离盲审、C 仲裁/一致样本抽查、Llama 同样本复核 | 纳入/抽查概率、证据、未决、精度、AI 一致性和费用记录齐全 | E9 外部效度按预注册执行 |
| M6 | Terra 参照估计、paired/cluster 区间、跨模型敏感性、全部表图 | 冻结 trace 可重算，9 表 1 图及补充结果完整，明确没有人工金标准 | 论文结果文字与适用范围修订 |

答案初审和仲裁的计划人工标注工时为 0；预算改为本地 judge、Codex Terra 模型/工具用量、任务启动开销、重试、限流和存储。耗时与费用以 AI pilot 实测，订阅或 credits 用量单列；单价或 receipt 不可得时记缺测，不把 AI 费用记为 0。主要预算项如下：

本版 M=8，建议 K=12、上限 K=20。预算按下式计算：

```text
主测试事件数上限             = 8 × 3 × 3 × n_test = 72 × n_test
校准事件数                   = 8 × K × 3 × n_calibration
                              K=12: 288 × n_calibration
                              K=20: 480 × n_calibration
SemCache RQ1事件数            = 8 × 3 × n_semcache = 24 × n_semcache
外部效度事件数上限           = 8 × 3 × (n_external_1 + n_external_2)
反馈消融事件数上限           = 12 × n_test
属性完整流补充上限           = 12 × n_test（再扣除可复用轨迹）
vCache/MVR candidate反馈尝试  = 各轨迹有candidate的MISS数 × 实测平均尝试数
Cortex/Krites验证尝试         = 各自满足验证条件的事件数 × 实测平均尝试数
GenCache构建/验证/反思调用    = 按实际构建触发及每次反思/重试计数，不等同于MISS数
Qwen全量任务尝试数           = 全量唯一任务数 × Qwen实测平均尝试数
Llama复核任务尝试数          = 概率审核唯一任务数 × Llama实测平均尝试数
Terra初审任务执行数          = 2 × n_audit
Terra仲裁/抽查任务执行数     = n_disagree_or_U + n_agreement_QC
Terra任务执行数期望          = n_audit × [2 + d + q(1−d)]
                              d为分歧或任一路U的联合比例，q=.10
Terra模型/工具用量           = Σ所有任务全部尝试的实际模型usage与工具receipts
答案人工标注/仲裁工时       = 0
轨迹耗时                     = 互斥的 setup + serving + feedback + update
                              + 日志/检查点时间区间之和
```

调用数需按角色互斥记账；cosine embedding 与生成式 LLM 调用分别计数。程序执行/验证、训练/reindex 是 serving 或 update 等阶段内的归因子项，不能再叠加到已包含它们的墙时上；离线评分和队列等待另报。训练/程序执行/GPU 时间不能换算成虚构生成 token。三 order 的共同 no-cache 仍为 3n_test 事件和 3 倍单遍 B，不随方法数变成 24n_test。

以 d=.20、q=.10 作未实测的情景：139 个任务有 278 次 A/B 初审，仲裁/抽查后合计约 317 次 Terra 任务执行；每 1,000 个唯一任务约 2,280 次。一次 agent 任务可包含多次模型轮次和工具调用，这些数值不是 API 调用数或 token 预算。旧 6.0/10.7/19.9 人时只属于上一版人审假设，不能换算为 AI 耗时。正式任务数、token/credits 上限、并发和排期在 AI pilot 后注册；不安排全量任务直审 Terra，若以后改为全量 AI 审核须另列预算并在 test 前注册。

E2+E3+E6+E7+E9 的逻辑上限为 72+24+12+12+48=168 条；加 K=12 的校准为 456 条，加 K=20 的校准为 648 条。这些不是必须运行的独立轨迹数：相同冻结配置可按严格条件复用；无合格校准点保留 NA；历史审计、E0、E5 快照及 AI 审核任务不计入此数字。不同 workload 的请求数也不同，不能将轨迹数直接换成工时。

当前已完成的 vCache LLM-feedback seed42 旧协议流约 53.1 小时、42,212 次在线 judge 调用、约 9,150 万 token，只作为资源警示和 pilot 参考，不线性外推八方法预算。扩容后应重新规划概率 AI 审核分层和去重任务；方法数翻倍不意味着审计任务恰好翻倍，也不能把原固定样本量平均切给更多方法。

线上扫描随缓存增长，不能仅用前 100 条 pilot 的速度线性外推整条流。需在 calibration 中覆盖多个 cache size，拟合/分段估计搜索时间；远程服务吞吐也按独立测量窗口评估。时间排期取在线实验队列与离线 AI 审核队列两条路径中较长者，加上数据恢复、失败重跑及仲裁余量。

优先顺序为 M0→M1/M2→M3→M4→M5→M6。新增 GenCache、Cortex、Krites、MVR 已属于核心 baseline，不再按可选 P2 处理。M2 内可先以 GPTCache/Filtered/AttrSC 验证共同接口，再接入验证/程序方法及 MVR，但只完成前三者不算八方法主实验交付。八方法的环境、初始化、反馈及计费接口须在各自正式校准前验收；在线学习和代码构建较重的方法优先做小 pilot 识别瓶颈。

若预算不足，先减少真正可选的真实生成/额外容量扫描/额外变体，随后在冻结前统一减少所有方法的候选预算；主轨容量 1000 和已分配淘汰策略继续适用。不能因方法慢或结果差而静默删去已承诺 baseline，也不能降低独立审计要求。实际未完成的方法保留 INCOMPLETE/NA，不用旧代理结果填表。

## 13 最终验收与服务器交接

第一批任务：冻结 Linux checkout/依赖/模型身份；完成 context、eligibility 与 group split；在 streaming v2 基础上增加 Filtered GPTCache、新评价契约和八方法账本；验收 GenCache 实际输出、Cortex/Krites 信息边界、MVR 原生表示/训练环境与状态恢复；完成 calibration pilot，再冻结参数网格、Terra 审核协议及 AI token/工具/墙时预算。随后提交新协议长任务，既有暂停 campaign 不自动恢复。

最终结果包应同时满足：

- 9 张结果表与 1 张结果图都有来源明确的产物；没有完成的数据保持 NA/未完成状态，不填虚构数值。
- 七个 baseline + AttrSC 共八方法身份明确；no-cache 单列；主表保留 24 个 method-target 位置及状态。
- 校准/test 源会话隔离，三个顺序每个请求恰好出现一次，所有方法的 N/B 基准对齐。
- MVR 原生 BGE 例外、在线从零训练和共享 Qwen 七方法子集明确；不把八系统比较称为完全统一 encoder 的策略比较。
- GenCache 评分实际程序输出；无 source-class 的输出不借 exemplar 造 proxy；prefix、构建、验证、训练和 reindex 全计费。
- 42,580-query 选择总体、513,986 directed pair events 和外部验证总体各自保留分母。
- 主排名仅针对 TEST_PASS 的冻结配置；零命中、校准无解、test 失败、成本或审计不完整均保留记录。
- A/B 隔离 Terra 盲审、C 仲裁/一致样本抽查、抽样概率、Terra 参照估计、第二 judge、95% 区间和未决范围齐全；同模型一致性不作为正确性证明。
- 在线 feedback 与离线评价隔离，所有实际返回答案和证据可追溯，MISS 前无答案泄漏。
- 账本按模型/角色/输入输出分开，异步/重试/准备成本不漏记，replay 估计和实测 usage 清楚区分。
- 属性诊断包含替代答案，feedback 四配置均重新顺序运行；旧 threshold-cold-start 分支不冒充 Bayesian m=0。
- 历史数字不作为新协议结果；外部效度结果单独报告；结论不超出 replay、选取总体和当前容量设置。
- 结果统一注明 `evaluation_reference=ai_terra`，披露全程无人工金标准；区间与达标仅针对冻结 AI 协议，不宣称已控制真实部署风险。
- 在 Linux 上从冻结日志重新生成汇总和图表，结果一致；交付 config、manifest、依赖锁、代码补丁、评估实现和运行说明。

## 依据与版本记录

- 本修订源文件：原附件 `experiment_plan_linux.md`；方法范围由用户明确确认为七个 baseline 加 AttrSC，共八种。保留原附件作为版本来源。
- 2026-11-06 用户指定以 Codex GPT-6.1 Terra 全部代替人审；本版据此替换审核、预算、启动门槛及图表术语，保留八方法和校准/test 隔离。执行细则见 [AI 审核协议](attrsc-lmarena-codex-terra-ai-audit-v2.md)，模型标识依据 [OpenAI Docs：Models](https://learn.chatgpt.com/docs/models)。
- Linux 实现依据：`benchmarks/lmarena_stream/adapters/caches.py`、`adapters/vcache.py`、`adapters/mvr.py`、`adapters/mvr_native.py`、`adapters/mvr_replay.py`、`configs/attrsc_lmarena_streaming_v2.json`；只借用实现和参考参数，不沿用旧 hindsight 评价协议。
- 本机状态依据：`results/attrsc_lmarena_streaming_v2/p5_formal/PAUSED.md`、`results/vcache_llm_judge_seed42_20261028_formal/result.json`、`hit-audit-summary.json`；这是旧实验状态，不是本版新结果。
- 以下论文 hash 和本地源码路径为原附件记录，说明原计划的论文版本；本修订未改写这些论文文件，八方法范围、表示例外及 AI-only 评价口径仍需同步到论文。

- [指定会话 修改实验部分并添加结果占位符](codex://threads/01a1a6b1-5e73-7052-beaa-a006c7bbe6ae)。
- 当前论文：`main.pdf`，第 II–IV 节协议及第 V 节实验；实验表图位于 PDF 第 6–9 页。SHA-256：`7d4dbebad58619ebcc622ef5990423f054552701b10614d164cb615c0bab16ed`。
- 实验源码：`content/experiment.tex`，SHA-256：`92158c2582c49c2a6834031c4a64297cae21f1f7a9f3ede42fdb5779fcd48bd9`。配套要求来自 `content/benchmark.tex`、`content/preliminary.tex`、`content/method.tex`。
- 历史证据入口：`docs/evidence/revision_20261031.json`。该文件记录归档来源和局限，不是本次重新运行的实验日志。
- 论文仓库基准 HEAD：`4adf43d2f1b6bce47b33e28270a3ff13d1637163`；编制时 `content/experiment.tex` 与 `main.tex` 已有未提交修改，因此以以上当前文件 hash 标识论文版本。
- 原附件实现核查入口：`/Users/fergusj/Documents/AttrSC/pyproject.toml`、旧 Track-B、SemCache pilot 与 vCache wrapper；本版的工程状态以已核查的 `/root/AttrSC` streaming v2 为准。此次仅更新计划文档，不修改运行代码、模型环境或实验进程。

