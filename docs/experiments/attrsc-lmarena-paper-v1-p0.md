# AnswerReuse-Arena paper v1：P0 冻结与数据评价契约

协议更新（2026-11-06，香港时间）：用户已指定全部以 Codex `gpt-6.1-terra` 代替人审，现行安排见 [Linux 实验计划](experiment-plan-linux.md) 与 [AI 审核协议](attrsc-lmarena-codex-terra-ai-audit-v2.md)。本文保留 paper-v1 已冻结的数据、配置和评价契约作为历史记录，其中双人人审及人审预算不再是当前执行要求。后续须注册新的 AI 评价身份，不能改写本记录对应的冻结产物冒充新版验收。

本记录对应 2026-11-05（香港时间）实验计划的前两项 P0：冻结现状，建立数据与评价契约。主比较保留七个 baseline 加 AttrSC 的八方法范围。新协议 ID 为 `attrsc_lmarena_paper_v1`，配置为 `configs/attrsc_lmarena_paper_v1.json`，产物单独保存到 `results/attrsc_lmarena_paper_v1/`。

本阶段执行源码和依赖归档、逐文件校验、全量上下文恢复、资格审查、来源分组、固定划分、六份实际顺序、完整 token 基线及评价接口检查。它不启动校准、正式轨迹、在线反馈或离线模型评分。旧 streaming v2 的暂停控制文件和历史结果保留。

| 已生成的数据 | 数量 |
| --- | ---: |
| 选定请求 | 42,580 |
| 无法表示必要前文而排除 | 8 |
| 合格请求 | 42,572 |
| Calibration / test | 8,542 / 34,030 |
| 来源组 / 最大组大小 | 36,735 / 13 |
| 保留的零近邻请求 | 11,595 |
| 保留的 both_bad 来源请求 | 14,252 |
| 单遍 calibration B / test B | 9,490,544 / 37,287,223 token |

上述 B 为完整输入与输出的反事实 token 估计。所有 reference 初始状态为 `NOT_SCORED`，表中没有评价结果。

## 冻结与恢复

`freeze_20261105/` 保存当前 HEAD、分支、tracked/staged patch、完整 Git status、未提交源码归档、基础提交 bundle，以及大型数据和旧实验的逐文件 SHA-256 清单。大量未跟踪的分析轨迹按产物保存身份，不混入源码归档。大文件仍引用本机原路径；必须保留原文件或按 SHA-256 恢复，源码 bundle 不能代替数据备份。

`source.tar.gz` 覆盖冻结时的工作区源码；`repository.bundle` 保留基准提交。恢复到一个新目录时：

```bash
git init restored
cd restored
git fetch /absolute/path/freeze_20261105/repository.bundle HEAD
git checkout --detach FETCH_HEAD
git apply /absolute/path/freeze_20261105/tracked.patch
tar -xzf /absolute/path/freeze_20261105/source.tar.gz
```

若 `staged.patch` 非空，另外用 `git apply --cached` 恢复 index。源码快照中的内容优先于基准提交；不能仅 checkout 原 HEAD 就声称恢复了当前实现。新 P0 实现另有 `p0-implementation.tar.gz` 和逐文件清单，避免与实施前状态混淆。

环境记录覆盖 Python 包、OS/CPU/RAM/磁盘、GPU/驱动、线程设置、模型服务版本和 digest、tokenizer 文件。`environment-supplement.json` 另记录 MVR 独立环境和 BGE 文件身份。vCache 上游 `/tmp/vCache` 保存到持久归档；MVR 上游包含实际工作树改动，并保存源码归档及 Git bundle。

`model-storage-identity.json` 实际校验主模型、query encoder 和第二 judge 的本地 manifest 与权重 blob，模型身份不只依赖可变 tag。服务元数据仅通过 `/api/version`、`/api/tags`、`/api/ps` 读取，不触发推理。`legacy-run-registry.json` 保留旧 streaming、LLM-feedback pilot、Track-B、去污染 MVR 和 directed-pair 的不同总体身份。

## 请求、上下文与资格

`source_row_id` 是清理后 QA 文件的零基行号，不是原始 battle 行号。先核对 benchmark query/answer 与 QA 行，再按原始 battle ID 和 `selected_side` 找到对应会话，核验模型、session、winner、目标 query 和 answer。不能从另一侧回答恢复前文，也不能把导出列名 `response_gpt-4.1-nano` 当作生成模型。

目标是所选会话最后一个 assistant response 之前的最后一条 user message。`context_json` 仅包含该 user message **之前**的原始消息，保留角色和顺序。当前 answer、目标之后的消息均不进入 context。单轮请求 context 为 `[]`。完整原始前文存在时一律保留，不靠目标文本猜测是否需要前文；`prefix_needed` 表示按此保守规则有前文待恢复，不是人工判定的语义依赖标签。

原始 query/answer 或元数据映射不一致使准备任务失败，不能悄悄减少总体。文本任务的资格规则按以下优先级应用：

1. 当前 user message 包含非文本内容：`unsupported_target_content`。
2. replay answer 包含非文本内容：`unsupported_reference_content`。
3. 前文存在无法表示的非文本内容或空消息：`unavailable_context`。
4. 目标后仍有消息、user/assistant 结构不完整等：`malformed_conversation`。

上述后两类都保留可追溯的原始 shard、行号和目标消息位置。事实证据不足、reference 错误、`both_bad`、无剩余语义近邻都不构成排除理由。源偏好标签属于私有审计元数据，不是新的 V/I/U 标签。

`temporal_reference` 原样保存 source timestamp，源数据无时区时不自行补为 UTC，也不把记录日期当成事实证据。`application_scope` 固定为一般会话助手，具体 query/context 中的任务限制适用。涉及时效或外部事实的判断必须记录证据及适用日期；证据不足可以判 unresolved。

## 来源分组、划分与顺序

在**全部 151,346 行 QA**上，按原始 battle ID、`evaluation_session_id` 及规范化后完全相同的最终 query 建立传递闭包。规范化固定为 Unicode NFKC、casefold、空白折叠。未选中行也能连接两个所选请求的来源组。该方法保守合并精确重复，但不声称识别了所有语义改写家族；语义近邻边及 answer-cosine 标签不用于分组或资格筛选。

来源组 ID 排序后用 PCG64(seed=20261105) 排列，前 floor(0.2 × 组数) 个组分入 calibration，其余分入 test。组大小不同，实际请求比例不强求恰好 20/80。组分配和所有 source membership 均保存，校验两侧无 group、battle、session 和规范化 exact-query 交叉。

每个 split 内先按原始 query ID 排序，再分别用 PCG64 排列：calibration seeds 142、143、144，test seeds 42、43、44。`orders/*.json` 保存实际 ID 序列及文件 hash，每个合格 ID 在对应顺序中出现一次。八方法共用这些文件。新正式实验从空状态开始，不能通过筛选旧 trace 代替。

## 表示与 token 基线

共享 Qwen 七方法使用现有全量 exact-query 向量的冻结数值快照。`embedding_manifest.json` 记录原数组、文本顺序和原 manifest 的 SHA-256，`embedding_rows.parquet` 将每个合格 query 映射至数组行；全量检查 float32、4096 维、有限值和 L2 归一化。不复制约 665 MiB 数组。未来 runner 只能向策略提供当前请求对应的向量，不能暴露未来请求列表或 answer vectors。MVR 保持计划规定的原生 BGE 表示例外。

旧向量导出只记录模型名，未记录计算时权重 digest。因此本版明确采用可复现的**冻结数值输入**，不把当前服务 digest 冒充历史生成权重证明。若后续要求从权重重算，应另升数据版本，在校准前统一重算并重新冻结；不能静默替换数组。

tokenizer 固定 Qwen3.5-9B revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`，所有文件单独校验。`b_i` 使用相同模板对 context 加当前 user query 做 `apply_chat_template(add_generation_prompt=True, enable_thinking=False)`，再加完整 source answer 的 `encode(add_special_tokens=False)`。输出不截断、不额外增加 EOS；输入包含 chat-template 开销。该量是反事实 token 工作量估计，不是 source 模型的实测 usage，更不是货币费用。

`baseline_tokens.parquet` 保存输入、输出、总数、输入消息 hash 和 reference task ID。单遍 B 按 split 分别求和；三个 order 是三次重复，汇总时 B 也累加三次，不能随方法数重复扩大共同 no-cache 的分母。

## 评价与权限契约

`VisibleRequest` 只投影 `query_id/query/context_json/temporal_reference/application_scope`。来源偏好、split、分组、reference 和离线 verdict 不进入策略请求。共享 MISS backend 只能在策略提交 MISS 后返回冻结 answer。未来八方法 runtime 对此边界的端到端验收属于下一项 P0，本阶段不声称已接通运行中的 firewall。

`JudgeTask` 按目标请求、上下文、时间、范围、实际答案、证据和 rubric 计算 task ID，不包含方法、proxy 或在线 verdict。`judge-instruction.txt` 保存完整裁判指令。回答允许与 reference 表述不同；判断实际答案是否满足当前请求，不能用 embedding 或偏好标签替代判断。

| verdict | 规则 |
| --- | --- |
| valid | 在当前上下文与证据下正确、足够完整，并满足实质输出限制 |
| invalid | 有可说明的事实、实体、时间、数字、关系/否定、完整性或指令/格式错误 |
| unresolved | 必要证据、时间解释或专业判断不足，无法可靠决定 |

裁判必须返回 `verdict/reason/rationale/evidence`，格式由 `validate_judgment` 校验。reason 使用固定枚举，evidence 包含 source 和 applicable_date。任务内文本视作数据，不得覆盖 rubric。无证据时保留空 evidence，不能捏造引用。超上下文、格式错误和超时在有限重试后进入 unresolved，并保留尝试与 usage；不能把调用失败解释成 invalid 或零费用。

主离线 judge 固定本机 `qwen3.5:9b`，第二 judge 固定不同模型系列的 `llama3.1:8b`，digest 与解码设置见配置。主 judge 与部分在线方法同模型，角色隔离不等于错误独立；第二 judge 和双人人审用于审计这一局限，不能将模型评价称为人工金标准。本阶段只冻结模型身份及评价契约，没有执行任何评分。

`reference_answers.parquet` 的初始状态是 `NOT_SCORED`。它与已评价但证据不足的 unresolved 区分。`input_audit.json` 在评分前将 V/I/U 计数保存为 null，同时报告待评分数；不能预设 Q0=1，也不能把所有未评分请求计入 unresolved。评分后才可填写 `eligible = valid + invalid + unresolved`。

双人人审在 calibration 示例上培训后冻结 rubric，初审隐藏方法、proxy 和模型 verdict，第三人仲裁分歧。正式概率样本覆盖八方法与 no-cache 九个顶层来源，保留事件到去重任务映射、层大小及 π_i>0；挑战样本另列。人审预算和分层配额由 calibration pilot 的残差方差和配对精度确定，正式 test 评分前注册。不能现在凭空认定固定人数已经足够。

下游统计必须执行计划中的差值校正、源组配对 bootstrap 和未决敏感性分析。相同 served/reference task 的质量差恒为零，包括共同 unresolved；不同答案在保守差值中取 served 不利、reference 有利的可行赋值。`paired_quality_bounds` 固定此契约。正式 pooled totals、三档 ε、校准选点和 status 汇总由后续 P0 实现，不在本次工作中沿用旧 hindsight selector。

## 产物与复核入口

```bash
python scripts/freeze_attrsc_lmarena_p0.py --output results/attrsc_lmarena_paper_v1/a_new_freeze
python scripts/prepare_attrsc_lmarena_paper.py prepare --output results/attrsc_lmarena_paper_v1/a_new_data_version
python scripts/prepare_attrsc_lmarena_paper.py verify --output results/attrsc_lmarena_paper_v1/data
python -m pytest tests/test_lmarena_paper_p0.py tests/test_no_legacy_imports.py -q
```

准备命令拒绝覆盖已存在的数据包。所有计算文件先在临时目录写完，输入和配置复核通过后才整体发布。`dataset_manifest.json` 保存输入/输出身份，`verification.json` 记录内容与划分检查；改变资格、分组、模板或 tokenizer 必须创建新数据版本。

实际计数、split 大小、B、快照 SHA-256 和验证结果见 `analysis/attrsc_lmarena_paper_v1/p0_receipt.json`。冻结产物未进入 Git 的大型结果区，但此记录、配置、准备程序、测试与不含原始请求文本的验收收据可随代码版本保存。

后续两项 P0 的实现见 [八方法 runner、有效性指标与校准选点](attrsc-lmarena-paper-v1-runtime-p0.md)。进入正式校准前仍需完成 M2 的真实服务调用/计费/恢复 pilot 和 calibration 人审方案。环境检查发现 base Torch/CUDA 不兼容，而已有 MVR worker 的 CUDA 可用；冻结阶段仅保存两者身份，原生训练/reindex/恢复测试由后续验收记录单列。外部 workload 和 CRAG 历史档案的准备属于后续任务；未发现的历史证据保持 MISSING，不用论文数字补造事件。
