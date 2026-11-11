# AnswerReuse-Arena calibration pilot 与预算

协议更新（2026-11-06，香港时间）：用户已指定全部以 Codex `gpt-6.1-terra` 代替人审，执行安排见 [现行实验计划](experiment-plan-linux.md) 和 [AI 审核协议](attrsc-lmarena-codex-terra-ai-audit-v2.md)。本文及结果目录仍保留旧 pilot 的真实状态和人审工时假设；它们不是当前 AI 预算或新版完成证明。后续在新目录重新导出 139 个任务供 Terra A/B/C 审核，实测模型/工具用量与耗时后再冻结正式配额；不再以真实双人人审作为启动门槛。

本任务执行八方法的 calibration 工程 pilot，并生成计算、存储、离线判定与人审预算。实时状态与结果放在 `results/attrsc_lmarena_paper_v1/p1_pilot_20261105_v2/`。本文记录执行约定；工程 pilot 完成以该目录的 `completion-status.json` 和 `REPORT.md` 为准，不以本说明文件作为完成证明。

2026 年 11 月 5 日 21:10（香港时间），八方法各完成 calibration seed 142 的前 1,000 条，共 8,000 个事件，账本完整。MVR 完成四次真实 actor/calibrator 更新与同步 reindex，model/index version 均为 4；训练达到 epoch cap 的记录保留，不能描述为已收敛。四档缓存规模诊断、两模型对同一 64 个实际答案任务的判定、预算汇总和产物 hash 核验均已完成。完成状态为 `ENGINEERING_FINISHED_HUMANS_PENDING`，正式 calibration/test 尚未启动。

## 执行范围

- 方法：GPTCache、Filtered GPTCache、GenCache、Cortex、Krites、vCache、MVR-Cache-online、AttrSC。
- 仅使用冻结 calibration：8,542 个请求，seed 142，参考配置均来自现有 12 候选网格。工程检查点为 100、600、1,000；不会进入正式选点。
- 每条流从空状态开始，在检查点恢复同一流；恢复前缀不重复计为新事件。生成式调用与 embedding 的所有实际尝试保留原始收据。
- 每两秒记录 runner/service RSS、整卡显存与利用率、RAM 和磁盘余量；GPU 数值是共享服务下的采样观测，不能当成精确独占峰值。
- 主 pilot 完成后，另做 calibration all-admit 缓存的 100/1,000/4,000/8,542 条目只读诊断，覆盖扫描增长；测试集 34,030 条目的规模仍属于外推。
- 若参考配置未触发 GenCache 合成，单列一个从 calibration query 邻域选择的构建检查。该有偏顺序只检查构建路径和计费，不估计总体调用率，也不进入概率审计。
- 导出去重实际答案与事件映射，按方法/HIT/MISS 和共同 no-cache 独立分层 SRS 后取并集，保存真实联合纳入概率。两份盲审文件隐藏方法、proxy 和模型 verdict。
- 同一份最多 64 个实际答案任务用于主/第二 judge 的工程费用测量，结果与在线策略隔离；不会将模型判定当成人工金标准。

注册 ID 为 `d1fd759922b75ef9402563dcec923be30ef2bdd4f7e80fc3501a07d1e6f45837`，位于当前 pilot 目录的 `registration.json`。其数据身份继承 P0 冻结版本。generation 服务显式使用 6388，embedding 使用 6389；第二 judge 使用 6390。三个服务共享一张 V100，轨迹保持串行。

## 预算口径

K=12 时，校准为 288 条、2,460,096 个事件；主测试最多 72 条、2,450,160 个事件。同一校准轨迹服务三个 ε，不额外乘三；共同 no-cache 的三遍测试基准为 102,090 个事件。

本轮子进程的累计实际墙时为 11,118 秒，约 3.09 小时。在线生成式调用 92 次，两个离线 judge 分别 68/64 次（均完成 64 个任务），合计 224 次、350,319 个生成模型输入/输出 token；4977 次答案 embedding 调用另计 3,903,982 个实测输入 token。生成式与 embedding 的未知 usage 均为零。

参考配置、单 seed 的当前实现机械外推：K=12 校准加主测试上限约 8,771 计算小时、676.3 GiB 存储规划，明显超过约 91 GiB 的现有磁盘余量。它不是冻结的排期或容量保证：不同网格与 seed 未测，完整 test 是 1,000 条前缀的 34 倍外推。现有逐事件完整状态哈希和重复 checkpoint 需要先优化，再按相同 calibration 协议复测。仅减少候选数不能据此认定已解决所有测试轨迹的存储需求。

实测在第 600–999 个请求，GPTCache 平均状态哈希为 .156 秒、在线步骤为 .012 秒；AttrSC 分别为 .314/.110 秒。这说明当前审计实现对预算的影响很大，不能将其视为缓存匹配算法本身的部署延迟。上述区间均直接来自 pilot trace，不代表更大缓存或正式 workload 的实测速度。

最终 `budget.json` / `budget.csv` 记录逐方法实测值、分段 lookup/update/hash 时间、在线 LLM/embedding 成本、配置与 seed 覆盖、外推倍率和存储假设。时间外推区分本地随缓存增长的工作与已经包含在 serving/update 中的模型调用、训练和 reindex，不重复相加。存储根据三个阶段拟合固定状态与请求增长，避免把 MVR 固定权重按请求数重复放大；另计最终导出和 30% 规划余量。其余配置、重复启动、队列、重跑、离线判定与人审另报。

前 100 条中 GenCache/Cortex/Krites 尚无生成式调用，不能把它们的全网格预算记为零。历史冻结 query embedding 没有原始计算时间收据，部署编码延迟和准备费用保持缺测。机器与人工单价尚未给定，货币预算不填零。

用户确认先采用人审工时情景预算，人员和工时上限尚未确定：

| 每人每任务假设耗时 | 每 1,000 个唯一任务的双人初审 | 仲裁假设追加工时 | 合计 |
| --- | ---: | ---: | ---: |
| 1 分钟 | 33.3 人时 | 10 人时 | 43.3 人时 |
| 2 分钟 | 66.7 人时 | 10 人时 | 76.7 人时 |
| 4 分钟 | 133.3 人时 | 10 人时 | 143.3 人时 |

仲裁情景假设为 20% 分歧、每项 3 分钟。培训、证据查询、非响应、返工和协调时间另计。上述数值不是实测效率。

实际已导出 1,054 个去重任务的 pilot 抽样框及 139 个盲审任务。对这 139 个任务，上述三档双人初审加仲裁情景约为 6.0/10.7/19.9 人时；真实人工审阅尚未开始，正式精度预算仍待残差与耗时数据。

风险规划尺度：独立二项近似 p=.01，95% 区间半宽 .005/.003 时约需 1,522/4,226 个独立 HIT。配对质量半宽 .005，在假设差值方差 .01/.05/.10 时约需 1,537/7,684/15,367 个独立配对。这些不是正式置信区间，也不能直接均分给 24 个报告点。真实人审残差、来源成簇、任务重叠、有限总体及未决比例到齐后，再确定各层配额和联合 replicate weights；风险和质量取更严格的预算。

## 检查发现与边界

1. 已修复 runner 将 HF blob 父目录当成 tokenizer 目录的问题，改为从具名 snapshot 读取并逐文件校验冻结身份。原失败记录保留，新实现使用新注册与目录。
2. 汇总脚本曾用 `str.splitlines()` 读取 JSONL，将答案中的 Unicode NEL 拆成多条记录；已改为按物理 LF 读取，并测试 Unicode NEL/LS/PS 与未提交尾部。恢复保留现有缓存和费用。工程 judge 输入采用 ASCII JSON 转义，解码后的实际文本和 task hash 保持不变。
3. 现有完整流导出/正式分析的若干 JSONL 读取入口也使用 `splitlines()`。本 pilot 停在 1,000/8,542，未进入全量完成导出；正式全流启动前须统一修复这些入口，并重新注册实现。这项风险保留在后续启动条件中，不能将本次前缀检查当作完整流导出验收。
4. 当前没有真实双人人审，不能填写残差方差、人工标注速度、校正精度或最终人审配额。没有签发正式 M2 acceptance，也没有启动正式 calibration/test，旧 streaming campaign 保持暂停。

## 运行与复核

```bash
python scripts/pilot_attrsc_lmarena_paper.py run \
  --registration results/attrsc_lmarena_paper_v1/p1_pilot_20261105_v2/registration.json

python scripts/finish_attrsc_lmarena_pilot.py \
  --output results/attrsc_lmarena_paper_v1/p1_pilot_20261105_v2 --wait
```

supervisor、finisher 的 PID 和日志均保存在结果目录。本轮流程已经结束，不需要重复启动；上述命令仅用于检查后的恢复。每个运行目录有独占锁；错误与未知 usage 不会变成合格的零费用结果。

实时文件为 `status.json`、`pilot-summary.json`、`pilot-supervisor.log` 和 `completion-status.json`。全部工程流程结束后，`REPORT.md` 汇总实测值和预算，`completion-receipt.json` 绑定关键产物身份。人审文件位于 `audit/`。相关基础回归与新增预算/Unicode 回归的 JUnit 记录位于同一结果目录。
