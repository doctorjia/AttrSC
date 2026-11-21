# AnswerReuse-Arena：八方法 calibration 统一资源与步数预算

用户要求给 AnswerReuse-Arena 中每个方法的 calibration 设置相同资源与上限，并明确：“不需要指定轨迹的具体限时，用步数代替即可。”本修订沿用之前讨论的训练步单位，不新增小时数或墙时 deadline，不改变 calibration/test 划分、方法名称或候选配置。

## 已设置的共同额度

GPTCache、Filtered GPTCache、GenCache、Cortex、Krites、Reference vCache、MVR-cache-online、AttrSC 共用一个 `calibration_budget` 配置。

| 项目 | 所有方法的共同规则 |
| --- | --- |
| 计数单位 | native NN optimizer step，即原生神经网络优化器的一次更新 |
| 每次训练更新 | 最多 128 步；剩余额度不足时进一步缩小本次上限 |
| 每条 calibration 轨迹 | 累计最多 4,096 步，失败及恢复后的重算也占用额度 |
| 每方法整个 calibration 网格 | 12 配置 × 3 顺序，各有独立的 4,096 步额度，合计最多 147,456 步；轨迹间不转移余额 |
| 没有这类训练的方法 | 实际消耗 0 步，不把请求处理、Bayesian fitting、embedding 或 LLM 调用换算成 NN optimizer step |
| 请求数量 | 每条完整处理 8,542 请求，达到训练上限后继续缓存回放 |
| 资源池 | 沿用现有计划：同一台服务器，1 × V100 32 GB、8 vCPU、约 38 GiB 主存；本地模型服务也包含在资源池内 |
| 并发 | 一次一条轨迹，轨迹内严格顺序；数值库线程数统一为 1 |
| 墙时 | 不设此次新增的小时上限，实际耗时仍计量与报告 |

此处的 4,096 是训练步数，不是把 calibration 截为 4,096 请求，也不是将 36 条轨迹合并成一个 4,096 步池。相同训练额度和硬件机会不代表相同运行时间、FLOPs、显存实际用量或 API 金额。未使用的额度不强制耗尽。

## MVR 达限后的行为

保留 MVR-cache-online 名称、原生 BGE 表示、首次 64 个已获得 pair 后更新、此后每 256 个新 pair 更新、10,000-pair reservoir、既有历史 pair 的 train/monitor 规则、FP32、batch=8、梯度累积=2、lr=1e-4 及 20 epoch/plateau 停止条件。仅在 calibration 将单次 NN 更新上限从 2,000 改为 128，并增加每条轨迹累计 4,096 的上限。

本次更新拿到的额度为 `min(128, 本轨迹剩余步数)`。若产生新模型，仍须完成匹配的 segment/index 重建和原子发布。额度耗尽后不再训练 actor/calibrator；继续使用最后成功发布的模型，执行后续请求、cache admission/eviction、反馈收集与原有 Bayesian gate 行为。NN 额度不限制 Bayesian fitting 的迭代，也不能将后者混进 NN 步数账本。

实际 optimizer steps 与停止原因记入训练审核；达到上限不表示已经收敛。固定预算下的最终模型可以参加评价，仍需跑完整轨迹及既有校准审核。

## 恢复和计量

模型 checkpoint 保存已执行的 NN 步数。另设独立于 checkpoint 的物理额度账本，绑定 run identity；每次训练前预留本次最多可用步数，正常完成或已知失败后按实际步数结算、归还未用部分。重建索引失败不会退回已经执行的训练步数。

若进程崩溃而无法确定实际步数，恢复时保守保留该次未结算预留额度，并单列 unknown reservation，不将其伪称为实际完成的 optimizer steps。模型回滚、重试和重启均不能重置物理余额；缺失或身份不匹配的账本拒绝续跑。未知消耗仍使完整计费门槛不通过。

所有方法继续报告原有的墙时、CPU/GPU/内存观测、embedding、模型调用/tokens、失败重试、索引维护和校准评价成本。此次不把不同类型的计算重新定义成统一“步”，也不更换已注册在线模型。

## 数据、选点和测试

数据仍为 calibration 8,542、test 34,030；calibration seeds 142/143/144、test seeds 42/43/44。八方法仍各 12 个配置，共 288 条校准轨迹；容量 1000、既定淘汰策略、三个风险目标和质量门槛不变。

训练额度用尽本身不使完整轨迹无效。轨迹仍处理全部请求，并经过既有独立审核和完整计费后才能选点。若实际缺请求、候选、seed、审核或计费，选点仍为 `INCOMPLETE`；不能当成 `NO_CALIBRATION_FEASIBLE_POINT`，也不能临时从不完整网格挑最好结果。

此次共同预算只作用于 calibration。配置中的常规 MVR training 保留原值，runtime 按 split 解析有效选项；test 不继承 calibration 学到的权重，也不因这次配置追加而改变既有训练上限。

## 文件与执行状态

公共预算定义和校验在 `benchmarks/lmarena_paper/calibration_budget.py`，默认实验配置在 `configs/attrsc_lmarena_paper_runtime_v1.json`。`scripts/prepare_attrsc_calibration_budget.py` 将当前八方法计划及注册绑定到独立修订，导出派生 `runtime-config.json`；原计划、注册、frozen source、候选 job 和历史结果不覆盖。

当前容量版的具体修订为 [calibration-budget.json](../../results/attrsc_lmarena_paper_ai_audit_v2_capacity1000_v1/resource-budget-amendments/20261113-steps-v1/calibration-budget.json)，对应 [派生运行配置](../../results/attrsc_lmarena_paper_ai_audit_v2_capacity1000_v1/resource-budget-amendments/20261113-steps-v1/runtime-config.json)。当前 `status.json` 已关联两份文件，并保留原八方法计划身份。

步数控制接入当前 runner，并以 CPU fixture 检查更新、耗尽、失败及恢复。2026-11-13 收到明确启动指令后，已启动 [后台执行链](../../results/attrsc_lmarena_paper_ai_audit_v2_capacity1000_v1/launches/20261113-steps-v1/detached-launch.json)：创建新源码冻结和注册，执行真实资源、native GPU、完整回放、八方法探针、计费、恢复和归档验收，通过后自动启动 288 条正式 calibration。新增验收项为 `calibration_step_budget` 和 `shared_calibration_resources`。旧验收不能证明新增预算已在真实 GPU 和模型服务上生效。

资源验收检查实际八核 CPU affinity、唯一 V100 32 GiB、整机主存、无 swap、本地服务归属及冻结模型身份；共享文件锁保证本执行链一次分配一条轨迹。此处采用整机物理资源池，不宣称设置了独立 cgroup 或每进程主存限额。正式控制器在每次 attempt 启动前重新采样资源，并核对验收的 GPU UUID。

当前真实阶段、注册、日志和 PID 以 [status.json](../../results/attrsc_lmarena_paper_ai_audit_v2_capacity1000_v1/status.json) 和 [campaign-stages.json](../../results/attrsc_lmarena_paper_ai_audit_v2_capacity1000_v1/campaign-stages.json) 为准。启动 M2 不等于已开始正式校准；只有实际 formal worker 启动后才设置 `formal_calibration_started=true`。现有监控继续使用；历史终止任务不会恢复，test 和 calibration 评价/选点不由此启动器自动执行。

## 2026-11-19 GPU 进程归属修复

旧预检直接比较 NVML 的宿主机 PID 和容器进程树的 PID，导致已加载的合法 Ollama 模型被判为外部任务。修订后仍保留同一 PID 视图下的直接核验；在 PID 不同的场景，要求完整的 GPU 设备文件持有者清单全部属于已登记服务、每个 GPU 驻留模型对应一个独立的 Ollama CUDA runner，且这些 runner 的数量与全局 NVML compute process 清单完全相等。再采样一次核对 driver PID、runner 创建时间和模型身份均稳定。该证据证明清单完整覆盖，不声称获得了单个宿主机 PID 与容器 PID 的映射；缺失证据、额外任务或不稳定采样均拒绝放行。

启动链新增 `M2_LOADED_MODEL_RESOURCES`：记录本地模型加载探针，在生成模型与 embedding 模型同时驻留时重新验收，然后才签发新验收并启动正式队列。工程探针与正式轨迹分开记账。八方法、数据、候选网格、128/4096 步数预算和 test 规则均不变。

修复版本使用独立目录 [capacity1000_gpu_identity_20261119_v2](../../results/attrsc_lmarena_paper_ai_audit_v2_capacity1000_gpu_identity_20261119_v2/status.json)，保留旧目录的失败日志和验收证据。11 月 15 日已停止的定时监控保持停止。

2026-11-20 00:30（香港时间）正式 calibration 已实际启动：新七类 M2 验收全部通过，控制器 PID 为 `2989178`，首条 GPTCache worker PID 为 `2989187`。首条轨迹的模型驻留资源预检为 `VERIFIED`，并已观察到超过 100 个正式请求；启动证据见 [formal-start-confirmation.json](../../results/attrsc_lmarena_paper_ai_audit_v2_capacity1000_gpu_identity_20261119_v2/launches/20261119-gpu-identity-v2/formal-start-confirmation.json)。此记录证明正式校准已开始，不表示 288 条轨迹或后续独立审核、选点和 test 已完成。
