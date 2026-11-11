# 首日工程正确性检查：启动前准备与确认

日期：2026-11-11（香港时间）。当前状态：**PREPARED_AWAITING_USER_CONFIRMATION**。

用户要求：“先进行正确性检查 nohup 启动的各项准备，在开始之前交由我确认。”因此当前仅准备文件、冻结快照和检查启动材料，**pytest、CUDA 训练、模型推理、API 调用和 nohup 检查进程均未启动**。

## 本次待确认的范围

本次验证当前容量 1000 的八方法实现：GPTCache、Filtered GPTCache、GenCache、Cortex、Krites、vCache、MVR-Cache-online、AttrSC。实验仍遵守 no-RAG。

本次是首日工程检查的基线阶段。API 并发队列、增量状态摘要、跨轨迹特征共享等新提效实现尚未完成；本次不把当前实现与自身比较当成加速前后等价证明。即使全部测试通过，只产生 `BASELINE_CHECKS_PASSED`，不签发加速版或完整正式运行的 M2 acceptance。

| 阶段 | 待运行内容 | 资源／上限 |
| --- | --- | --- |
| 01 offline-regression | 12 个现有测试文件：八方法上下文与未来答案隔离、真实返回文本、失败与重试计费、unknown usage、checkpoint 恢复、纯选择与 tie、缓存与训练状态、GenCache 程序执行、vCache Bayesian 行为、no-legacy guard | 常规 Python；隐藏 GPU；30 分钟上限 |
| 02 capacity-time-boundary | 新增 16 个参数化用例：八方法逐个实际写入 1007 请求；AttrSC/Filtered 时间戳恢复及固定时钟淘汰；阈值相邻浮点值与插入顺序 tie | 常规 Python，合成特征/确定性服务；60 分钟上限 |
| 03 native-mvr-cuda | 2 个原生 MVR 测试文件，预期 9 个参数化用例；真实 BGE、FP32 REINFORCE/BCE 更新、冻结 encoder、optimizer 连续性、索引版本、淘汰后恢复、失败成本、memo 边界 | 隔离 MVR Python，1 张 GPU；30 分钟上限 |

阶段串行；整体硬上限 **2 小时**，不是已测得的耗时预测。任何失败、意外 skip、缺失必要用例、文件身份漂移或超时都会停止并标记 `INCOMPLETE`，不会自动修改代码重试。JUnit 的实收用例数才是最终覆盖依据；目前静态统计共 121 个测试函数，不能作为通过数量。

容量边界测试用合成编码器，MVR 使用 CPU 神经 fixture；真实 CUDA 测试另覆盖 capacity=1000 和 capacity=3 的小流，后者触发淘汰。这些都是工程 fixture，使用缩小的训练步数来触发分支，不是正式训练参数或完整长流的性能测量。正式生产配置保持原样。

## 可审阅材料

- 启动包：[results/attrsc_day1_correctness_20261111_v2](../../results/attrsc_day1_correctness_20261111_v2/)
- 固定计划：[plan.json](../../results/attrsc_day1_correctness_20261111_v2/plan.json)
- 当前状态：[status.json](../../results/attrsc_day1_correctness_20261111_v2/status.json)
- 准备校验收据：[preparation-verification.json](../../results/attrsc_day1_correctness_20261111_v2/preparation-verification.json)
- 源启动器：[run_attrsc_day1_correctness.py](../../scripts/run_attrsc_day1_correctness.py)
- 补充测试：[test_lmarena_day1_correctness.py](../../tests/test_lmarena_day1_correctness.py)

固定 plan ID：

```text
aaad2d951a165368a9918db4d86d6b3336319c5dc19a70d89aefff2ec24cf46e
```

运行将使用包内 `frozen_src`，不会因为工作目录中后续编辑而改变被测实现。原有未提交代码一并冻结，不能仅用 Git HEAD 代替。MVR upstream 的实际文件与 revision、BGE 文件 hash、两个 Python 的版本/包元数据均已记录。启动前和结束后再次核验。

已有正式容量版的 `status.json`、restart plan、registration、validation 与 runtime 配置作为受保护输入。启动器只写本检查包，任何受保护输入变化都会要求重新准备；不会更新正式实验状态、签发 M2 或调用旧的完整校准 launcher。

`v1` 是准备阶段遇到上游 `setup.py` 链接占位文本时留下的失败快照，未运行测试。当前 `v2` 对项目代码做 AST 语法检查、对完整上游目录做 hash 校验，已完成准备。后续确认只针对 v2。

## 运行环境与费用

- 基础解释器：`/root/miniforge3/bin/python`，Python 3.11.11，pytest 8.3.5。
- MVR 解释器：`/root/miniforge3/envs/mvr-cache/bin/python`，Python 3.11.15，torch 2.8.0+cu126，pytest 8.4.2。
- 设备：Tesla V100-SXM2-32GB；准备时读取到显存占用 0 MiB、GPU 利用率 0%。启动原生阶段前再次检查，显存占用超过 1024 MiB 或利用率超过 10% 则拒绝进入该阶段，不停止其他进程。
- BGE：本地快照 `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`，不下载模型。
- BLAS/OMP/MKL 各 1 线程；pytest 自动第三方插件加载关闭，避免环境插件影响；MVR 与普通 vCache 分进程隔离。
- 模型服务用 fixture，只有原生 MVR 阶段加载本地 BGE；不调用 Ollama、DeepSeek、Terra 或其他付费 API。pytest 主进程禁止 IP 连接，模型依赖设为 offline。
- API 费用预算：**0**。不读取 API Key，不进行订阅审核任务。
- 空间至少保留 5 GiB；检查产生的临时 checkpoint、JUnit 和日志均放本包的 `artifacts/`、`logs/`。

## 确认后才执行的 nohup 启动命令

以下命令目前没有执行。用户确认后，助手可以执行它；启动器内部通过 `nohup` 加独立 session 后台运行，stdin 关闭，输出写 `logs/nohup.log`。

```bash
bash /root/AttrSC/results/attrsc_day1_correctness_20261111_v2/launch.sh \
  --confirmed-plan aaad2d951a165368a9918db4d86d6b3336319c5dc19a70d89aefff2ec24cf46e
```

没有匹配的确认 plan ID 时拒绝启动。启动锁与一次性目录共同避免重复启动；成功启动后记录 `launch-receipt.json`、`supervisor.pid`，每阶段保存命令、PID/PGID、日志、JUnit 与耗时收据。失败后保留证据，由后续修复建立新包，不覆盖原结果。

运行后查看：

```bash
cat /root/AttrSC/results/attrsc_day1_correctness_20261111_v2/status.json
tail -n 60 /root/AttrSC/results/attrsc_day1_correctness_20261111_v2/logs/nohup.log
```

需要停止时创建专用 STOP 文件；监督进程会终止自己的当前阶段并保存 INCOMPLETE，不影响其他实验：

```bash
touch /root/AttrSC/results/attrsc_day1_correctness_20261111_v2/STOP
```

## 本次完成后仍待验收的内容

1. 新加速实现与基线在固定模型响应、时钟、RNG 下的逐事件等价。
2. DeepSeek backend 的并发调用身份、实际 usage、失败恢复和新模型登记。
3. 真实八方法服务探针、完整 GenCache 构建与 verifier 分支、新身份的正式 M2 绑定。
4. 容量版完整长流速度、MVR 训练增长、Terra 正式预算与一周总工期可行性。

这轮检查的确认范围是上述三个阶段的工程正确性测试，不包含正式校准、主测试、审核或长期性能实验。
