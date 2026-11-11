# AttrSC_LMArena Streaming v2 正式评测

已完成且可汇总：0 / 252 次完整运行。

执行状态：{'running': 7, 'pending': 14, 'failed': 57, 'paused': 174}；调参已暂停。

默认参数与事后最优分别列示；不足三个完整种子的结果不用于选优。

| 方法 | 默认参数（三种子） | 事后最优 |
| --- | --- | --- |
| attrsc | 运行中 1；待运行 2 | 调参已暂停 |
| cortex | 运行中 1；待运行 2 | 调参已暂停 |
| gencache | 运行中 1；待运行 2 | 调参已暂停 |
| gptcache | 运行中 1；待运行 2 | 调参已暂停 |
| krites | 运行中 1；待运行 2 | 调参已暂停 |
| mvr_cache_online | 运行中 1；待运行 2 | 调参已暂停 |
| vcache | 运行中 1；待运行 2 | 调参已暂停 |

默认参数各种子的进度与错误：

| 方法 | seed | 状态 | 已计分查询 | 最近阶段 / 最近一次错误 |
| --- | --- | --- | ---: | --- |
| attrsc | 42 | running | 11358 | {'position': 11358} |
| attrsc | 43 | pending | 0 |  |
| attrsc | 44 | pending | 0 |  |
| cortex | 42 | running | 7243 | {'position': 7243} |
| cortex | 43 | pending | 9 |  |
| cortex | 44 | pending | 42 |  |
| gencache | 42 | running | 3782 | {'position': 3782} |
| gencache | 43 | pending | 0 |  |
| gencache | 44 | pending | 0 |  |
| gptcache | 42 | running | 11801 |  |
| gptcache | 43 | pending | 0 |  |
| gptcache | 44 | pending | 0 |  |
| krites | 42 | running | 7601 | {'position': 7601} |
| krites | 43 | pending | 9 |  |
| krites | 44 | pending | 42 |  |
| mvr_cache_online | 42 | running | 5473 | {'train_pairs': 4372, 'monitor_pairs': 1068, 'epoch': 6, 'optimizer_steps': 1528, 'token_memo_bytes': 1178060624} |
| mvr_cache_online | 43 | pending | 0 |  |
| mvr_cache_online | 44 | pending | 0 |  |
| vcache | 42 | running | 7272 |  |
| vcache | 43 | pending | 2 |  |
| vcache | 44 | pending | 16 |  |

事后最优标签：`best_in_hindsight_not_unbiased_test`。完整参数、三种子均值/标准差、
全部 trial 的实际成本与 Pareto 配置见同目录 `report.json`。
