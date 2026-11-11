# AttrSC 与 GPTCache：seed 42 离线补评

本表固定原始查询、决策和缓存插入历史，统一使用历史 Qwen 答案向量判定 HIT 正误和 MISS 可复用性。
历史向量与原实时服务存在数值差异，因此这是独立的离线补充评分，不覆盖正式实验结果。

| 方法 | TP | FP | TN | FN | Hit Precision | operational FPR | Net Tokens Saved / Query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attrsc | 5253 | 6508 | 27515 | 3304 | 44.6646% | 19.1282% | 121.0615 |
| gptcache | 5691 | 6982 | 27141 | 2766 | 44.9065% | 20.4613% | 137.3400 |

TP：正确 HIT；FP：错误 HIT；FN：MISS 时已有等价缓存答案；TN：MISS 时无等价缓存答案。
operational FPR = FP/(FP+TN)。错误选择仍计 FP，即使另一个缓存答案正确。
净节省 = 正确 HIT 避免的原始估算生成 tokens − 原账本额外 LLM tokens；CPU/GPU 时间独立计量。

## 与原实时评分的差异

| 方法 | HIT 判定变化次数 | 原 Hit Precision | 原 Net Tokens Saved / Query |
| --- | ---: | ---: | ---: |
| attrsc | 77 | 44.5200% | 120.7755 |
| gptcache | 82 | 44.7645% | 136.6601 |

逐查询分类、FN 的历史缓存见证、所有 HIT 判定变化和源文件哈希均保存在同目录。
保留原 HIT 标签、仅使用历史向量拆分 MISS 的辅助表另见 report.md；它不是统一 oracle 的主补评表。
