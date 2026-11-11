# AttrSC 核心实验：缓存容量 1000

2026-11-10 用户要求将缓存容量统一设为 1000，并优先使用各缓存现有的默认淘汰方法；没有定义淘汰规则时使用 LRU。

同日后续指令“把GenCache添加进这个实验计划中。”已将活动范围恢复为八方法；完整工作量、GenCache 网格和当前机器计划见 [八方法恢复修订](attrsc-lmarena-active-eight-20261110.md)。实验仍未启动。

本修订适用于 `benchmarks/lmarena_paper` 的核心实验。`configs/attrsc_lmarena_paper_runtime_v1.json` 的每个方法参数均显式记录 `capacity: 1000`。运行清单记录容量、是否淘汰和实际策略；这些值及实现代码参与运行身份和 checkpoint 绑定。历史 streaming-v2 协议和已冻结的无限容量实验保留原义。

| 方法 | 淘汰策略 | 依据 |
| --- | --- | --- |
| GPTCache | FIFO | 实际使用的 `SemanticCache` 原生移除最早插入条目 |
| Filtered GPTCache | lookup_aligned | 与 AttrSC 共用 `AttrSC` 缓存及默认淘汰方法，保留成对比较的一致性 |
| GenCache | FIFO | `GenCacheWrapper` 的原生 exemplar 淘汰规则；容量 1000，已恢复为活动 baseline |
| Cortex | FIFO | `CortexWrapper` 的原生策略 |
| Krites | 动态区 FIFO，静态区保留 | 保留原生两区规则，容量改为静态区与动态区合计 1000 |
| vCache | LRU | 当前同步在线适配器原先使用 `NoEvictionPolicy`，按用户要求补上 LRU |
| MVR-Cache-online | LRU | 当前在线适配器原先没有容量替换规则，按用户要求补上 LRU |
| AttrSC | lookup_aligned | `AttrSC` 原生默认策略 |

Krites 的动态容量为 `1000 - 当前静态条目数`。静态前缀仍为 512 个请求；按实际写入数量占用预算，不是额外免费提供 512 个条目。若较小的测试容量已被静态区占满，动态条目按原生 FIFO 立即淘汰。晋升在满载时仍正确计入 admission。

LRU 在请求评分后的更新阶段提交最近访问顺序；访问包括实际选中的最近邻候选，即使 Bayesian gate 仍判为 MISS。新条目置于最近端，容量满时替换最久未访问的一条。淘汰同时清理条目、答案引用、来源和该条目的拟合状态。vCache/MVR 的原生索引从仍驻留的向量重建，清除已淘汰向量；重建开销计入 `reindex`。checkpoint 保留 LRU 顺序及 vCache 的单调 ID，恢复后继续使用同一顺序。

AttrSC 的选择函数继续保持只读；评分后提交原生淘汰所需的 Tier 2 曝光、余弦和命中统计，再执行 MISS 插入。其默认 `lookup_aligned` 公式和墙钟时间语义保持不变。MVR 的训练 replay buffer（10000 对）及编码 memo 是独立训练/计算状态，缓存条目预算不会改写其已有配置。

新版本位于 `results/attrsc_lmarena_paper_ai_audit_v2_capacity1000_v1/`。原实验已由用户终止，保持停止；GenCache 加入新容量版计划，旧 worker 不恢复。新版本八方法均从空缓存重新校准，不继承无限容量实验的 checkpoint、阈值选点、正式结果或 M2 acceptance；数据和请求顺序保留。容量修改改变了轨迹和实现身份，后续正式运行需要与容量版注册一致的验证记录。现有容量版注册已包含八方法配置；最新计划范围见 [八方法修订](attrsc-lmarena-active-eight-20261110.md)，`status.json` 指向当前 `restart-plan-active8-v2.json`。先前计划与验证收据保留历史身份。

验证覆盖：各方法超过容量后的实际替换、1000 条边界、FIFO 与 LRU 的访问差异、Krites 两区共享预算及满载晋升、AttrSC 淘汰统计、淘汰后索引清理、checkpoint 恢复以及不同容量 checkpoint 的拒绝。真实 MVR 的 GPU 训练/重建/恢复测试另行记录在新版本验证目录。
