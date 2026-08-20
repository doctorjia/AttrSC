# 放宽 vCache 假设的 benchmark 与理论设计

## 结论

建议把 vCache 的目标从“对任意输入 `x`，逐 embedding 的正确概率恰好属于一维 sigmoid family”改为两级保证：

1. 对能通过确定性复用证书的查询，给出逐查询保证。证书至少覆盖 tenant / system prompt、实体与关系、数字与单位、时间、否定与方向、答案类型、证据版本和 freshness。
2. 对其余查询，给出目标 workload 上的 cache-hit 条件错误率保证：以至少 `1-alpha` 的置信度，使 `R_Q(lambda) = E_Q[A_lambda L] / E_Q[A_lambda] <= delta`。这里 `A_lambda` 表示是否返回缓存答案，`L` 表示返回后是否错误，`Q` 是明确声明的目标流。

不应继续宣称完全 distribution-free 的 `forall x` 非平凡保证。去掉 sigmoid 和 IID 后，除非 abstain 或施加额外结构，有限样本不能普遍提供逐输入条件保证。

## 为什么需要换保证对象

上一轮数据审计显示：官方数据由 3,499 条源 prompt 与 60,297 条同父 prompt 的生成变体构成；变体的高/中严重度人工标记率是源 prompt 的 1.94 倍。数据还包含 2,525 个“文本完全相同、仅因跨 ID_Set 而被标错”的 pair，以及 1,234 个高相似度负例高于低相似度正例的 cached-entry 候选。这意味着 row-wise IID 和逐 entry 单调 sigmoid 都不能作为可靠起点。

更重要的是，semantic cache 的安全指标必须定义为缓存命中的错误率，而不是只报告系统总体错误率。若缓存很少命中，系统总体错误率可以很低，但这不代表命中的答案可靠。

## 1. 更贴近真实问答环境的 benchmark

### 数据骨架

主轨采用真实、按时间回放的多轮对话流，不在主轨中人为平衡正负样本：

- WildChat-1M：提供真实用户对话、UTC timestamp、conversation、hashed IP、语言和模型字段，可保留用户与时间相关性。
- Chatbot Arena Conversations：33K 真实、带匿名 user ID、timestamp、完整双模型对话与人类偏好，可用于模型版本和用户偏好切片。
- 来源可核验的 QA 子轨：使用带参考答案或证据快照的数据补足客观 correctness；动态事实必须保存 `as_of` 和证据版本。
- 生成式最小编辑只放在独立 challenge track，用于方向、否定、数字、单位、时间、实体、关系、system prompt、tenant 与安全约束；所有 siblings 必须留在同一 split。

真实流中复用率如果很低，应如实报告。这比先构造每个源问题的 23 个近义改写更能回答 semantic cache 是否在实际流量中有价值。

### 评价单元不再是 ID_Set

按时间冷启动并回放缓存。对每个新 query，从当时已经存在的 cache entries 中由多种 retriever 产生 top-k 候选，再标注 `(cached query, cached answer, target query, current context, current evidence)` 五元组。Gold label 至少拆成：

- `intent_equivalent`
- `context_compatible`
- `cached_answer_correct`
- `fresh`
- `policy_safe`
- `reuse_ok = 上述条件的合取`

这样，“相同问题但旧答案已经过时”与“query 相似但答案条件不同”不会混成一个 class label。跨 class 的完全相同文本必须经过全局一致性检查；不能再出现同一输入因 class ID 不同而同时收到正负标签。

### 切分与回放

- 主 split 必须 chronological：train -> calibration -> test，禁止随机行切分。
- 同一 user/session、同一自然重复簇、同一源 prompt 及其所有人工 challenge variants 只能出现在一个 split。
- 另设 source-disjoint、domain-shift、language-shift、model/encoder-version-shift 和 evidence-update 切片。
- 回放必须包含 cold cache、miss write-back、TTL / invalidation、capacity / eviction、feedback delay 和模型升级。
- 标注应至少双人独立、分歧 adjudication；事实性与时效性问题要求证据快照。LLM judge 只能作为辅助，需估计并计入其漏错率。

### 必报指标

主安全指标为 `wrong-hit risk = wrong cached replies / cached replies`，同时报告：

- certified hit rate：在给定 `(delta, alpha)` 下可认证的命中率
- system wrong-return rate：错误缓存回复占全部请求的比例
- risk-coverage frontier，而不是单一阈值点
- worst-group risk：domain、language、user/session、freshness、answer type、model version
- stale-hit rate、错误传播倍数、write-back 后的连锁错误
- LLM-call saving、token/cost saving、p50/p95/p99 latency 与内存
- 每个风险结果的一侧 finite-sample upper confidence bound 或 anytime confidence sequence

建议固定报告 `delta in {0.01, 0.05, 0.10}` 与 `alpha in {0.05, 0.01}`，并把 exact match、固定 cosine、原 vCache、任意 scorer + LTT、hard-gate + certified policy 和 oracle 作为同流量基线。

## 2. 更宽松假设下的理论替代

### 状态与策略

把单一相似度 `s` 扩展为状态 `z`：

`z = (similarity, intent, entity/relation, number/unit, time, negation/direction, answer type, tenant/system, age, evidence version, model version, verifier score)`。

风险模型 `r_theta(z)` 可以是 isotonic regression、GAM、树模型、神经模型或规则组合；它只负责排序和提高 coverage，不承担理论正确性。训练模型和设计风险组所用的数据必须与 calibration blocks 分离，或者使用 cross-fitting / Learn-then-Test 处理选择偏差。

### 相关流量：从 query IID 放宽为 cluster / block 假设

把 session、user-day、自然重复簇或固定时间窗作为 cluster。允许 cluster 内查询任意相关；只要求 calibration clusters 与目标 clusters 在声明的层级上 exchangeable，或 cluster sequence 满足可估计的 beta-mixing / Markov mixing 条件。有效样本量按 cluster/block 计，绝不按 prompt 行计。

若存在时间相关性，可对 calibration stream 做 gap/thinning，并用 mixing-time correction；若流量明显漂移，则进一步加入 shift slack，而不是继续使用旧 calibration。

### 不需要 sigmoid 的有限样本证书

令 `Lambda` 是在 calibration 前冻结的有限候选策略集。对 cluster `j` 和策略 `lambda`，定义：

- `H_j(lambda)`：该 cluster 内缓存命中数
- `E_j(lambda)`：其中错误命中数
- `M`：每个认证 cluster 的已知请求上限或固定 block size
- `Z_j(lambda) = [E_j(lambda) - delta H_j(lambda)] / M`

则 `Z_j(lambda)` 的取值区间长度不超过 1。对 `m` 个独立 cluster，以下同时上界可作为最简单的 Learn-then-Test certificate：

`Cert(lambda) = mean_j Z_j(lambda) + sqrt(log(|Lambda|/alpha)/(2m)) + rho + eps_mix + eps_label`。

只从满足 `Cert(lambda) <= 0` 的策略中选择 coverage 最大者。这里：

- `rho` 是 calibration cluster law 与目标 cluster law 的 total-variation / DRO shift budget；若严格同分布则为 0。
- `eps_mix` 是 block 相关性的 mixing correction；独立 cluster 时为 0。
- `eps_label` 是 judge / verifier 漏错、证据不完备和 propensity estimation 的保守上界。

在这些显式假设下，以至少 `1-alpha` 的概率，所选策略满足：

`E_Q[E(lambda)] <= delta E_Q[H(lambda)]`，从而在 `E_Q[H(lambda)] > 0` 时，目标流上的 request-weighted wrong-hit risk 不超过 `delta`。

这个证明不要求 correctness 关于 similarity 是 sigmoid，甚至不要求 scorer 校准正确；坏 scorer 只会使可认证 coverage 下降。若策略家族大，可用 LTT / family-wise testing，或以 PAC-Bayes policy prior 把 `log |Lambda|` 换成 prior-to-posterior complexity，但最后仍应保留独立证书。

### 分布漂移的两个合法路径

1. Covariate shift：假设 `P(Y|z)` 不变，只是 `P(z)` 改变。用 target/calibration density ratio 对 calibration loss 加权，并把 weight estimation error 与 weight cap 纳入 bound。
2. Robust shift：允许 `P(Y|z)` 也改变，但声明 `TV(P,Q) <= rho` 或其他 ambiguity set。对 `[0,1]` bounded loss，risk bound 直接增加 shift slack。若 `rho` 无法上界，系统不能声称认证，必须降级到 deterministic certificate 或 MISS。

importance weighting 不能解决答案条件本身改变的问题；freshness、evidence version 和 verifier 必须继续作为硬门控或 robust slack。

### 在线保证与选择性反馈

部署时随机审计一部分“会命中”和“接近阈值但会 miss”的请求，记录 audit propensity，并获取延迟 correctness label。使用 bounded-loss confidence sequence 对每个风险组持续监控 wrong-hit risk；confidence sequence 超过预算、shift monitor 触发或证据版本变化时，立即停止该组的 statistical hits，直到重新校准。

如果只观察已返回缓存的结果而不做随机审计，feedback 是 policy-selected，无法把历史命中错误率直接当作未来候选的无偏估计。需要 propensity weighting 或完整 counterfactual label。

### 额外先验如何使用

先验最适合提高 coverage，而不是替代误差证书：

- 形式语义 / ontology：实体、关系、操作、否定、方向、排序与聚合约束
- domain contract：tenant、system prompt、权限、answer type、输出格式
- provenance / freshness：证据 ID、版本、有效期、volatile class、模型版本
- hierarchical risk prior：新 entry 先从 domain / answer-type / freshness group 借力，积累样本后再个性化
- verifier prior：NLI、规则、答案支持度与跨模型一致性
- workload prior：session boundary、mixing time、允许的 density ratio / TV shift radius

所有可学习先验应在 calibration 前冻结或 cross-fit；所有 verifier 的漏错上界应进入 `eps_label`；所有 shift 先验应进入 `rho`，不能只作为调参经验。

## 保证层级

| 层级 | 适用条件 | 可声明的保证 | 失败时动作 |
|---|---|---|---|
| Deterministic certificate | 结构化等价、同 tenant/system、证据版本与有效期一致 | 逐查询；继承解析器/证书组件的已验证错误界 | MISS / revalidate |
| Cluster-LTT | clusters exchangeable，cluster 内可任意相关 | 目标 workload 上高概率 wrong-hit risk bound | abstain |
| Weighted-LTT | covariate shift，density ratio 可控且 `P(Y|z)` 稳定 | target workload 的加权风险界 | 降权/abstain |
| Mixing/block | stationary beta-mixing / Markov stream | 带 mixing gap 的边际风险界 | thinning / recalibrate |
| DRO-shift | `TV(P,Q) <= rho` 等 ambiguity set 可上界 | `delta` 预算中显式扣除 shift slack | 若 rho 不可证则停止统计命中 |
| Anytime audit | 有随机审计和延迟标签 | 已部署流上的 time-uniform cumulative / average risk 监控 | 自动熔断 |

## 最小可发表路线

1. 先构建真实 chronological replay 和五元组 reuse gold，不急于训练复杂模型。
2. 实现 typed/freshness hard gates 与任意风险 scorer。
3. 用 group-disjoint calibration 实现 finite-policy Cluster-LTT certificate。
4. 加入 covariate-shift weighted certificate 与 beta-mixing / block sensitivity。
5. 加入 randomized audit、confidence sequence 和自动熔断。
6. 在相同 `(delta, alpha)` 下比较 certified hit rate；若无法满足 bound，则明确报告 abstention，不放宽预算。

## 关键限制

- 本文件给出的是可证明方案的 theorem sketch；正式论文仍需完整处理候选策略选择、可变 cluster size、delay、propensity weighting、multiple groups 与 adaptive recalibration。
- `rho`、`eps_mix` 和 `eps_label` 不是免费的常数，必须由独立数据、组件测试或保守先验上界支持。
- groupwise / marginal guarantee 不能包装成 `forall x` 条件保证；若需要后者，只能缩小到有确定性证书的支持域。
- 一个强风险 scorer 可以提高命中率，但不能弥补无效 labels、错误 evidence 或未监控的 distribution shift。

## 主要资料

- vCache official paper: https://openreview.net/pdf?id=zF0A0xw3HZ
- WildChat-1M dataset card: https://huggingface.co/datasets/allenai/WildChat-1M
- Chatbot Arena conversation release: https://www.lmsys.org/blog/2023-07-20-dataset/
- Learn then Test: https://arxiv.org/abs/2110.01052
- The limits of distribution-free conditional predictive inference: https://www.stat.berkeley.edu/~ryantibs/papers/limits.pdf
- Conformal prediction beyond exchangeability: https://projecteuclid.org/journals/annals-of-statistics/volume-51/issue-2/Conformal-prediction-beyond-exchangeability/10.1214/23-AOS2276.full
- Conformal predictions under Markovian data: https://proceedings.mlr.press/v235/zheng24j.html
- High probability risk control under covariate shift: https://proceedings.mlr.press/v266/almeida25a.html
- Time-uniform confidence sequences: https://doi.org/10.1214/20-AOS1991
