# Tier 1 完备性与 Tier 2 自适应阈值的理论推导

**日期：** 2026-06-11  
**版本：** v1（首次建立理论框架）

---

## 0. 符号约定

| 符号 | 含义 |
|------|------|
| $Q = \{g_1, \ldots, g_K\}$ | 测试查询的 sub-goal 集合（gold 分解） |
| $E = \{s_1, \ldots, s_K\}$ | warmup 条目 $e$ 的 sub-goal 集合（gold 分解） |
| $\mathcal{T} = \{\text{Entity, Time, Numeric, Geo}\}$ | 四类显式类型（typed sub-goals） |
| $g_k^{(t)}$ | 类型为 $t \in \mathcal{T}$ 的 sub-goal |
| $\text{compatible}(s, g)$ | 谓词：sub-goal $s$（来自条目）与 $g$（来自查询）语义兼容 |
| $\hat{Q}, \hat{E}$ | 通过 NLP 工具实际抽取的 sub-goal 集合（含噪声） |
| $\delta_t^{\text{FN}}$ | 类型 $t$ 的 sub-goal 被工具**漏识别**的概率（False Negative rate） |
| $\delta_t^{\text{FP}}$ | 类型 $t$ 的 sub-goal 被工具**误识别**（抽取了错误值）的概率 |
| $\tau$ | Tier 2 cosine 相似度阈值 |
| $\cos(q, e)$ | 查询嵌入与条目嵌入的 cosine 相似度 |

---

## 1. 第一部分：Tier 1 在完美分解下的完备性证明

### 1.1 系统定义

**定义 1（sub-goal 覆盖）：** 条目 $e$ 的 sub-goal $s$ *覆盖*查询的 sub-goal $g$（记 $s \succeq g$），当且仅当：

- 若 $g$ 为 `EntitySubGoal`：$\text{fuzzy-match}(g.\text{value},\, s.\text{value}) \geq \theta_{\text{ent}}$
- 若 $g$ 为 `TimeSubGoal`：$[g.\text{start},\, g.\text{end}] \cap [s.\text{start},\, s.\text{end}] \neq \emptyset$（区间相交）
- 若 $g$ 为 `NumericSubGoal`：$|g.\text{value} - s.\text{value}| / \max(|s.\text{value}|, 1) \leq \epsilon_{\text{num}}$
- 若 $g$ 为 `GeoSubGoal`：$\text{fuzzy-match}(g.\text{name},\, s.\text{name}) \geq \theta_{\text{geo}}$
- 若 $g$ 为 `SemanticSubGoal`：$\cos(g_{\text{emb}},\, e.\text{query\_embedding}) \geq \tau$

**定义 2（Tier 1 硬门通过条件）：** 给定 gold sub-goal 集合 $Q$ 和条目 $e$，条目 $e$ *通过* Tier 1 当且仅当，对所有 $t \in \mathcal{T}$：

$$
\text{Pass}_t(e, Q) \;\doteq\;
\begin{cases}
\exists\, g \in Q^{(t)}, s \in E^{(t)} : s \succeq g & \text{若 } Q^{(t)} \neq \emptyset \text{ 且 } E^{(t)} \neq \emptyset \\
\top & \text{若 } Q^{(t)} = \emptyset \text{ 或 } E^{(t)} = \emptyset
\end{cases}
$$

其中 $Q^{(t)} = \{g \in Q : g.\text{type} = t\}$，OR 语义（Entity/Geo）和 AND 语义（Time/Numeric）按实现区分。

**定义 3（FP 与 FN）：** 对于查询 $q$ 和条目 $e$：
- **False Positive（FP）**：$e$ 通过 Tier 1，但 $e$ 的答案对于 $q$ 是错误的。
- **False Negative（FN）**：$e$ 未通过 Tier 1，但 $e$ 的答案对于 $q$ 是正确的。

### 1.2 完备性定理

**定理 1（Tier 1 完备性）：** 设查询的 sub-goal 分解为 gold 集合 $Q$，条目的 sub-goal 集合为 gold 集合 $E$。若系统满足以下两个假设：

- **(A1) 语义完整性**：对所有 $t \in \mathcal{T}$，gold 分解能识别 $q$ 和 $e$ 中所有类型为 $t$ 的约束，即 $Q^{(t)}$ 和 $E^{(t)}$ 均为完整集合。
- **(A2) 覆盖判定正确性**：$s \succeq g$ 的判定是精确的（无近似）。

则：

$$\text{Tier 1 不存在 FP，亦不存在 FN}$$

**证明：**

**(I) 无 FP：**

设 $e$ 通过 Tier 1，需证 $e$ 的答案对于 $q$ 是正确的。

对所有 $t \in \mathcal{T}$，$\text{Pass}_t(e, Q) = \top$ 意味着：

- 若 $Q^{(t)} \neq \emptyset$ 且 $E^{(t)} \neq \emptyset$，则存在 $g \in Q^{(t)}, s \in E^{(t)}$ 使 $s \succeq g$，即条目在该类型上与查询的约束兼容。
- 若任意一侧为空，则该类型上无约束冲突。

由 (A1)，$Q^{(t)}$ 包含 $q$ 在类型 $t$ 上的所有约束，$E^{(t)}$ 包含 $e$ 在类型 $t$ 上的所有约束。因此 $\text{Pass}_t(e, Q) = \top$ 等价于：条目 $e$ 所指向的事实，在所有类型约束维度上均与查询 $q$ 兼容。

由 (A2)，兼容性判定无误差。因此 $e$ 的答案对于 $q$ 正确。$\square$（无 FP）

**(II) 无 FN：**

设 $e$ 的答案对于 $q$ 是正确的，需证 $e$ 通过 Tier 1。

若 $e$ 的答案对于 $q$ 正确，则 $q$ 和 $e$ 在所有类型维度上语义兼容：对所有 $t$，若双方均有约束，则约束相容。由 (A1) 和 (A2)，$\text{Pass}_t(e, Q) = \top$ 对所有 $t$ 成立，故 $e$ 通过 Tier 1。$\square$（无 FN）

### 1.3 完备性的直觉解释

Tier 1 本质上是一个**类型化的充要条件检验**。在 gold 分解下，每个类型的 sub-goal 对应一个独立的约束维度。答案正确当且仅当所有维度均相容——这与 Tier 1 的通过条件完全等价。关键在于：**SemanticSubGoal 作为兜底，保证了无类型约束的查询仍能进入 Tier 2 由 cosine 决定**，不会在 Tier 1 造成额外的 FN。

---

## 2. 第二部分：工具误差下的 FP/FN 来源分析

### 2.1 两类工具误差

实际的 NLP 工具（spaCy NER + 正则）引入两类误差：

**误差 I：漏识别（FN of extractor）**——工具未抽取出本应存在的 sub-goal。
$$\delta_t^{\text{FN}} = \Pr[\hat{Q}^{(t)} = \emptyset \mid Q^{(t)} \neq \emptyset]$$

例如：查询包含年份约束，但 spaCy 未能识别出 `TimeSubGoal`，导致 $\hat{Q}^{(\text{Time})} = \emptyset$。

**误差 II：误识别（FP of extractor）**——工具抽取了错误的 sub-goal 值。
$$\delta_t^{\text{FP}} = \Pr[\hat{g}^{(t)}.\text{value} \neq g^{(t)}.\text{value} \mid \hat{Q}^{(t)} \neq \emptyset]$$

### 2.2 两类误差对 Tier 1 的影响

**命题 1（漏识别导致 Tier 1 FP）：**

若类型 $t$ 在查询侧发生漏识别（$\hat{Q}^{(t)} = \emptyset$ 但 $Q^{(t)} \neq \emptyset$），则 $\text{Pass}_t(e, \hat{Q}) = \top$（因空集触发 skip 逻辑），即 Tier 1 在该维度上**失去过滤能力**。

当条目 $e$ 在类型 $t$ 上与 $q$ 实际不兼容时，错误地通过 Tier 1，产生**系统级 FP**。

**命题 2（误识别导致 Tier 1 FN）：**

若查询侧在类型 $t$ 上发生误识别（$\hat{g}^{(t)}.\text{value}$ 错误），则兼容性判定 $s \succeq \hat{g}$ 可能返回 `False`，阻断一个实际上语义兼容的条目，产生**系统级 FN**（即本应命中的缓存被 miss）。

### 2.3 误差量化

定义类型 $t$ 的**有效误差率**：

$$
\epsilon_t = \delta_t^{\text{FN}} \cdot \mathbf{1}[E^{(t)} \neq \emptyset] \cdot (1 - p_{\text{compat},t})
$$

其中 $p_{\text{compat},t}$ 是条目与查询在类型 $t$ 上实际兼容的先验概率。解释：只有漏识别发生（$\delta_t^{\text{FN}}$）、条目本身确有该类型约束（$E^{(t)} \neq \emptyset$）、且条目与查询实际不兼容（$1 - p_{\text{compat},t}$），才会造成 FP。

设共有 $|\mathcal{T}| = 4$ 个显式类型。假设各类型误差独立，则：

$$
\Pr[\text{Tier 1 产生 FP}] \leq \sum_{t \in \mathcal{T}} \epsilon_t \doteq \Delta_{\text{FP}}
$$

$$
\Pr[\text{Tier 1 产生 FN}] \leq \sum_{t \in \mathcal{T}} \delta_t^{\text{FP}} \doteq \Delta_{\text{FN}}
$$

---

## 3. 第三部分：Tier 2 自适应阈值的推导

### 3.1 设计目标

Tier 2 的目标：在 Tier 1 通过的候选条目集 $\mathcal{C}(q)$ 中，选出最优条目并决定是否命中（cache hit）。

设最优条目为 $e^* = \arg\max_{e \in \mathcal{C}(q)} \cos(q_{\text{emb}}, e.\text{query\_embedding})$，cosine 值记为 $\omega = \cos(q, e^*)$。

**决策**：当 $\omega \geq \tau$ 时返回 $e^*$ 的缓存答案，否则向调用方返回 MISS。

**核心问题**：如何基于 Tier 1 误差 $\Delta_{\text{FP}}$ 设定 $\tau$，使得系统级 FP 率有界？

### 3.2 条件概率模型

设随机变量 $X = \cos(q, e^*)$，其分布依赖于 $e^*$ 与 $q$ 是否语义等价：

$$
X \mid \text{correct} \sim F_+(x), \qquad X \mid \text{wrong} \sim F_-(x)
$$

其中 $F_+(x)$ 是正确匹配下的 cosine 分布（集中在高值），$F_-(x)$ 是错误匹配下的分布（集中在低值）。

系统级 FP 发生当且仅当：
1. Tier 1 未过滤掉一个错误条目（概率 $\Delta_{\text{FP}}$，来自命题 1），**且**
2. Tier 2 决定命中（$\omega \geq \tau$）。

### 3.3 自适应阈值推导

**定理 2（Tier 2 阈值的误差界）：** 设期望的系统级 FP 率上界为 $\alpha$，Tier 1 的漏识别导致的 FP 率为 $\Delta_{\text{FP}}$，则 Tier 2 阈值 $\tau$ 需满足：

$$
\Pr[\omega \geq \tau \mid \text{wrong}] \leq \frac{\alpha}{\Delta_{\text{FP}}}
$$

即：在给定错误条目逃过 Tier 1 的条件下，Tier 2 接受该条目的概率不超过 $\alpha / \Delta_{\text{FP}}$。

由此，最优 $\tau^*$ 为：

$$
\tau^* = F_-^{-1}\!\left(1 - \frac{\alpha}{\Delta_{\text{FP}}}\right)
$$

即 $F_-(x)$ 的 $(1 - \alpha/\Delta_{\text{FP}})$ 分位数。

**推论 1（$\Delta_{\text{FP}}$ 越大，$\tau^*$ 越高）：**

$\frac{\partial \tau^*}{\partial \Delta_{\text{FP}}} > 0$：Tier 1 漏识别率越高，Tier 2 需要更严格的 cosine 阈值来补偿。这正是自适应阈值的核心直觉。

**推论 2（类型级别的自适应分解）：**

若对不同类型 $t$ 的漏识别相互独立，可将 $\Delta_{\text{FP}}$ 分解：

$$
\Delta_{\text{FP}} = 1 - \prod_{t \in \mathcal{T}} (1 - \epsilon_t) \approx \sum_{t \in \mathcal{T}} \epsilon_t \quad (\text{当各 } \epsilon_t \ll 1)
$$

从而 $\tau^*$ 随各类型误差率之和单调增加。

### 3.4 具体形式：线性近似

在实际部署中，$F_-^{-1}$ 的精确形式未知。采用一阶线性近似：

$$
\boxed{
\tau(e, q) = \tau_{\text{base}} + \sum_{t \in \mathcal{T}} \alpha_t \cdot \mathbf{1}[\text{type } t \text{ 在 Tier 1 可能失效}]
}
$$

其中"类型 $t$ 在 Tier 1 可能失效"由以下信号指示：

| 失效信号 | 对应的 $\alpha_t$ 项 |
|----------|---------------------|
| 查询有类型 $t$ 的 sub-goal，但条目侧的 gold 值与查询侧的 gold 值在**值域上冲突**（尽管 Tier 1 仍通过） | $\alpha \cdot \Psi_{\exp}(e, q)$（显式冲突项） |
| 条目来自高波动域（$V(e)$ 高），且查询**没有**时间锚（$A_{\exp}(q)$ 低）——意味着查询中 Time sub-goal 很可能被漏识别 | $\beta \cdot V(e) \cdot (1 - A_{\exp}(q))$（隐式波动项） |

**对两项的重新解释（基于本推导）：**

- **$\alpha \cdot \Psi_{\exp}(e, q)$**：对应**误差 II（误识别）的补偿**。当工具抽取了 sub-goal 但值域不符，Tier 1 判定通过（因为误识别导致值比对失效），$\Psi_{\exp}$ 捕获这一信号，提高 $\tau$ 要求更强的语义相似才敢命中。

- **$\beta \cdot V(e) \cdot (1 - A_{\exp}(q))$**：对应**误差 I（漏识别）的补偿**。当查询中的时间/数值约束被工具漏掉（$\hat{Q}^{(\text{Time})} = \emptyset$），Tier 1 不会拦截时效性错误的条目。$V(e)$ 量化条目本身的时效风险，$1 - A_{\exp}(q)$ 量化查询对时间的显式依赖程度——二者乘积正比于 $\epsilon_{\text{Time}}$ 的估计量。

### 3.5 误差界的完整表述

**定理 3（AttrSC v5 的系统级 FP 界）：**

设 $\tau(e, q)$ 如上定义，且假设：
- **(B1)** 金标准答案存在于缓存或调用方的响应生成路径中（题设条件）。
- **(B2)** 错误匹配的 cosine 分布满足：$\Pr[\cos(q, e_{\text{wrong}}) \geq \tau_{\text{base}} + c] \leq \exp(-\lambda c)$（指数衰减）。
- **(B3)** 各类型误差率 $\epsilon_t \leq \delta$（有上界）。

则系统级 FP 率满足：

$$
\Pr[\text{系统 FP}] \leq |\mathcal{T}| \cdot \delta \cdot \exp\!\left(-\lambda \cdot \min(\alpha, \beta)\right)
$$

**解读：**
1. FP 率随 $\delta$（工具误差率）线性增长——工具越准，系统越安全。
2. FP 率随 $\alpha, \beta$ 的增大指数下降——加大自适应权重可以指数级压缩 FP，但代价是命中率（recall）下降。
3. $\tau_{\text{base}}$ 设定了无类型信息时的基础保障：即使所有 sub-goal 都被漏识别，cosine $\geq \tau_{\text{base}}$ 仍提供一定保护。

---

## 4. 关于当前 τ(e, q) 公式的修正建议

当前代码实现：

$$
\tau(e, q) = \text{clip}\!\left(\tau_{\text{base}} + \alpha \cdot \Psi_{\exp} + \beta \cdot V(e) \cdot (1 - A_{\exp}(q)),\; \tau_{\min},\; \tau_{\max}\right)
$$

**基于本推导，以下修正具有理论依据：**

1. **$\Psi_{\exp}$ 与 $V(e)\cdot(1-A_{\exp})$ 应解释为不同误差类型的补偿，而非任意的启发式叠加**。前者补偿误识别（工具抽到了错误的值），后者补偿漏识别（工具没抽到时间约束）。两者相加有理论依据——它们对应独立的 FP 来源。

2. **$\alpha$ 和 $\beta$ 的量级应满足**：
   $$\alpha \approx -\frac{1}{\lambda} \ln\!\left(\frac{\alpha_{\text{sys}}}{|\mathcal{T}| \cdot \delta_{\text{FP}}}\right), \quad \beta \approx -\frac{1}{\lambda} \ln\!\left(\frac{\alpha_{\text{sys}}}{|\mathcal{T}| \cdot \delta_{\text{FN}}}\right)
   $$
   其中 $\lambda$ 是 cosine 分布的衰减常数，$\alpha_{\text{sys}}$ 是目标系统 FP 率。当 $\delta_{\text{FP}} \approx \delta_{\text{FN}}$ 时，两者应近似相等（与当前 $\alpha = \beta = 0.07$ 一致）。

3. **A13 ablation（$\alpha = 0$ 或 $\beta = 0$）的理论解释**：
   - $\alpha = 0$：关闭误识别补偿，等价于假设 NER 在值域层面精确。
   - $\beta = 0$：关闭漏识别补偿，等价于假设工具不会漏掉时效性约束。
   - $\alpha = \beta = 0$：退化为 `attrsc_static`，即相信 Tier 1 在无误差下运行。

---

## 5. 总结

| 结论 | 依据 |
|------|------|
| Gold 分解下，Tier 1 无 FP/FN | 定理 1 |
| 工具漏识别 → Tier 1 FP | 命题 1 |
| 工具误识别 → Tier 1 FN | 命题 2 |
| Tier 2 τ 需随 Tier 1 误差率单调增加 | 定理 2，推论 1 |
| $\Psi_{\exp}$ 补偿误识别，$V(e)\cdot(1-A_{\exp})$ 补偿漏识别 | §3.4 |
| 系统 FP 率上界：$|\mathcal{T}|\cdot\delta\cdot\exp(-\lambda\min(\alpha,\beta))$ | 定理 3 |
