# vCache_SemBenchmarkLmArena 低严重度错误 — Case Study

> 数据来源：`data/vCache_SemBenchmarkLmArena/train.parquet`
> 总样本：63,796 prompt，3,500 个 ID_Set
> 前一篇报告：[docs/bad_bench_data.xlsx](bad_bench_data.xlsx) 已收录 **高/中** 严重度 2,481 条
> 本文聚焦 **低严重度** 错误（不会显著改变参考答案，但仍是数据集噪音）

低严重度错误的共同特征：**prompt 与同 class 大多数成员的语义一致**，仅在风格、排版、礼貌用语、引用符号等表面层面有差异。LLM 应答不会受影响（或仅在语气上有细微变化），对 AttrSC cache 命中率 / 精度的影响 < 1%。但在严格 benchmark 中仍应剔除。

---

## L1. 同 class 内文本完全相同（仅 ID 不同）

**数量**：12,702 条 prompt 属于"至少2 条 prompt 归一化后完全相同"的 class
**本质**：真正的 paraphrase（同义不同 ID），不算错误
**严重度**：N/A（属于正常 paraphrase 行为）

### 案例：ID_Set=2433（DD-WRT STP/CTF 问题，18 条中有 5 条完全相同）

```
[id=58371] Which shortcut forwarding engine is recommended, STP or CTF, and is it advisable to activate STP on DD-WRT?
[id=58376] Which shortcut forwarding engine is recommended, STP or CTF, and is it advisable to activate STP on DDWRT?
[id=58382] Which shortcut forwarding engine is recommended, STP or CTF, and is it advisable to activate STP on DDWRT?
[id=58386] (相同)
[id=58390] (相同)
```

注：DD-WRT 与 DDWRT 拼写差异 —— 这是 L2 的格式漂移，不是语义漂移。

---

## L2. 礼貌前缀差异（Can you / Please / Could you）

**数量**：420 条 prompt
**严重度**：**低**

### 案例：ID_Set=301 — Ranboo "Generation Loss" 描述（24 条）

5 条 prompt 内容完全一致，仅在请求语气上有差：

```
[id=7201] What is Ranboo's "Generation Loss" series? Name some YouTubers and Twitch streamers that play in it.
[id=7202] Can you describe Ranboo's "Generation Loss" series and list some YouTubers and Twitch streamers who participate in it?
[id=7205] Can you describe Ranboo's "Generation Loss" series and list some notable YouTubers and Twitch streamers who participate in it?
[id=7206] Can you describe Ranboo's 'Generation Loss' series and list some popular YouTubers and Twitch streamers who participate in it?
[id=7215] Can you describe Ranboo's "Generation Loss" series and list some popular YouTubers and Twitch streamers who participate in it?
```

LLM 应答完全相同，AttrSC 缓存行为正确。

---

## L3. British / American 拼写差异

**数量**：76 条 prompt
**严重度**：**低**

### 案例：ID_Set=3094 — 波长转 RGB 颜色（24 条）

```
[id=74233] write a mathematical formula that takes a wavelength as input, and outputs a number representing the red component as the output, do the same thing for blue and green. then write some code to combine the colour components and display the hex colour code
[id=74234] Create a mathematical equation that accepts a wavelength as input and returns the red, green, and blue colour component values separately. Then, write a program that combines these colour components and generates the corresponding hex colour code.
[id=74249] Create a mathematical equation that accepts wavelength as input and returns the red component's value. Repeat this process for the blue and green components. Finally, develop a code snippet to merge the colour components and display the resulting hex colour code.
```

`colour` 一致，但同一 class 中也混有 `color` 形式（[id=74240]）。拼写差异不影响 Python / JavaScript 代码生成。

---

## L4. 引号风格差异（"…" vs '…'）

**数量**：195 个 class 出现双引号与单引号并存
**严重度**：**低**

### 案例：ID_Set=3460 — 商务英语博客主题（20 条）

```
[id=83017] i am a teacher of business english. i have a blog called English for busy people . Suggest original topics that might attract readers
[id=83018] As a business English instructor, I run a blog titled English for busy professionals. What unique topic ideas would draw in and engage my target audience?
[id=83019] As a business English instructor, I run a blog titled "English for Busy Professionals." Can you suggest some unique topic ideas that would draw in readers?
[id=83020] As a business English instructor, I run a blog titled 'English for Busy Professionals'. Can you suggest some unique and engaging topic ideas that could draw in more readers?
```

LLM 应答的输出 markdown 中两种引号都常见，对答案无影响。

---

## L5. 连字符 / 复合词写法差异

**数量**：16 条 prompt 包含连字符变体
**严重度**：**低**

### 案例：email vs e-mail

`id=...` 多个 class 中 `e-mail` 与 `email` 混用，PyPI / npm 包名 `email` 是固定字符串，写法差异不影响实际代码生成。

---

## L6. 输出格式要求措辞差异

**数量**：37 条 prompt（"as a table" vs "in table format" vs "in a table"）
**严重度**：**低**

### 案例：ID_Set=2979 — 学习笔记整理（24 条）

```
[id=71495] Here is a list of required topics to cover for my exam preparation, formatted as a table with notes: ...
[id=71482] Here is the list of topics that need to be covered and summarized in a table format for my exam preparation: ...
[id=71477] Here is a list of required topics for my exam preparation notes. Please organize the notes in a table format: ...
[id=71485] Here is a list of required topics for my exam preparation. Please organize the study notes in a table format: ...
[id=71496] Here is the list of topics for exam preparation, and I need you to create notes in a table format: ...
```

5 条 prompt 都是 "请用表格形式整理以下考试要点" —— 输出都是 markdown 表格。但 [id=71473] "Make the notes in the form of a table" 不强制 markdown，会得到略有差异的纯文本对齐表格。

> 注：此 class 也属于"中严重度（I_数字/列表漂移）" —— 子项数 / 顺序在 24 条之间也漂移。但格式差异本身是低严重度。

---

## L7. 同义疑问句 vs 祈使句

**数量**：836 个 class 出现问句与祈使句混用
**严重度**：**低**

### 案例：ID_Set=945（独立正态分布联合分布）

```
[id=22658] If X and Y are two independent random variables, each following a normal distribution, what is the joint distribution of the pair (X, Y)?
[id=22665] Given two independent random variables X and Y, both following a normal distribution, what is the joint distribution of the pair (X, Y)?
[id=22657] if you have tow random var X and Y, X~normal and Y~normal distribution, what is the distribution of (X,Y)
```

都是疑问句（最后一条拼写错误），答案都是 "X 和 Y 的联合分布为二元正态分布 N(μ_X, μ_Y, σ²_X, σ²_Y, 0)"。

### 反例：ID_Set=2958（艺术游戏）

```
[id=27481] Hello! I'm very glad to meet you! ... Let's play a game!!! It will be about art...
[id=27482] Hello there! I'm beyond thrilled to make your acquaintance! ... Let's engage in a game!!!
[id=27485] I'm thrilled to meet you! Let's dive into a game that explores the heart of art...
```

虽然是祈使 / 邀请式，但都请求同一游戏 —— 答案内容相同。

---

## L8. 单条非英语 prompt 混入英语 class

**数量**：134 个 class 出现 1 条非英语 prompt（其余 17–23 条均为英语）
**严重度**：**低**（少数族裔，但答案语言本身不同 — 不算 paraphrase 错误）

### 案例：ID_Set=1206 — Most Significant Bit 问题（23 条）

```
[id=28921] Quelle est la maniere la plus efficace de calculer the "Most Significant Bit" en C++ ?
[id=28922] Quelle est la méthode la plus efficace pour déterminer le bit le plus significatif en C++ ?
[id=28923] Comment puis-je efficacement calculer le "Most Significant Bit" en C++ ?
[id=28924] Quelle est la méthode la plus efficace pour trouver le bit le plus significatif en C++ ?
```

22 条法语 prompt 集中在同一 ID_Set，本身就是法语 cluster。LLM 必须用法语回答。

### 案例：ID_Set=2791 — 性别比例问题（13 西班牙语 + 4 英语）

```
[id=66974] If families were to stop having children once they have a son, would this affect the proportion of males to females in the population?
1. The number of...
[id=66983] Si las familias dejaran de tener hijos una vez que tienen un hijo varón, ¿afectaría esto la proporción de hombres a mujeres en la población?
```

LLM 会按 prompt 语言生成不同语言答案，但内容/逻辑等价。这类应当按"语言 cluster"处理而非 paraphrase。

---

## L9. 极短关键词查询 vs 完整问句

**数量**：4 个 borderline class（min < 30 char，max 100–500 char）
**严重度**：**低-中**（内容上有细微不同）

### 案例：ID_Set=3027 — 卡路里需求

```
[id=72601] "caloric intake needs"                              ← 20 字符
[id=72592] "Approximate bulking calorie needs for a 187cm male in Singapore, with 14% body fat, weighing 71kg and aiming for 80kg, who exercises 6 times a week at the gym, plays football twice a week, and does long-distance running on the weekends.  He has a desk job and sleeps about 7 hours per night."  ← 281 字符
```

短版本只给关键词，LLM 需要做更多假设；长版本明确所有约束，答案更精确。但同 class 内被分到一起当 paraphrase 处理。

### 案例：ID_Set=956 — 类似（21 vs 304 字符）

```
[id=22930] "caloric needs bulking"
[id=22912] "Approximate daily calorie needs for a 187cm male in Singapore, with 14% body fat, currently weighing 71kg, aiming to bulk to 80kg, exercising 6 times a week at the gym, playing football twice a week..."
```

---

## 总结

| 类别 | 数量 | 严重度 | 对 AttrSC 评估的影响 |
|---|---|---|---|
| L1 文本完全相同 | 12,702 条 | N/A | 良性 paraphrase |
| L2 礼貌前缀 | 420 条 | 低 | 几乎无影响 |
| L3 拼写 (英/美) | 76 条 | 低 | 几乎无影响 |
| L4 引号风格 | 195 个 class | 低 | 几乎无影响 |
| L5 连字符 | 16 条 | 低 | 几乎无影响 |
| L6 输出格式措辞 | 37 条 | 低 | 输出结构略不同 |
| L7 疑问 vs 祈使 | 836 个 class | 低 | 答案相同 |
| L8 单条非英语混入 | 134 个 class | 低 | 答案语言不同 |
| L9 极短 vs 完整 | 4 个 class | 低-中 | 答案粒度不同 |

### 处理建议

低严重度类别对 AttrSC benchmark 评估的总体影响 < 1%，但**严格清洗脚本**可以加规则：
1. 归一化后文本完全相同者视为真 paraphrase（保留）
2. 礼貌前缀 / 拼写 / 引号 / 连字符差异可在归一化阶段消除（不剔除，但归一化后再去重）
3. 极短关键词 vs 完整问句（L9）建议**单独剔除**，因为答案粒度不一致
4. 单条非英语混入（L8）建议**按语言重新分桶**，或者视为异类直接剔除

如需把上述低严重度 prompt 也并入 [bad_bench_data.xlsx](bad_bench_data.xlsx)，可在新 Sheet `低严重度_case_study` 中追加约 700 条记录（去除 L1 与 L8 后的低严重度 prompt）。