# CRAG Offline Pipeline — Dataset & ContentDB Documentation

**构建日期：** 2026-06-03  
**构建耗时：** ~34 分钟  
**产物路径：** `cache/crag_enriched_local.pkl`（646 MB）

---

## 1. 源数据

| 字段 | 值 |
|------|----|
| 文件 | `datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2` |
| 格式 | JSON Lines，bz2 压缩 |
| 问题数 | 2,706 条（Task 1 & 2 dev split） |
| 搜索结果/问题 | 最多 5 条 |
| 原始 doc 数 | 13,530 条（含重复 URL） |
| URL 去重后 | 9,703 条 |
| 丢弃（无文本） | 178 条 |

### 1.1 CRAG 字段说明

每条 JSONL 行结构（问题级别）：

```
{
  "interaction_id": str,       # 问题唯一 ID
  "query": str,                # 问题文本
  "answer": str,               # 金标答案
  "domain": str,               # finance / movie / open / sports / music
  "question_type": str,        # 见 §1.2
  "static_or_dynamic": str,    # static / slow-changing / fast-changing / real-time
  "split": int,                # 0 or 1（官方划分）
  "query_time": str,           # 问题时间戳
  "search_results": [          # 每条最多 5 个搜索结果
    {
      "page_url": str,
      "page_name": str,
      "page_snippet": str,     # 搜索引擎摘要（clean text，推荐使用）
      "page_result": str,      # 原始爬取页面（可能含 HTML）
    }, ...
  ]
}
```

### 1.2 标签分布

**domain（5 类）：**

| domain | 文档数 |
|--------|--------|
| finance | 2,148 |
| movie | 2,142 |
| open | 2,098 |
| sports | 1,927 |
| music | 1,388 |

**question_type（8 类）：**

| question_type | 文档数 | 用途 |
|---------------|--------|------|
| simple | 2,516 | warmup 主体 |
| simple_w_condition | 1,522 | warmup + typed_hard_neg |
| comparison | 1,206 | typed_hard_neg |
| aggregation | 1,165 | typed_hard_neg |
| false_premise | 1,142 | typed_hard_neg |
| set | 954 | novel |
| multi-hop | 795 | novel |
| post-processing | 403 | novel |

---

## 2. 文本提取策略（3 种情况）

原始 `page_result` 字段为直接爬取的 HTML，直接使用会导致 spaCy NER 提取到大量噪声实体（DOCTYPE、JS 变量名等）。采用以下优先级：

| Case | 条件 | 处理方式 | 文档数 |
|------|------|----------|--------|
| 1 | `page_snippet` 非空 | `html.unescape(snippet)[:5000]` | 8,755（90.2%） |
| 2 | `page_snippet` 为空，`page_result` 非空 | 去除 HTML 标签后截取 `[:20000]`，结果截取 `[:5000]` | 948（9.8%） |
| 3 | 两者均为空 | 丢弃 | 178 |

Case 2 触发原因：JS 渲染的 SPA 页面（如 Twitter/Reddit 嵌入内容）缺少 meta description，搜索引擎无法提取 snippet。

每篇文档的 `meta.text_source` 字段记录实际走的是哪个 case（`"snippet"` 或 `"html_strip"`）。

---

## 3. ContentDB Schema

### Document 数据类

```python
@dataclass
class Document:
    doc_id: str                          # MD5(page_url)[:16]
    text: str                            # 提取后文本，≤5000 chars
    embedding: np.ndarray                # shape=(768,), float32, L2归一化
    meta: dict                           # 见下
    # spaCy NER 提取的 typed attribute 字段
    entity_embs: list[np.ndarray]        # 每个实体名的 BGE 嵌入，shape=(768,)
    entity_names: list[str]              # PERSON/ORG/PRODUCT/EVENT/WORK_OF_ART/NORP/FAC
    geo_embs: list[np.ndarray]           # GPE/LOC 的 BGE 嵌入
    geo_names: list[str]                 # GPE/LOC 名称
    time_ranges: list[tuple[float,float]]# (start_ts, end_ts) Unix 时间戳对
    numeric_vals: list[float]            # MONEY/QUANTITY/PERCENT/CARDINAL/ORDINAL
```

### meta 字段

```python
meta = {
    "url": str,              # 原始 page_url
    "title": str,            # page_name
    "domain": str,           # finance/movie/open/sports/music
    "question_type": str,    # 该文档出现在哪个问题类型的搜索结果里
    "text_source": str,      # "snippet" 或 "html_strip"
}
```

### ContentDB 容器

```python
class ContentDB:
    dim: int = 768
    _docs: dict[str, Document]   # doc_id → Document
    _ids: list[str]              # 插入顺序
    _matrix: np.ndarray          # (N, 768) 行归一化，用于余弦检索
```

---

## 4. Attribute 覆盖率统计

| 属性 | 覆盖文档数 | 覆盖率 | 每文档平均值数量 |
|------|-----------|--------|-----------------|
| entity_names | 9,490 | 97.8% | 17.34 |
| geo_names | 6,676 | 68.8% | 3.32 |
| time_ranges | 6,682 | 68.9% | 3.54 |
| numeric_vals | 6,494 | 66.9% | 4.27 |

文本长度（chars）：mean=1,779 | median=1,599 | min=58 | max=5,000

---

## 5. 构建流程

```
datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2
        │
        ▼ _collect_raw_docs()
  bz2 逐行读取 → 3-case 文本提取 → URL MD5 去重
  → 9,703 个 {doc_id, text, meta} 字典
        │
        ▼ TextEncoder(BAAI/bge-base-en-v1.5, batch_size=64)
  批量编码 text → embedding (768d)
        │
        ▼ DocEnricher.enrich_batch()
  spaCy en_core_web_sm NER → entity/geo/time/numeric 字段
  单次批量 encoder.encode() 调用覆盖所有实体/地理名称文本
        │
        ▼ ContentDB.add_attributed()
  写入内存，每 10 批（640 docs）checkpoint 保存到 pkl
        │
        ▼ cache/crag_enriched_local.pkl (646 MB, pickle protocol 4)
```

### 关键脚本

| 脚本 | 功能 |
|------|------|
| `experiments/build_crag_db.py` | 离线 ContentDB 构建，支持 `--rebuild` 和 resume |
| `experiments/gen_crag_warmup.py` | 生成 warmup.jsonl + test_no_para.jsonl |
| `data_pipeline/load_crag.py` | 实验时流式加载 CRAG QAExample |

---

## 6. Baseline 隔离设计

Baselines（GPTCache、vCache、CacheCraft）共享同一个 ContentDB，但只能访问 `text` 和 `embedding` 字段，不暴露 typed attribute 层：

- **`ContentDB.search_basic(q_emb, top_k)`** — 返回 attribute 字段清空的 `Document` 副本
- **`DenseRetriever.retrieve()`** — 内部调用 `search_basic()`，包括 `retrieve_with_seed()` 中的 seed 文档

AttrSC pipeline 使用 **`ContentDB.search()`**，返回完整 `Document`（含所有 attribute 字段）。

---

## 7. 复现命令

```bash
# 完整构建（~34 分钟，需要 spaCy en_core_web_sm + BAAI/bge-base-en-v1.5）
python -m experiments.build_crag_db \
    --crag datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2 \
    --out  cache/crag_enriched_local.pkl \
    --batch-size 64

# 中断后恢复（自动跳过已处理 doc_id）
python -m experiments.build_crag_db \
    --crag datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2 \
    --out  cache/crag_enriched_local.pkl

# 从零重建（忽略已有 pkl）
python -m experiments.build_crag_db ... --rebuild

# 生成 warmup + test set
python -m experiments.gen_crag_warmup \
    --crag datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2 \
    --out  cache/crag_balanced \
    --warmup 200 --hard-neg 150 --novel 150
```

---

## 8. 已知限制

- `question_type` 存储的是该文档**首次出现时**关联问题的类型，同一 URL 可能在多个不同类型问题的搜索结果中出现，仅保留第一次的标签
- dateutil 对非标准美国时区缩写（ET/EDT/EST/CT）会产生 `UnknownTimezoneWarning`，回退为点时间戳，不影响功能
- 9.8% 的文档走 HTML 去标签路径，NER 质量略低于 snippet 路径（HTML 残留空白/格式字符）
