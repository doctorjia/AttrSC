# AttrHC P0优化设计文档：多维AttrType覆盖度建模

## 1. 背景与目标

### 1.1 当前问题

当前 `CacheEntry.phi()` 中 `b` (breadth) 的计算：
```python
n_cov = sum(1 for bk in self.buckets.values() if bk.payloads)
b = n_cov / max(1, n_types)  # 单一标量
```

**问题**：这是单一标量，丢失了类型级别的信息：
- 无法诊断"entity覆盖很好但time很弱"的具体问题
- 无法区分"覆盖6种类型但每种只有1个查询" vs "覆盖6种类型但每种有10个变体"
- 与FastMem等论文的单维语义相比，没有结构化优势

### 1.2 优化目标

引入多维AttrType覆盖度向量 `b_vec = [entity, time, numeric, geo, category]`，在以下场景使用：

1. **Cache Entry诊断**：可以分析每个维度的覆盖情况
2. **Lookup决策**：判断entry是否匹配特定类型的sub-goal
3. **Skyline多样性计算**：基于多维向量计算多样式度量

## 2. 设计方案

### 2.1 新增数据结构

```python
class AttrCoverage:
    """多维AttrType覆盖度向量"""

    # 每个维度的覆盖状态
    entity: float      # [0, 1], 归一化的entity覆盖度
    time: float        # [0, 1], 归一化的时间覆盖度
    numeric: float     # [0, 1], 归一化的数值覆盖度
    geo: float         # [0, 1], 归一化的地理覆盖度
    category: float    # [0, 1], 归一化的类别覆盖度

    @property
    def b_scalar(self) -> float:
        """转换为标量breadth，用于兼容现有phi()"""
        return (self.entity + self.time + self.numeric + self.geo + self.category) / 5

    @property
    def covered_types(self) -> list[AttrType]:
        """返回被覆盖的类型列表"""
        ...

    @property
    def diversity_score(self) -> float:
        """计算覆盖多样性分数（用于skyline）"""
        ...
```

### 2.2 计算方法

每个维度的覆盖度计算：

```
entity_cov = min(1.0, log1p(n_entity_payloads) / log1p(entity_norm))
time_cov = min(1.0, log1p(n_time_payloads) / log1p(time_norm))
numeric_cov = min(1.0, log1p(n_numeric_payloads) / log1p(numeric_norm))
geo_cov = min(1.0, log1p(n_geo_payloads) / log1p(geo_norm))
category_cov = min(1.0, log1p(n_category_payloads) / log1op(category_norm))
```

其中 `norm` 是该类型的payload数量上限（建议设为10）。

### 2.3 兼容性设计

**保持现有phi()接口不变**，内部使用新的AttrCoverage计算：

```python
def phi(self, ...) -> np.ndarray:
    # 现有逻辑保持不变
    # b_scalar = self.attr_coverage.b_scalar
    # 但如果需要更细粒度的信息，使用 self.attr_coverage
```

### 2.4 Skyline维护的调整

在 `SkylineMaintainer` 中：
- 对于需要计算多样式的场景，使用 `AttrCoverage.diversity_score`
- 对于现有HV计算，继续使用 `phi()` 返回的4-dim向量

## 3. 实现计划

### 3.1 文件修改

| 文件 | 修改内容 |
|------|----------|
| `attrhc/cache/entry.py` | 新增 `AttrCoverage` 类，修改 `CacheEntry` |
| `attrhc/cache/attrhc.py` | 调整 lookup 逻辑 |
| `attrhc/cache/skyline/maintainer.py` | 调整 skyline 计算（如果需要） |

### 3.2 新增API

```python
# CacheEntry 新增方法
entry.attr_coverage  # property, 返回 AttrCoverage
entry.coverage_vector()  # 返回 numpy array [5]

# 用于诊断
entry.coverage_report()  # 返回 dict，每个维度的详细状态
```

## 4. 测试计划

### 4.1 单元测试

- `test_attr_coverage_calculation()`
- `test_coverage_vector_dimensions()`
- `test_b_scalar_equivalence()`

### 4.2 集成测试

- CRAG数据集上的 `cache_hit_rate`
- 与baseline的 `F1` 对比

## 5. 风险评估

| 风险 | 缓解措施 |
|------|----------|
| 向后兼容性破坏 | phi()接口保持不变 |
| 性能下降 | coverage计算是lazy的，按需计算 |
| 维度增加导致HV计算复杂 | 仅在需要时计算b_vec，skyline仍用4-dim |

---

*文档版本：v1.0*
*创建时间：2026-05-13*