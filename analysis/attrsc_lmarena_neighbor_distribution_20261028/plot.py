"""Render static overview and exact-N figures from the reviewed CSV outputs.

Requires matplotlib; run analyze.py first. No source data are modified.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()
plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 14, "axes.labelsize": 12,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": "#C6CED7",
    "text.color": "#243341", "axes.labelcolor": "#243341",
    "xtick.color": "#526170", "ytick.color": "#243341",
    "axes.unicode_minus": False, "pdf.fonttype": 42, "svg.fonttype": "none",
})
HIGH, LOW, GRID, INK = "#327DB0", "#DEAA68", "#E5E9EE", "#243341"
g = pd.read_csv(OUT / "by_N_group.csv")
e = pd.read_csv(OUT / "by_exact_N.csv")
s = json.loads((OUT / "summary.json").read_text())


def save(fig, stem):
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=190, facecolor="white", bbox_inches="tight")
    plt.close(fig)


y = np.arange(len(g))
fig, axes = plt.subplots(1, 2, figsize=(15, 8.6), sharey=True, gridspec_kw={"width_ratios": [1.12, 1]})
fig.subplots_adjust(left=.085, right=.975, top=.79, bottom=.17, wspace=.17)
fig.text(.085, .945, "AttrSC_LMArena：相似邻居数量与答案相似度", fontsize=21, weight="bold")
fig.text(.085, .902, "42,580 条去重 query  ·  256,993 个无向相似 pair  ·  语义相似条件：query_sim > 0.8", fontsize=12, color="#526170")
fig.text(.085, .855, "N 中位数 = 1    |    均值 = 12.07    |    76.25% 的 query 满足 N ≤ 5    |    最大 N = 481", fontsize=12)
ax = axes[0]
ax.set_title("各 N 分组的 query 数量与占比", loc="left", pad=18)
ax.barh(y, g.query_count, height=.64, color=HIGH, zorder=3)
ax.set_yticks(y, g.N_group)
ax.invert_yaxis()
ax.set_ylabel("相似邻居数量 N", labelpad=15)
ax.set_xlabel("Query 数量（条）", labelpad=10)
ax.set_xlim(0, 17100)
ax.set_xticks([0, 4000, 8000, 12000])
ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
ax.grid(axis="x", color=GRID, zorder=0)
ax.tick_params(axis="y", length=0, pad=10)
for i, row in g.iterrows():
    ax.text(row.query_count + 230, i, f"{row.query_count:,}  ({row.query_share:.2%})", va="center", fontsize=11)
ax = axes[1]
ax.set_title("组内 answer similarity 比例", loc="left", pad=18)
valid = g.neighbor_incidences > 0
ax.barh(y[valid], g.loc[valid, "answer_ge_08_rate"], height=.64, color=HIGH, label="≥ 0.8", zorder=3)
ax.barh(y[valid], g.loc[valid, "answer_lt_08_rate"], left=g.loc[valid, "answer_ge_08_rate"], height=.64, color=LOW, label="< 0.8", zorder=3)
ax.text(.5, 0, "不适用：N = 0，没有相似邻居", ha="center", va="center", color="#637485", fontsize=11)
for i, row in g.loc[valid].iterrows():
    ax.text(row.answer_ge_08_rate / 2, i, f"{row.answer_ge_08_rate:.2%}", ha="center", va="center", color="white", fontsize=11, weight="bold")
    ax.text(row.answer_ge_08_rate + row.answer_lt_08_rate / 2, i, f"{row.answer_lt_08_rate:.2%}", ha="center", va="center", color=INK, fontsize=11)
ax.set_xlim(0, 1)
ax.set_xticks([0, .25, .5, .75, 1])
ax.xaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
ax.set_xlabel("组内 query—邻居关系占比", labelpad=10)
ax.tick_params(axis="y", left=False, labelleft=False)
ax.grid(axis="x", color=GRID, zorder=0)
ax.legend(loc="lower right", bbox_to_anchor=(1, 1.015), ncol=2, frameon=False, handlelength=1.2, borderaxespad=0)
fig.text(.085, .085, "统计口径：N 不含自身及完全重复的 query；每个无向 pair 对两个端点各计一次，区间组内按邻居数加权。", fontsize=10.5, color="#526170")
fig.text(.085, .05, "N = 0 的 query 仅曾与原始数据中的重复文本配对。图中将长尾合并为区间；每个整数 N 的结果见完整统计表。", fontsize=10.5, color="#526170")
save(fig, "neighbor_answer_overview")

fig, axes = plt.subplots(2, 1, figsize=(14, 9.2), sharex=True)
fig.subplots_adjust(left=.09, right=.975, top=.83, bottom=.12, hspace=.32)
fig.text(.09, .945, "AttrSC_LMArena：逐个整数 N 的完整分布", fontsize=21, weight="bold")
fig.text(.09, .902, "348 个实际出现的 N 取值（0–481）；未出现的 N 不绘制点，不把缺失比例补成 0。", fontsize=12, color="#526170")
observed = e.query_count > 0
ax = axes[0]
ax.set_title("Query 数量（对数纵轴）", loc="left", pad=12)
ax.scatter(e.loc[observed, "N"], e.loc[observed, "query_count"], s=17, c=HIGH, alpha=.85, linewidths=0)
ax.set_yscale("log")
ax.set_ylabel("Query 数量（条）")
ax.set_yticks([1, 10, 100, 1000, 10000])
ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
ax.grid(axis="y", color=GRID)
ax.set_ylim(.65, 22000)
ax.annotate("N=0：11,597", xy=(0, 11597), xytext=(34, 16000), fontsize=10, arrowprops={"arrowstyle": "-", "color": "#9DA9B5"})
ax.annotate("N=1：12,332", xy=(1, 12332), xytext=(75, 4300), fontsize=10, arrowprops={"arrowstyle": "-", "color": "#9DA9B5"})
ax = axes[1]
observed_nonzero = observed & (e.N > 0)
ax.set_title("每个 N 类别的答案相似度比例", loc="left", pad=12)
for field, label, color, marker in [("answer_ge_08_rate", "answer_sim ≥ 0.8", HIGH, "o"), ("answer_lt_08_rate", "answer_sim < 0.8", LOW, "^")]:
    ax.scatter(e.loc[observed_nonzero, "N"], e.loc[observed_nonzero, field], s=18, color=color, marker=marker, alpha=.8, linewidths=0, label=label)
ax.set_ylabel("组内 query—邻居关系占比")
ax.set_xlabel("相似邻居数量 N", labelpad=10)
ax.set_ylim(-.04, 1.04)
ax.set_yticks([0, .25, .5, .75, 1])
ax.yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
ax.set_xlim(-5, 490)
ax.set_xticks([0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 481])
ax.grid(axis="y", color=GRID)
ax.legend(loc="upper right", bbox_to_anchor=(1, 1.21), ncol=2, frameon=False)
fig.text(.09, .035, "每个点对应一个实际出现的 N 类别；尾部部分 N 类别只有 1 条 query，比例波动不能理解为稳定趋势。", fontsize=10.5, color="#526170")
save(fig, "neighbor_answer_exact_N")
print("Created overview and exact-N figures in PNG, PDF, and SVG.")
