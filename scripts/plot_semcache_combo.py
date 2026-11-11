"""Render the verified SemBenchmarkCombo comparison as PDF, SVG and PNG.

Use the existing plotting environment without changing the experiment runtime:
  /root/miniforge3/envs/mvr-cache/bin/python scripts/plot_semcache_combo.py CAMPAIGN
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


STYLE = {"font.family": "DejaVu Sans", "font.size": 9,
         "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 9,
         "ytick.labelsize": 8.5, "axes.linewidth": .7,
         "pdf.fonttype": 42, "svg.fonttype": "none"}
METHODS = ("attrsc", "krites", "cortex")
NAMES = ("AttrSC", "Krites", "Cortex")
COLORS = ("#0072B2", "#E69F00", "#009E73")
MARKERS = ("o", "s", "^")


def plot(campaign):
    validation = json.loads((campaign / "validation.json").read_text())
    if validation["status"] != "passed":
        raise ValueError("figure requires verified full results")
    aggregate = {s["method"]: s for s in json.loads((campaign / "aggregate.json").read_text())}
    with (campaign / "per_seed.csv").open() as stream:
        runs = list(csv.DictReader(stream))
    panels = (("hit_rate", 100, "(a) Cache hit rate", "Cache hit rate (%)"),
              ("class_hit_precision", 100, "(b) Class agreement among hits", "Class-label agreement (%)"),
              ("classification_answer_hit_precision", 100, "(c) Classification answer agreement", "Source-answer agreement (%)"),
              ("judge_calls", 1, "(d) Online verification", "Online judge calls / order"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.25))
        for ax, (metric, scale, title, ylabel) in zip(axes.flat, panels):
            means = [aggregate[m][metric + "_mean"] * scale for m in METHODS]
            errors = [aggregate[m][metric + "_std"] * scale for m in METHODS]
            top = 100 if "precision" in metric else max(1, max(v + 3 * e for v, e in zip(means, errors)) * 1.28)
            ax.bar(range(3), means, width=.62, color=COLORS, alpha=.8, edgecolor="#333333", linewidth=.6)
            ax.errorbar(range(3), means, yerr=errors, color="#111111", fmt="none", capsize=3, linewidth=1)
            for index, method in enumerate(METHODS):
                points = [float(r[metric]) * scale for r in sorted(runs, key=lambda r: int(r["seed"]))
                          if r["method"] == method]
                if len(points) != 3:
                    raise ValueError("expected three seed points per method")
                ax.scatter([index - .13, index, index + .13], points, s=18, marker=MARKERS[index],
                           c="#222222", edgecolors="white", linewidths=.45, zorder=4, clip_on=False)
                text = f"{means[index]:.2f}" if scale == 100 else f"{means[index]:,.1f}"
                ax.text(index, means[index] + errors[index] + top * .045, text,
                        ha="center", va="bottom", fontsize=8.5)
            ax.set(xticks=range(3), xticklabels=NAMES, ylim=(0, top), ylabel=ylabel, title=title)
            ax.set_xlabel("Cache method")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.yaxis.grid(True, color="#E5E7EB", linewidth=.6)
        fig.tight_layout(rect=(0, .15, 1, 1), w_pad=2.2, h_pad=2)
        fig.text(.015, .075, "SemBenchmarkCombo: 27,500 requests/order; GTE; source-answer MISS replay; thresholds 0.85 / 0.85 / 0.90.",
                 fontsize=8, va="bottom")
        fig.text(.015, .025, "Mean +/- sample SD; markers: seeds 42, 43, 44. Both agreement measures are proxies, not independent answer correctness.",
                 fontsize=8, va="bottom")
        for extension in ("pdf", "svg", "png"):
            fig.savefig(campaign / f"comparison.{extension}", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    caption = ("On SemBenchmarkCombo, AttrSC avoids online LLM verification; the three fixed configurations differ in reuse and class agreement. "
               "Bars show means over seeds 42, 43 and 44; whiskers show one sample standard deviation and markers show individual seeds. "
               "Each order contains all 27,500 requests, uses bundled GTE query vectors, and replays source answers after MISS; "
               "AttrSC/Krites use cosine 0.85 and Cortex uses 0.90, with Qwen3.5:9b online verification enabled for Cortex/Krites. "
               "Class agreement compares (dataset_name, ID_Set), whereas classification answer agreement compares the actual cached answer with the source answer on classification HITs; "
               "neither is independent truth, and singleton LM Arena classes count every HIT as a class mismatch. "
               "The experiment uses the repository's append-style Krites promotions and does not calibrate methods to equal risk.")
    (campaign / "figure_caption.txt").write_text(caption + "\n")
    (campaign / "plot_environment.json").write_text(json.dumps({"python": platform.python_version(),
        "matplotlib": matplotlib.__version__, "style": STYLE, "inputs": ["aggregate.json", "per_seed.csv", "validation.json"]}, indent=2))
    print(campaign / "comparison.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    plot(parser.parse_args().campaign.resolve())
