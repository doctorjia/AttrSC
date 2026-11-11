"""Reproducible threshold-rationale figure from the complete local pair scan.

Run with /root/miniforge3/envs/mvr-cache/bin/python (Matplotlib available).
This is a descriptive figure; it does not calibrate the answer-label threshold.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib import ticker
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "lmarena_query_answer_similarity_20261111"
BLUE, GREY, DARK, ORANGE = "#0072B2", "#DDE4EB", "#34424E", "#B86000"
GRID = "#E5E9ED"


def main():
    paths = [DATA / "semantic_pairs_qsim_0p70_0p80.parquet",
             DATA / "semantic_pairs_qsim_gt_0p80_recomputed.parquet"]
    pairs = pd.concat([pd.read_parquet(p, columns=["query_sim", "answer_sim"])
                       for p in paths], ignore_index=True).astype("float64")
    q, a = pairs.query_sim.to_numpy(), pairs.answer_sim.to_numpy()
    assert len(q) == 2129516 and np.isfinite(pairs.to_numpy()).all()
    positive = a >= .8
    low, high = q <= .8, q > .8
    assert low.sum() == 1872522 and high.sum() == 256994
    assert positive[low].sum() == 50625 and positive[high].sum() == 61417
    low_rate, high_rate = positive[low].mean(), positive[high].mean()
    cohort = pd.DataFrame([
        {"query_group": "[0.70,0.80]", "pairs": int(low.sum()),
         "answer_ge_0p8": int(positive[low].sum()), "positive_fraction": low_rate},
        {"query_group": "(0.80,1.00]", "pairs": int(high.sum()),
         "answer_ge_0p8": int(positive[high].sum()), "positive_fraction": high_rate},
    ])
    cohort["answer_lt_0p8"] = cohort.pairs - cohort.answer_ge_0p8
    cohort.to_csv(OUT / "cohort_comparison.csv", index=False)

    fine = pd.read_csv(DATA / "answer_similarity_by_query_bin_0p7_to_1_fine.csv")
    assert fine.n_pairs.sum() == len(q)
    bin_masks = [
        (q >= .7) & (q < .75), (q >= .75) & (q <= .8),
        (q > .8) & (q < .85), (q >= .85) & (q < .9),
        (q >= .9) & (q < .95), (q >= .95) & (q < .98), q >= .98,
    ]
    for row, mask in zip(fine.itertuples(index=False), bin_masks, strict=True):
        assert int(mask.sum()) == row.n_pairs
        assert int(positive[mask].sum()) == row.answer_ge_0_8_count
        assert np.isclose(positive[mask].mean(), row.answer_ge_0_8_rate)
    thresholds = np.array([.7, .75, .8, .85, .9])
    sweep = []
    for t in thresholds:
        keep = q > t if t == .8 else q >= t
        count, positives = int(keep.sum()), int(positive[keep].sum())
        sweep.append({"query_threshold": t, "pairs": count, "proxy_positive_pairs": positives,
                      "positive_prevalence": positives / count,
                      "positive_retention_vs_qge0p7": positives / positive.sum(),
                      "candidate_retention_vs_qge0p7": count / len(q)})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(OUT / "query_threshold_sweep.csv", index=False)
    selected = sweep[sweep.query_threshold == .8].iloc[0]

    # Counts, not density: each retained pair contributes exactly once.
    q_edges = np.linspace(.7, 1., 31)
    a_edges = np.linspace(-.15, 1.0, 24)
    # Float32 dot products can exceed one by roundoff. Clip only the display;
    # all threshold statistics above continue to use the original scores.
    a_plot = np.clip(a, -1., 1.)
    counts, _, _ = np.histogram2d(q, a_plot, bins=[q_edges, a_edges])
    assert int(counts.sum()) == len(q)
    hist = []
    for i in range(len(q_edges)-1):
        for j in range(len(a_edges)-1):
            hist.append({"query_low": q_edges[i], "query_high": q_edges[i+1],
                         "answer_low": a_edges[j], "answer_high": a_edges[j+1],
                         "pairs": int(counts[i,j])})
    pd.DataFrame(hist).to_csv(OUT / "joint_histogram.csv", index=False)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.labelsize": 11, "axes.titlesize": 11.6,
        "xtick.labelsize": 10.8, "ytick.labelsize": 10.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8B969F", "axes.linewidth": .7,
        "text.color": DARK, "axes.labelcolor": DARK,
        "xtick.color": DARK, "ytick.color": DARK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(9.6, 5.0))
    gs = fig.add_gridspec(1, 3, left=.066, right=.985, bottom=.33, top=.79,
                         wspace=.66, width_ratios=[1.02, 1.0, 1.08])
    ax1, ax2, ax3 = [fig.add_subplot(gs[0,i]) for i in range(3)]
    fig.text(.066, .972, "Query filtering enriches high-answer-similarity pairs",
             fontsize=14, weight="bold", va="top")
    fig.text(.066, .918, "Query .70–.80: 2.70% positives  →  Query >.80: 23.90% positives (8.84×)",
             fontsize=10.8, color="#53616D", va="top")

    # (a) The lower-right quadrant is deliberately retained and visible.
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("white")
    mesh = ax1.pcolormesh(q_edges, a_edges, np.ma.masked_equal(counts.T, 0),
                         cmap=cmap, norm=LogNorm(vmin=1, vmax=counts.max()),
                         shading="flat", rasterized=False)
    ax1.axvline(.8, color=ORANGE, ls=(0,(4,2)), lw=1.2)
    ax1.axhline(.8, color=ORANGE, ls=(0,(4,2)), lw=1.2)
    ax1.set(xlim=(.7,1), ylim=(-.15,1), xlabel="Query cosine", ylabel="Answer cosine")
    ax1.set_xticks([.7,.8,.9,1.]); ax1.set_yticks([0,.4,.8,1.])
    ax1.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax1.set_title("(a) Joint pair distribution", loc="left", pad=12, weight="bold")
    cax = fig.add_axes([ax1.get_position().x0, .17, ax1.get_position().width, .026])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=[1,100,10000])
    cb.solids.set_rasterized(False)
    cb.ax.tick_params(labelsize=10.8, length=3)
    cb.set_label("Pairs per bin (log scale)", fontsize=10.8, labelpad=2)

    # (b) Equal-length bars reveal within-bin prevalence despite unequal volumes.
    ypos = np.arange(len(fine))
    rates = fine.answer_ge_0_8_rate.to_numpy() * 100
    labels = [".70–.75", ".75–.80", ".80–.85", ".85–.90", ".90–.95", ".95–.98", ".98–1.00"]
    ax2.barh(ypos, rates, color=BLUE, height=.64, label="Answer ≥ .80", zorder=3)
    ax2.barh(ypos, 100-rates, left=rates, color=GREY, height=.64,
             label="Answer < .80", zorder=2)
    for i, rate in enumerate(rates):
        ax2.text(104, i, f"{rate:.1f}%", va="center", ha="left", fontsize=10.8, clip_on=False)
    ax2.set_yticks(ypos, labels)
    ax2.set_ylim(6.65,-.7)
    ax2.set_xlim(0,100)
    ax2.set_xticks([0,50,100])
    ax2.xaxis.set_major_formatter(ticker.PercentFormatter(100, decimals=0))
    ax2.set_xlabel("Share within query bin")
    ax2.tick_params(axis="y", length=0, pad=5)
    ax2.set_title("(b) High-answer fraction", loc="left", pad=12, weight="bold")
    ax2.axhline(1.5, color=ORANGE, ls=(0,(4,2)), lw=1.2, zorder=4)
    ax2.legend(loc="upper left", bbox_to_anchor=(0,-.27), frameon=False,
               fontsize=10.8, borderaxespad=0, handlelength=1.1, labelspacing=.3)

    # (c) Both percentages use a single axis, with their denominators named.
    ax3.plot(thresholds, sweep.positive_prevalence*100, "o-", color=BLUE,
             lw=1.7, ms=4.6, label="Positive prevalence")
    ax3.plot(thresholds, sweep.positive_retention_vs_qge0p7*100, "s--", color=DARK,
             lw=1.4, ms=4.4, label="Positive retention")
    ax3.axvline(.8, color=ORANGE, ls=(0,(4,2)), lw=1.2, zorder=0)
    for value in [selected.positive_prevalence*100, selected.positive_retention_vs_qge0p7*100]:
        ax3.scatter([.8],[value],s=75, facecolors="none", edgecolors=ORANGE, linewidths=1.3,zorder=5)
        ax3.annotate(f"{value:.1f}%", (.8,value), xytext=(6,4), textcoords="offset points",
                     fontsize=10.8, color=DARK)
    ax3.set(xlim=(.692,.908), ylim=(0,105), xlabel="Minimum query cosine", ylabel="Fraction (%)")
    ax3.set_xticks(thresholds)
    ax3.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax3.set_yticks([0,25,50,75,100])
    ax3.grid(axis="y",color=GRID,lw=.6)
    ax3.set_axisbelow(True)
    ax3.set_title("(c) Threshold trade-off",loc="left",pad=12,weight="bold")
    ax3.legend(loc="upper left",bbox_to_anchor=(0,-.27),frameon=False,
               fontsize=10.8,borderaxespad=0,handlelength=1.5,labelspacing=.3)
    fig.text(.066,.045,
             "LM Arena 140k-derived QA: 128,750 unique prompts; 2,129,516 pairs with query cosine ≥ 0.70.",
             fontsize=10.8,color="#53616D",va="bottom")
    fig.text(.066,.007,
             "Positive = answer cosine ≥ 0.80 (proxy). Retention baseline: query ≥ 0.70. Amber dashed: 0.80.",
             fontsize=10.8,color="#53616D",va="bottom")
    for suffix in ["png","pdf","svg"]:
        fig.savefig(OUT / f"threshold_rationale.{suffix}",dpi=300)
    plt.close(fig)

    caption = (
        "Query-similarity filtering enriches high-answer-similarity pairs while preserving low-answer-similarity contrasts. "
        "(a) Log-count joint histogram of query and answer cosine, with both 0.80 cutoffs marked; "
        "(b) within-query-bin proportions, where blue indicates answer cosine >=0.80; "
        "(c) positive-proxy prevalence among retained pairs and retention of positive-proxy pairs relative to query cosine >=0.70. "
        f"The positive fraction rises from {low_rate:.2%} (50,625/1,872,522 pairs) for query cosine in [0.70,0.80] "
        f"to {high_rate:.2%} (61,417/256,994 pairs) for query cosine >0.80 "
        f"({high_rate/low_rate:.2f}x enrichment), while retaining "
        f"{selected.positive_retention_vs_qge0p7:.1%} of observed proxy positives in "
        f"{selected.candidate_retention_vs_qge0p7:.1%} of observed pairs. "
        "All scores use normalized Qwen3-Embedding-8B vectors, exact-prompt deduplication, one canonical source answer per prompt, "
        "and one observation per unordered pair; 128,750 prompts yield 2,129,516 pairs with query cosine >=0.70. "
        "Roundoff above a cosine of one is clipped for histogram display only. "
        "The answer threshold is an equivalence proxy, not an answer-based inclusion filter or independently validated ground truth.\n"
    )
    (OUT / "caption.txt").write_text(caption)
    metadata = {
        "sources": [{"path":str(p),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],
        "population": "All 128750 exact-prompt-deduplicated questions from local LM Arena 140k-derived QA",
        "scanned_query_pairs": 8288216875, "included_query_pairs":len(q),
        "observed_query_range": [float(q.min()), float(q.max())],
        "answer_proxy_threshold": .8, "answer_filter": "none",
        "low_query_pairs":int(low.sum()), "low_query_positive_pairs":int(positive[low].sum()),
        "high_query_pairs":int(high.sum()), "high_query_positive_pairs":int(positive[high].sum()),
        "low_query_positive_fraction":float(low_rate), "high_query_positive_fraction":float(high_rate),
        "positive_prevalence_ratio":float(high_rate/low_rate),
        "high_query_negative_pairs":int((~positive[high]).sum()),
        "query_histogram_bin_width":.01, "answer_histogram_bin_width":.05,
        "histogram_display_clipping": {
            "range": [-1., 1.], "answer_values_clipped": int(np.count_nonzero(a != a_plot)),
            "raw_answer_min": float(a.min()), "raw_answer_max": float(a.max()),
            "scope": "Histogram display only; all reported threshold statistics use original scores.",
        },
        "histogram_counts_reconciled":int(counts.sum())==len(q),
        "figure_size_inches":[9.6,5.0], "minimum_font_points":10.8,
        "minimum_font_points_at_7p2in_width":10.8*7.2/9.6,
        "limitations":[
            "No answer distribution is claimed below query cosine 0.70.",
            "No optimality or natural discontinuity at 0.80 is established.",
            "Answer cosine >=0.80 is a proxy requiring independent calibration for reusability claims.",
            "Lower-similarity pairs still contain 50,625 proxy positives; scarcity refers to prevalence, not their absolute count.",
            "At query >0.80, 195,577 low-answer-similarity pairs remain useful contrasts and are retained in AnswerReuse-Arena.",
            "All observations are pair-weighted; shared endpoints are not independent samples.",
            "Recomputation includes one additional floating-point-boundary negative pair compared with the frozen 256,993-pair benchmark.",
        ],
    }
    (OUT / "figure_data.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(cohort.to_string(index=False))
    print(sweep.to_string(index=False))
    print("Saved threshold_rationale.png/.pdf/.svg and caption.txt")


if __name__ == "__main__":
    main()
