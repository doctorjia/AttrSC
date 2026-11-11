#!/usr/bin/env python3
"""Plot the query-similarity distribution for AnswerReuse-Arena semantic pairs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont


INK = "#20252B"
MUTED = "#66717E"
GRID = "#DCE2E8"
BLUE = "#2878B5"
BLUE_LIGHT = "#A8CDE8"
ORANGE = "#D9792B"
BACKGROUND = "#F7F9FB"
WHITE = "#FFFFFF"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def text(draw: ImageDraw.ImageDraw, xy: tuple[float, float], value: str, size: int,
         fill: str = INK, bold: bool = False, anchor: str | None = None) -> None:
    draw.text(xy, value, font=font(size, bold), fill=fill, anchor=anchor)


def xmap(value: float, left: float, right: float) -> float:
    return left + (value - 0.8) / 0.2 * (right - left)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/AnswerReuse-Arena/semantic_pairs.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "analysis/attrsc_lmarena_query_similarity/query_sim_distribution.png"
        ),
    )
    args = parser.parse_args()

    similarities = (
        pq.read_table(args.input, columns=["query_sim"])["query_sim"]
        .combine_chunks()
        .to_numpy(zero_copy_only=False)
        .astype(np.float64)
    )
    if len(similarities) == 0 or not np.isfinite(similarities).all():
        raise ValueError("query_sim must be non-empty and finite")

    n = len(similarities)
    mean = float(np.mean(similarities))
    median = float(np.median(similarities))
    p90 = float(np.quantile(similarities, 0.90))
    p95 = float(np.quantile(similarities, 0.95))
    min_value = float(np.min(similarities))
    max_value = float(np.max(similarities))
    count_over_08 = int(np.sum(similarities > 0.8))
    share_at_least_09 = float(np.mean(similarities >= 0.9))

    width, height = 1800, 980
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)

    text(draw, (80, 54), "LM Arena semantic-pair query similarity", 38, bold=True)
    text(
        draw,
        (80, 107),
        f"Distribution across {n:,} unique semantic pairs; inclusion rule: query_sim > 0.8",
        21,
        MUTED,
    )

    # Summary cards
    cards = [
        ("PAIRS > 0.8", f"{count_over_08:,}"),
        ("MEDIAN", f"{median:.4f}"),
        ("MEAN", f"{mean:.4f}"),
        ("P90", f"{p90:.4f}"),
        ("SHARE >= 0.90", f"{share_at_least_09:.1%}"),
    ]
    card_y0, card_y1 = 150, 260
    gap = 18
    card_width = (width - 160 - gap * (len(cards) - 1)) / len(cards)
    for index, (label, value) in enumerate(cards):
        x0 = 80 + index * (card_width + gap)
        x1 = x0 + card_width
        draw.rounded_rectangle((x0, card_y0, x1, card_y1), radius=14, fill=WHITE)
        text(draw, (x0 + 20, card_y0 + 18), label, 15, MUTED, bold=True)
        text(draw, (x0 + 20, card_y0 + 49), value, 29, INK, bold=True)

    # Panels
    panel_top, panel_bottom = 304, 880
    panel_gap = 34
    panel_width = (width - 160 - panel_gap) / 2
    left_panel = (80, panel_top, 80 + panel_width, panel_bottom)
    right_panel = (80 + panel_width + panel_gap, panel_top, width - 80, panel_bottom)
    for panel in (left_panel, right_panel):
        draw.rounded_rectangle(panel, radius=16, fill=WHITE)

    # Histogram panel
    px0, py0, px1, py1 = left_panel
    text(draw, (px0 + 28, py0 + 24), "Histogram", 24, bold=True)
    text(draw, (px0 + 28, py0 + 59), "Bin width = 0.005; count of unique pairs", 16, MUTED)
    plot_left, plot_right = px0 + 78, px1 - 30
    plot_top, plot_bottom = py0 + 112, py1 - 70
    edges = np.linspace(0.8, 1.0, 41)
    counts, _ = np.histogram(similarities, bins=edges)
    ymax = int(np.ceil(counts.max() / 5000) * 5000)
    for tick in range(0, ymax + 1, 10000):
        y = plot_bottom - tick / ymax * (plot_bottom - plot_top)
        draw.line((plot_left, y, plot_right, y), fill=GRID, width=1)
        text(draw, (plot_left - 12, y), f"{tick // 1000}k", 14, MUTED, anchor="rm")
    bar_gap = 2
    for left, right, count in zip(edges[:-1], edges[1:], counts):
        bx0 = xmap(float(left), plot_left, plot_right) + bar_gap / 2
        bx1 = xmap(float(right), plot_left, plot_right) - bar_gap / 2
        by0 = plot_bottom - count / ymax * (plot_bottom - plot_top)
        draw.rectangle((bx0, by0, bx1, plot_bottom), fill=BLUE_LIGHT, outline=BLUE)
    for value, color, label in ((median, ORANGE, "median"), (p90, INK, "P90")):
        x = xmap(value, plot_left, plot_right)
        draw.line((x, plot_top, x, plot_bottom), fill=color, width=3)
        text(draw, (x + 7, plot_top + 3), f"{label} {value:.3f}", 14, color)
    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=INK, width=2)

    # ECDF panel
    px0, py0, px1, py1 = right_panel
    text(draw, (px0 + 28, py0 + 24), "Empirical cumulative distribution", 24, bold=True)
    text(draw, (px0 + 28, py0 + 59), "Share of pairs at or below each query similarity", 16, MUTED)
    plot_left, plot_right = px0 + 78, px1 - 30
    plot_top, plot_bottom = py0 + 112, py1 - 70
    for pct in np.linspace(0.0, 1.0, 6):
        y = plot_bottom - pct * (plot_bottom - plot_top)
        draw.line((plot_left, y, plot_right, y), fill=GRID, width=1)
        text(draw, (plot_left - 12, y), f"{pct:.0%}", 14, MUTED, anchor="rm")
    ordered = np.sort(similarities)
    sample_indices = np.unique(np.linspace(0, n - 1, min(n, 3000)).astype(int))
    points = [
        (
            xmap(float(ordered[i]), plot_left, plot_right),
            plot_bottom - (i + 1) / n * (plot_bottom - plot_top),
        )
        for i in sample_indices
    ]
    draw.line(points, fill=BLUE, width=4, joint="curve")
    for value, pct, label in ((median, 0.5, "median"), (p90, 0.9, "P90")):
        x = xmap(value, plot_left, plot_right)
        y = plot_bottom - pct * (plot_bottom - plot_top)
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=ORANGE, outline=WHITE, width=2)
        text(draw, (x + 10, y - 22), f"{label}: {value:.3f}", 14, ORANGE)
    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=INK, width=2)

    # Shared x ticks
    for panel in (left_panel, right_panel):
        px0, _, px1, py1 = panel
        plot_left, plot_right = px0 + 78, px1 - 30
        plot_bottom = py1 - 70
        for value in np.arange(0.8, 1.0001, 0.04):
            x = xmap(float(value), plot_left, plot_right)
            draw.line((x, plot_bottom, x, plot_bottom + 7), fill=INK, width=2)
            text(draw, (x, plot_bottom + 13), f"{value:.2f}", 14, MUTED, anchor="ma")
        text(draw, ((plot_left + plot_right) / 2, py1 - 25), "query_sim (cosine similarity)", 16, INK, anchor="mm")

    text(
        draw,
        (80, 923),
        f"Range: {min_value:.6f}–{max_value:.6f}  |  Source: data/AnswerReuse-Arena/semantic_pairs.parquet",
        16,
        MUTED,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output, format="PNG", optimize=True)
    print(f"saved={args.output}")
    print(f"pairs={n}")
    print(f"count_query_sim_gt_0.8={count_over_08}")
    print(f"min={min_value:.9f} max={max_value:.9f}")
    print(f"mean={mean:.9f} median={median:.9f} p90={p90:.9f} p95={p95:.9f}")
    print(f"share_query_sim_ge_0.9={share_at_least_09:.9f}")


if __name__ == "__main__":
    main()
