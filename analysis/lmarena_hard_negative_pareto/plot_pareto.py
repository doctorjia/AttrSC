#!/usr/bin/env python3
"""Plot the net-token-saving/FPR Pareto frontier for the hard-negative run.

The script intentionally has no plotting-library dependency.  It emits a
publication-ready vector SVG, a PNG preview, and the reviewed source table.
"""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "results/lmarena_hard_negative_caches/summary_all.json"
ACCOUNTING_PATH = ANALYSIS_DIR / "token_accounting.json"
CSV_PATH = ANALYSIS_DIR / "pareto_points.csv"
SVG_PATH = ANALYSIS_DIR / "pareto_frontier.svg"
PNG_PATH = ANALYSIS_DIR / "pareto_frontier.png"

METHOD_LABELS = {
    "gencache": "GenCache",
    "cortex": "Cortex",
    "krites": "Krites",
    "vcache": "vCache",
    "gptcache": "GPTCache",
    "attrsc": "AttrSC",
}

# Okabe-Ito blue plus neutral greys: color-blind safe and grayscale legible.
INK = "#222222"
MUTED = "#666666"
GRID = "#D9D9D9"
ZERO = "#8A8A8A"
FRONTIER = "#0072B2"
DOMINATED = "#8C8C8C"
BACKGROUND = "#FFFFFF"

WIDTH, HEIGHT = 1600, 1000
LEFT, RIGHT, TOP, BOTTOM = 170, 100, 155, 180
PLOT_W = WIDTH - LEFT - RIGHT
PLOT_H = HEIGHT - TOP - BOTTOM
X_MIN, X_MAX = 5.0, 42.0
Y_MIN, Y_MAX = -120.0, 115.0


def load_rows() -> list[dict[str, float | int | str | bool]]:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    accounting = json.loads(ACCOUNTING_PATH.read_text(encoding="utf-8"))
    evaluated_query_events = int(accounting["query_counts"]["evaluated_query_events"])
    rows: list[dict[str, float | int | str | bool]] = []
    for system, system_result in summary["systems"].items():
        metrics = system_result["metrics"]
        avoided = int(accounting["generation_avoided_tokens"][system])
        judge = int(system_result.get("internal_llm", {}).get("total_tokens", 0))
        construction = int(accounting["cache_construction_tokens"][system])
        net = avoided - judge - construction
        rows.append(
            {
                "system": system,
                "method": METHOD_LABELS[system],
                "decisions": int(metrics["decisions"]),
                "fp": int(metrics["fp"]),
                "tn": int(metrics["tn"]),
                "generation_avoided_tokens": avoided,
                "judge_tokens": judge,
                "cache_construction_tokens": construction,
                "net_saved_tokens": net,
                "evaluated_query_events": evaluated_query_events,
                "net_tokens_saved_per_query": net / evaluated_query_events,
                "fpr": int(metrics["fp"]) / (int(metrics["fp"]) + int(metrics["tn"])),
                "pareto_efficient": False,
            }
        )

    # Maximize net_tokens_saved_per_query and minimize FPR.  Equal coordinates do not
    # dominate each other unless at least one objective is strictly better.
    for candidate in rows:
        dominated = any(
            other is not candidate
            and float(other["net_tokens_saved_per_query"]) >= float(candidate["net_tokens_saved_per_query"])
            and float(other["fpr"]) <= float(candidate["fpr"])
            and (
                float(other["net_tokens_saved_per_query"]) > float(candidate["net_tokens_saved_per_query"])
                or float(other["fpr"]) < float(candidate["fpr"])
            )
            for other in rows
        )
        candidate["pareto_efficient"] = not dominated
    return sorted(rows, key=lambda row: float(row["fpr"]))


def x_px(fpr_percent: float) -> float:
    return LEFT + (fpr_percent - X_MIN) / (X_MAX - X_MIN) * PLOT_W


def y_px(saving_percent: float) -> float:
    return TOP + (Y_MAX - saving_percent) / (Y_MAX - Y_MIN) * PLOT_H


def svg_text(
    x: float,
    y: float,
    value: str,
    *,
    size: int = 25,
    weight: int = 400,
    fill: str = INK,
    anchor: str = "start",
    rotate: int | None = None,
) -> str:
    transform = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="DejaVu Sans, Arial, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
        f'text-anchor="{anchor}"{transform}>{html.escape(value)}</text>'
    )


def make_svg(rows: list[dict[str, float | int | str | bool]]) -> None:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{BACKGROUND}"/>',
        svg_text(LEFT, 58, "Net tokens saved per evaluated query vs. false-positive rate", size=34, weight=700),
        svg_text(
            LEFT,
            101,
            "Token numerator and denominator both cover 388,238 evaluated query events per method",
            size=23,
            fill=MUTED,
        ),
    ]

    for tick in [10, 20, 30, 40]:
        x = x_px(float(tick))
        parts.append(f'<line x1="{x:.1f}" y1="{TOP}" x2="{x:.1f}" y2="{TOP + PLOT_H}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(svg_text(x, TOP + PLOT_H + 42, f"{tick}%", size=23, fill=MUTED, anchor="middle"))
    for tick in [-100, -50, 0, 50, 100]:
        y = y_px(float(tick))
        dash = ' stroke-dasharray="9 8"' if tick == 0 else ""
        color = ZERO if tick == 0 else GRID
        width = 2 if tick == 0 else 1
        parts.append(f'<line x1="{LEFT}" y1="{y:.1f}" x2="{LEFT + PLOT_W}" y2="{y:.1f}" stroke="{color}" stroke-width="{width}"{dash}/>')
        parts.append(svg_text(LEFT - 28, y + 8, f"{tick}", size=23, fill=MUTED, anchor="end"))

    parts.extend(
        [
            f'<line x1="{LEFT}" y1="{TOP}" x2="{LEFT}" y2="{TOP + PLOT_H}" stroke="{INK}" stroke-width="2"/>',
            f'<line x1="{LEFT}" y1="{TOP + PLOT_H}" x2="{LEFT + PLOT_W}" y2="{TOP + PLOT_H}" stroke="{INK}" stroke-width="2"/>',
            svg_text(LEFT + PLOT_W / 2, HEIGHT - 92, "False-positive rate, FP / (FP + TN)  [lower is better]", size=25, anchor="middle"),
            svg_text(50, TOP + PLOT_H / 2, "Net tokens saved per evaluated query  [higher is better]", size=25, anchor="middle", rotate=-90),
            svg_text(LEFT + 16, TOP + 34, "BETTER ↖", size=21, weight=700, fill=FRONTIER),
        ]
    )

    frontier_rows = [row for row in rows if bool(row["pareto_efficient"])]
    frontier_rows.sort(key=lambda row: float(row["fpr"]))
    frontier_label = " → ".join(str(row["method"]) for row in frontier_rows)
    frontier_points = " ".join(
        f'{x_px(float(row["fpr"]) * 100):.1f},{y_px(float(row["net_tokens_saved_per_query"])):.1f}'
        for row in frontier_rows
    )
    parts.append(
        f'<polyline points="{frontier_points}" fill="none" stroke="{FRONTIER}" '
        'stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>'
    )

    # Draw dominated points first so frontier points stay visible.
    for row in sorted(rows, key=lambda item: bool(item["pareto_efficient"])):
        x = x_px(float(row["fpr"]) * 100)
        y = y_px(float(row["net_tokens_saved_per_query"]))
        if bool(row["pareto_efficient"]):
            parts.append(
                f'<path d="M {x:.1f} {y - 13:.1f} L {x + 13:.1f} {y:.1f} '
                f'L {x:.1f} {y + 13:.1f} L {x - 13:.1f} {y:.1f} Z" '
                f'fill="{FRONTIER}" stroke="{INK}" stroke-width="2"/>'
            )
        else:
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{BACKGROUND}" '
                f'stroke="{DOMINATED}" stroke-width="4"/>'
            )

    by_method = {str(row["method"]): row for row in rows}

    def label(method: str, dx: float, dy: float, *, color: str = INK, weight: int = 600) -> None:
        row = by_method[method]
        x = x_px(float(row["fpr"]) * 100)
        y = y_px(float(row["net_tokens_saved_per_query"]))
        parts.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x + dx - 8:.1f}" y2="{y + dy - 8:.1f}" stroke="{color}" stroke-width="1.5"/>')
        parts.append(svg_text(x + dx, y + dy, method, size=25, weight=weight, fill=color))

    label("Cortex", 28, -25, color=FRONTIER, weight=700)
    label("AttrSC", -128, -28, color=FRONTIER, weight=700)
    label("Krites", -98, -27, color=MUTED)

    # The three points differ by less than 0.001 FPR percentage points.  One
    # truthful callout is clearer than artificial jitter or a misleading inset.
    overlap = by_method["GPTCache"]
    ox = x_px(float(overlap["fpr"]) * 100)
    oy = y_px(float(overlap["net_tokens_saved_per_query"]))
    callout_x, callout_y = ox + 65, oy + 75
    parts.append(f'<line x1="{ox:.1f}" y1="{oy:.1f}" x2="{callout_x - 10:.1f}" y2="{callout_y - 10:.1f}" stroke="{MUTED}" stroke-width="1.5"/>')
    parts.append(svg_text(callout_x, callout_y, "GenCache / GPTCache / vCache", size=24, weight=600, fill=MUTED))
    parts.append(svg_text(callout_x, callout_y + 31, "(overlapping)", size=21, fill=MUTED))

    legend_y = HEIGHT - 40
    parts.append(f'<path d="M {LEFT} {legend_y - 10} L {LEFT + 10} {legend_y} L {LEFT} {legend_y + 10} L {LEFT - 10} {legend_y} Z" fill="{FRONTIER}" stroke="{INK}" stroke-width="1.5"/>')
    parts.append(svg_text(LEFT + 22, legend_y + 7, "Pareto-efficient", size=21))
    parts.append(f'<circle cx="{LEFT + 245}" cy="{legend_y}" r="9" fill="{BACKGROUND}" stroke="{DOMINATED}" stroke-width="3"/>')
    parts.append(svg_text(LEFT + 263, legend_y + 7, "Dominated", size=21))
    parts.append(svg_text(WIDTH - RIGHT, legend_y + 7, f"Frontier: {frontier_label}", size=19, weight=700, fill=FRONTIER, anchor="end"))
    parts.append("</svg>")
    SVG_PATH.write_text("\n".join(parts), encoding="utf-8")


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    try:
        return ImageFont.truetype(str(path), size=size)
    except OSError:
        return ImageFont.load_default()


def make_png(rows: list[dict[str, float | int | str | bool]]) -> None:
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    font_title = load_font(34, bold=True)
    font_25 = load_font(25)
    font_25_bold = load_font(25, bold=True)
    font_23 = load_font(23)
    font_21 = load_font(21)
    font_21_bold = load_font(21, bold=True)
    draw.text((LEFT, 28), "Net tokens saved per evaluated query vs. false-positive rate", fill=INK, font=font_title)
    draw.text((LEFT, 78), "Token numerator and denominator both cover 388,238 evaluated query events per method", fill=MUTED, font=font_23)

    for tick in [10, 20, 30, 40]:
        x = x_px(float(tick))
        draw.line((x, TOP, x, TOP + PLOT_H), fill=GRID, width=1)
        text = f"{tick}%"
        box = draw.textbbox((0, 0), text, font=font_23)
        draw.text((x - (box[2] - box[0]) / 2, TOP + PLOT_H + 16), text, fill=MUTED, font=font_23)
    for tick in [-100, -50, 0, 50, 100]:
        y = y_px(float(tick))
        if tick == 0:
            for start in range(LEFT, LEFT + PLOT_W, 17):
                draw.line((start, y, min(start + 9, LEFT + PLOT_W), y), fill=ZERO, width=2)
        else:
            draw.line((LEFT, y, LEFT + PLOT_W, y), fill=GRID, width=1)
        text = f"{tick}"
        box = draw.textbbox((0, 0), text, font=font_23)
        draw.text((LEFT - 28 - (box[2] - box[0]), y - (box[3] - box[1]) / 2), text, fill=MUTED, font=font_23)

    draw.line((LEFT, TOP, LEFT, TOP + PLOT_H), fill=INK, width=2)
    draw.line((LEFT, TOP + PLOT_H, LEFT + PLOT_W, TOP + PLOT_H), fill=INK, width=2)
    x_title = "False-positive rate, FP / (FP + TN)  [lower is better]"
    box = draw.textbbox((0, 0), x_title, font=font_25)
    draw.text((LEFT + PLOT_W / 2 - (box[2] - box[0]) / 2, HEIGHT - 116), x_title, fill=INK, font=font_25)
    y_title = "Net tokens saved per evaluated query  [higher is better]"
    y_layer = Image.new("RGBA", (650, 50), (255, 255, 255, 0))
    y_draw = ImageDraw.Draw(y_layer)
    y_draw.text((0, 0), y_title, fill=INK, font=font_25)
    y_rotated = y_layer.rotate(90, expand=True)
    image.paste(y_rotated, (25, int(TOP + PLOT_H / 2 - y_rotated.height / 2)), y_rotated)
    draw = ImageDraw.Draw(image)
    draw.text((LEFT + 16, TOP + 10), "BETTER ↖", fill=FRONTIER, font=font_21_bold)

    frontier_rows = sorted(
        (row for row in rows if bool(row["pareto_efficient"])),
        key=lambda row: float(row["fpr"]),
    )
    frontier_label = " → ".join(str(row["method"]) for row in frontier_rows)
    frontier_xy = [
        (x_px(float(row["fpr"]) * 100), y_px(float(row["net_tokens_saved_per_query"])))
        for row in frontier_rows
    ]
    draw.line(frontier_xy, fill=FRONTIER, width=5)
    for row in sorted(rows, key=lambda item: bool(item["pareto_efficient"])):
        x = x_px(float(row["fpr"]) * 100)
        y = y_px(float(row["net_tokens_saved_per_query"]))
        if bool(row["pareto_efficient"]):
            draw.polygon([(x, y - 13), (x + 13, y), (x, y + 13), (x - 13, y)], fill=FRONTIER, outline=INK, width=2)
        else:
            draw.ellipse((x - 11, y - 11, x + 11, y + 11), fill=BACKGROUND, outline=DOMINATED, width=4)

    by_method = {str(row["method"]): row for row in rows}
    labels = {
        "Cortex": (28, -45, FRONTIER, font_25_bold),
        "AttrSC": (-128, -45, FRONTIER, font_25_bold),
        "Krites": (-98, -45, MUTED, font_25_bold),
    }
    for method, (dx, dy, color, font) in labels.items():
        row = by_method[method]
        x = x_px(float(row["fpr"]) * 100)
        y = y_px(float(row["net_tokens_saved_per_query"]))
        draw.line((x, y, x + dx - 7, y + dy + 13), fill=color, width=2)
        draw.text((x + dx, y + dy), method, fill=color, font=font)

    overlap = by_method["GPTCache"]
    ox = x_px(float(overlap["fpr"]) * 100)
    oy = y_px(float(overlap["net_tokens_saved_per_query"]))
    callout_x, callout_y = ox + 65, oy + 55
    draw.line((ox, oy, callout_x - 10, callout_y + 10), fill=MUTED, width=2)
    draw.text((callout_x, callout_y), "GenCache / GPTCache / vCache", fill=MUTED, font=font_25_bold)
    draw.text((callout_x, callout_y + 32), "(overlapping)", fill=MUTED, font=font_21)

    legend_y = HEIGHT - 42
    draw.polygon([(LEFT, legend_y - 10), (LEFT + 10, legend_y), (LEFT, legend_y + 10), (LEFT - 10, legend_y)], fill=FRONTIER, outline=INK)
    draw.text((LEFT + 22, legend_y - 12), "Pareto-efficient", fill=INK, font=font_21)
    draw.ellipse((LEFT + 236, legend_y - 9, LEFT + 254, legend_y + 9), fill=BACKGROUND, outline=DOMINATED, width=3)
    draw.text((LEFT + 263, legend_y - 12), "Dominated", fill=INK, font=font_21)
    frontier_text = f"Frontier: {frontier_label}"
    frontier_font = load_font(18, bold=True)
    box = draw.textbbox((0, 0), frontier_text, font=frontier_font)
    draw.text((WIDTH - RIGHT - (box[2] - box[0]), legend_y - 10), frontier_text, fill=FRONTIER, font=frontier_font)
    image.save(PNG_PATH, dpi=(200, 200))


def write_csv(rows: list[dict[str, float | int | str | bool]]) -> None:
    columns = [
        "method",
        "decisions",
        "fp",
        "tn",
        "fpr",
        "generation_avoided_tokens",
        "judge_tokens",
        "cache_construction_tokens",
        "net_saved_tokens",
        "evaluated_query_events",
        "net_tokens_saved_per_query",
        "pareto_efficient",
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in columns})


def main() -> None:
    rows = load_rows()
    write_csv(rows)
    make_svg(rows)
    make_png(rows)
    frontier = [str(row["method"]) for row in rows if bool(row["pareto_efficient"])]
    print(f"Pareto frontier: {' -> '.join(frontier)}")
    print(f"Wrote {CSV_PATH.relative_to(ROOT)}")
    print(f"Wrote {SVG_PATH.relative_to(ROOT)}")
    print(f"Wrote {PNG_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
