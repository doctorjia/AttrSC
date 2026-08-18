"""Compare Cache ON vs Cache OFF on HotpotQA.

Usage:
    python -m experiments.analyze.hotpotqa_cache_compare \
        --off results/exp1/hotpotqa/summary_off.json \
        --on  results/exp1/hotpotqa/summary_on_none.json

Optional per-query detail:
    --off-rows results/exp1/hotpotqa/per_query_off.jsonl
    --on-rows  results/exp1/hotpotqa/per_query_on_none.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def fmt_pct(v: float) -> str:
    return f"{v*100:.1f}%"


def fmt_ms(v: float) -> str:
    return f"{v/1000:.2f}s"


def print_summary_table(off: dict, on: dict) -> None:
    print("\n" + "=" * 60)
    print("HotpotQA — Cache ON vs Cache OFF Comparison")
    print("=" * 60)

    def row(label, off_val, on_val, delta_label="Δ"):
        print(f"  {label:<28} {off_val:>10}  {on_val:>10}  {delta_label:>10}")

    print(f"\n  {'Metric':<28} {'Cache OFF':>10}  {'Cache ON':>10}  {'Delta':>10}")
    print("  " + "-" * 58)

    # Quality metrics
    em_off = off.get("em", 0)
    em_on  = on.get("em", 0)
    row("EM", f"{em_off:.4f}", f"{em_on:.4f}", f"{em_on-em_off:+.4f}")

    f1_off = off.get("f1", 0)
    f1_on  = on.get("f1", 0)
    row("F1", f"{f1_off:.4f}", f"{f1_on:.4f}", f"{f1_on-f1_off:+.4f}")

    asr_off = off.get("asr", 0)
    asr_on  = on.get("asr", 0)
    row("ASR (answer support)", f"{asr_off:.4f}", f"{asr_on:.4f}", f"{asr_on-asr_off:+.4f}")

    hcvr_off = off.get("hcvr", 0)
    hcvr_on  = on.get("hcvr", 0)
    row("HCVR", f"{hcvr_off:.4f}", f"{hcvr_on:.4f}", f"{hcvr_on-hcvr_off:+.4f}")

    # Cache metrics
    hit_off = off.get("cache_hit_rate", 0)
    hit_on  = on.get("cache_hit_rate", 0)
    row("Cache hit rate", fmt_pct(hit_off), fmt_pct(hit_on), f"{(hit_on-hit_off)*100:+.1f}pp")

    # Latency
    lat_off = off.get("latency", {})
    lat_on  = on.get("latency", {})
    row("Latency P50", fmt_ms(lat_off.get("p50",0)), fmt_ms(lat_on.get("p50",0)),
        f"{(lat_on.get('p50',0)-lat_off.get('p50',0))/1000:+.2f}s")
    row("Latency P95", fmt_ms(lat_off.get("p95",0)), fmt_ms(lat_on.get("p95",0)),
        f"{(lat_on.get('p95',0)-lat_off.get('p95',0))/1000:+.2f}s")
    row("Latency mean", fmt_ms(lat_off.get("mean",0)), fmt_ms(lat_on.get("mean",0)),
        f"{(lat_on.get('mean',0)-lat_off.get('mean',0))/1000:+.2f}s")

    # State breakdown
    states_on = on.get("cache_state_counts", {})
    n = on.get("n", 1)
    print(f"\n  Cache state breakdown (Cache ON, n={n}):")
    for state, cnt in states_on.items():
        print(f"    {state:<20} {cnt:>5}  ({cnt/n*100:.1f}%)")

    print()


def analyze_quality_by_state(on_rows: list[dict]) -> None:
    """Break down F1/EM by cache state to detect quality degradation from cache hits."""
    by_state: dict[str, list] = {}
    for r in on_rows:
        s = r.get("state", "unknown")
        by_state.setdefault(s, []).append(r)

    print("=" * 60)
    print("Quality breakdown by cache state (Cache ON)")
    print("=" * 60)
    print(f"  {'State':<20} {'n':>5}  {'EM':>6}  {'F1':>6}  {'ASR':>6}  {'P50 lat':>8}")
    print("  " + "-" * 58)

    for state in ["cache_all", "cache_partial", "cache_none"]:
        rows = by_state.get(state, [])
        if not rows:
            continue
        n = len(rows)
        em  = sum(r["em"] for r in rows) / n
        f1  = sum(r["f1"] for r in rows) / n
        asr = sum(r["asr"] for r in rows) / n
        lats = sorted(r["latency_ms"] for r in rows)
        p50 = lats[n // 2] if lats else 0
        print(f"  {state:<20} {n:>5}  {em:>6.4f}  {f1:>6.4f}  {asr:>6.4f}  {p50/1000:>7.2f}s")

    print()


def analyze_window_progression(windows: list[dict]) -> None:
    """Show how quality and hit rate evolve across query windows."""
    if not windows:
        return
    print("=" * 60)
    print("Per-window progression (Cache ON, window=50)")
    print("=" * 60)
    print(f"  {'Window end':>10}  {'EM':>6}  {'F1':>6}  {'hit%':>6}  {'all%':>6}  {'P50':>7}  {'size':>6}")
    print("  " + "-" * 60)
    for w in windows:
        print(
            f"  {w['window_end_idx']:>10}  "
            f"{w['em']:>6.4f}  "
            f"{w['f1']:>6.4f}  "
            f"{w['cache_hit_rate']*100:>5.1f}%  "
            f"{w['cache_all_rate']*100:>5.1f}%  "
            f"{w['latency_p50']/1000:>6.2f}s  "
            f"{w.get('cache_size', 0):>6}"
        )
    print()


def verdict(off: dict, on: dict, on_rows: list[dict]) -> None:
    """Print a plain-language verdict on whether Cache ON hurts quality."""
    f1_delta = on.get("f1", 0) - off.get("f1", 0)
    hit_rate = on.get("cache_hit_rate", 0)

    # F1 on cache hits vs cache misses
    hit_rows = [r for r in on_rows if r["state"] in ("cache_all", "cache_partial")]
    miss_rows = [r for r in on_rows if r["state"] == "cache_none"]
    hit_f1  = sum(r["f1"] for r in hit_rows) / max(1, len(hit_rows))
    miss_f1 = sum(r["f1"] for r in miss_rows) / max(1, len(miss_rows))

    lat_off_mean = off.get("latency", {}).get("mean", 0)
    lat_on_mean  = on.get("latency", {}).get("mean", 0)
    speedup = (lat_off_mean - lat_on_mean) / max(1, lat_off_mean) * 100

    print("=" * 60)
    print("Verdict")
    print("=" * 60)
    print(f"  Cache hit rate:      {hit_rate*100:.1f}%")
    print(f"  F1 delta (ON-OFF):   {f1_delta:+.4f}  ({'DEGRADED' if f1_delta < -0.005 else 'NO SIGNIFICANT LOSS' if abs(f1_delta) <= 0.005 else 'IMPROVED'})")
    print(f"  F1 on cache hits:    {hit_f1:.4f}  (n={len(hit_rows)})")
    print(f"  F1 on cache misses:  {miss_f1:.4f}  (n={len(miss_rows)})")
    print(f"  Avg latency speedup: {speedup:+.1f}%  ({'faster' if speedup > 0 else 'slower' if speedup < 0 else 'same'})")

    if abs(f1_delta) <= 0.01:
        conclusion = "✅ Cache ON does NOT degrade quality (Δ F1 ≤ 0.01)."
    elif f1_delta < -0.01:
        conclusion = f"⚠️  Cache ON degrades F1 by {abs(f1_delta):.4f}. Investigate false-positive cache hits."
    else:
        conclusion = f"✅ Cache ON improves F1 by {f1_delta:.4f} (cache provides better answers)."

    if speedup > 10:
        conclusion += f" Latency reduced by {speedup:.0f}%."
    elif speedup < -5:
        conclusion += f" Latency increased by {abs(speedup):.0f}% (cache overhead)."

    print(f"\n  {conclusion}")
    print()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--off", default="results/exp1/hotpotqa/summary_off.json")
    p.add_argument("--on",  default="results/exp1/hotpotqa/summary_on_none.json")
    p.add_argument("--off-rows", default=None)
    p.add_argument("--on-rows",  default=None)
    p.add_argument("--windows",  default=None)
    args = p.parse_args()

    with open(args.off) as f:
        off = json.load(f)
    with open(args.on) as f:
        on = json.load(f)

    on_rows = []
    if args.on_rows:
        on_rows = load_jsonl(args.on_rows)
    else:
        # Auto-detect
        candidate = Path(args.on).parent / Path(args.on).name.replace("summary_", "per_query_").replace(".json", ".jsonl")
        if candidate.exists():
            on_rows = load_jsonl(str(candidate))

    windows = []
    if args.windows:
        windows = load_jsonl(args.windows)
    else:
        candidate = Path(args.on).parent / Path(args.on).name.replace("summary_", "windows_").replace(".json", ".jsonl")
        if candidate.exists():
            windows = load_jsonl(str(candidate))

    print_summary_table(off, on)
    if on_rows:
        analyze_quality_by_state(on_rows)
    if windows:
        analyze_window_progression(windows)
    verdict(off, on, on_rows)


if __name__ == "__main__":
    main()
