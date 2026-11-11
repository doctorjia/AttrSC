"""Describe Classification-to-LM-Arena cosine similarities in the local Combo.

Uses the bundled emb_gte vectors only; never calls an embedding or LLM service.
Run with OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python analysis/.../analyze.py.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "outputs"
COMBO = ROOT / "data/vCache_SemBenchmarkCombo/train.parquet"
CLASSIFICATION = ROOT / "data/vCache_SemBenchmarkClassification/train.parquet"
LMARENA = ROOT / "data/vCache_SemBenchmarkLmArena/train.parquet"
THRESHOLDS = [0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.82, 0.85, 0.9, 0.95]
QUANTILES = [0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1]
EDGES = np.linspace(-1, 1, 81)


def progress(message):
    print(f"{time.monotonic() - START:.1f}s {message}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def vectors(values):
    result = np.stack([np.fromstring(s.strip().strip("[]"), sep=",", dtype=np.float32)
                       for s in values])
    assert result.ndim == 2 and result.shape[1] == 1024
    assert np.isfinite(result).all()
    norms = np.linalg.norm(result, axis=1)
    assert (norms > 0).all()
    result /= norms[:, None]
    assert np.max(np.abs(np.linalg.norm(result, axis=1) - 1)) < 1e-6
    return result


def describe(values):
    flat = np.asarray(values).reshape(-1)
    quantiles = np.quantile(flat, QUANTILES)
    hist, _ = np.histogram(flat, EDGES)
    assert hist.sum() == flat.size
    return {
        "count": int(flat.size), "mean": float(np.mean(flat, dtype=np.float64)),
        "std_population": float(np.std(flat, dtype=np.float64)),
        "quantiles": {f"p{100*q:g}": float(v) for q, v in zip(QUANTILES, quantiles)},
        "thresholds_ge": {str(t): {"count": int(np.count_nonzero(flat >= t)),
                                  "fraction": float(np.count_nonzero(flat >= t) / flat.size)}
                          for t in THRESHOLDS},
        "histogram": [{"left": float(a), "right": float(b), "count": int(n),
                       "fraction": float(n / flat.size)}
                      for a, b, n in zip(EDGES[:-1], EDGES[1:], hist)],
    }


def neighbor_frame(c, a, scores):
    best = np.argmax(scores, axis=1)
    return pd.DataFrame({
        "classification_combo_row": c.combo_row.to_numpy(),
        "dataset_name": c.dataset_name.to_numpy(), "prompt": c.prompt.to_numpy(),
        "nearest_lmarena_row": a.combo_row.to_numpy()[best],
        "nearest_lmarena_class": a.ID_Set.to_numpy()[best],
        "nearest_lmarena_prompt": a.prompt.to_numpy()[best],
        "cosine": scores[np.arange(len(c)), best],
    })


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pq.read_table(COMBO, columns=["dataset_name", "ID_Set", "id", "prompt", "emb_gte"]).to_pandas()
    df.insert(0, "combo_row", np.arange(len(df)))
    assert not df.isna().any().any() and df.prompt.str.strip().ne("").all()
    c = df[df.dataset_name != "lm arena"].reset_index(drop=True)
    a = df[df.dataset_name == "lm arena"].reset_index(drop=True)
    assert len(c) == 24000 and len(a) == 3500
    cv, av = vectors(c.emb_gte), vectors(a.emb_gte)
    progress("loaded and normalized Combo GTE vectors")

    classification = pq.read_table(CLASSIFICATION, columns=["dataset_name", "prompt", "id"]).to_pandas()
    class_keys = set(zip(classification.dataset_name, classification.prompt))
    assert all(k in class_keys for k in zip(c.dataset_name, c.prompt))
    full_meta = pq.read_table(LMARENA, columns=["prompt", "ID_Set", "id"]).to_pandas()
    full_keys = set(zip(full_meta.ID_Set, full_meta.prompt))
    assert all(k in full_keys for k in zip(a.ID_Set, a.prompt))

    score_matrix = np.empty((len(c), len(a)), dtype=np.float32)
    for lo in range(0, len(c), 512):
        hi = min(lo + 512, len(c))
        score_matrix[lo:hi] = cv[lo:hi] @ av.T
    assert np.isfinite(score_matrix).all()
    # Independent float64 cosine checks of a deterministic sample and the maximum.
    gen = np.random.default_rng(42)
    ii, jj = gen.integers(len(c), size=64), gen.integers(len(a), size=64)
    direct = np.sum(cv[ii].astype(np.float64) * av[jj].astype(np.float64), axis=1)
    assert np.allclose(score_matrix[ii, jj], direct, atol=1e-6, rtol=0)
    main_nn = neighbor_frame(c, a, score_matrix)
    main_nn.to_parquet(OUT / "classification_nearest_combo_lmarena.parquet", index=False)
    main_nn.nlargest(20, "cosine").to_csv(OUT / "top20_cross_source_pairs.csv", index=False)
    reverse = score_matrix.max(axis=0)
    reverse_best = score_matrix.argmax(axis=0)
    pd.DataFrame({"combo_row": a.combo_row, "prompt": a.prompt, "ID_Set": a.ID_Set,
                  "nearest_classification_combo_row": c.combo_row.to_numpy()[reverse_best],
                  "cosine": reverse}).to_parquet(OUT / "lmarena_nearest_classification.parquet", index=False)
    summary = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "metric": "Cosine between bundled 1024-dimensional emb_gte query vectors, float32 L2-normalized.",
        "grain": "Dataset rows, including repeated prompts; all cross-source pairs are enumerated.",
        "audit": {"combo_rows": len(df), "classification_rows": len(c), "combo_lmarena_rows": len(a),
                  "full_lmarena_rows": len(full_meta), "sources": dict(Counter(df.dataset_name)),
                  "classification_unique_prompts": c.prompt.nunique(),
                  "combo_lmarena_unique_prompts": a.prompt.nunique(),
                  "combo_lmarena_unique_classes": a.ID_Set.nunique(),
                  "cross_source_exact_prompt_overlap": len(set(c.prompt) & set(a.prompt)),
                  "classification_rows_verified_in_source": len(c),
                  "lmarena_rows_verified_in_source": len(a),
                  "sample64_float64_max_abs_error": float(np.max(np.abs(score_matrix[ii, jj] - direct)))},
        "combo_pairwise": {}, "combo_classification_nearest": {},
        "combo_lmarena_nearest_classification": describe(reverse),
    }
    for label in ["all", *sorted(c.dataset_name.unique())]:
        mask = np.ones(len(c), dtype=bool) if label == "all" else (c.dataset_name == label).to_numpy()
        vals = score_matrix if label == "all" else score_matrix[mask]
        summary["combo_pairwise"][label] = describe(vals)
        summary["combo_classification_nearest"][label] = describe(main_nn.cosine.to_numpy()[mask])
    assert summary["combo_pairwise"]["all"]["count"] == 84000000
    assert sum(summary["combo_pairwise"][s]["count"] for s in c.dataset_name.unique()) == 84000000
    progress("enumerated all 84,000,000 within-Combo cross-source pairs")
    (OUT / "statistics.json").write_text(json.dumps(summary, indent=2) + "\n")
    del score_matrix

    # Supplement: query each Classification row against the complete source LM Arena.
    # Only per-query maxima are retained; no approximate quantiles are reported.
    full_raw = pq.read_table(LMARENA, columns=["emb_gte"])["emb_gte"].to_pylist()
    fv = vectors(full_raw)
    del full_raw
    progress("loaded full original LM Arena GTE vectors")
    key_first = {}
    for i, key in enumerate(zip(full_meta.ID_Set, full_meta.prompt)):
        key_first.setdefault(key, i)
    combo_in_full = np.array([key_first[k] for k in zip(a.ID_Set, a.prompt)])
    assert np.allclose(av, fv[combo_in_full], atol=1e-6, rtol=0)
    maxima = np.empty(len(c), dtype=np.float32)
    argmax = np.empty(len(c), dtype=np.int64)
    for lo in range(0, len(c), 256):
        hi = min(lo + 256, len(c))
        scores = cv[lo:hi] @ fv.T
        idx = scores.argmax(axis=1)
        argmax[lo:hi] = idx
        maxima[lo:hi] = scores[np.arange(hi-lo), idx]
        if lo % 4096 == 0:
            progress(f"full LM Arena nearest neighbors: {hi}/{len(c)}")
    assert (maxima >= main_nn.cosine.to_numpy() - 1e-6).all()
    summary["full_lmarena_classification_nearest"] = {}
    for label in ["all", *sorted(c.dataset_name.unique())]:
        mask = np.ones(len(c), dtype=bool) if label == "all" else (c.dataset_name == label).to_numpy()
        summary["full_lmarena_classification_nearest"][label] = describe(maxima[mask])
    pd.DataFrame({"classification_combo_row": c.combo_row, "dataset_name": c.dataset_name,
                  "cosine": maxima, "full_lmarena_row": argmax,
                  "full_lmarena_class": full_meta.ID_Set.to_numpy()[argmax],
                  "prompt": c.prompt, "nearest_lmarena_prompt": full_meta.prompt.to_numpy()[argmax],
                  }).to_parquet(OUT / "classification_nearest_full_lmarena.parquet", index=False)
    summary["audit"]["combo_and_full_lmarena_embeddings_match"] = True
    summary["source_sha256"] = {str(p.relative_to(ROOT)): sha256(p) for p in [COMBO, CLASSIFICATION, LMARENA]}
    summary["analysis_script_sha256"] = sha256(Path(__file__))
    (OUT / "statistics.json").write_text(json.dumps(summary, indent=2) + "\n")
    progress("complete; statistics, neighbor tables and source hashes saved")


if __name__ == "__main__":
    START = time.monotonic()
    main()
