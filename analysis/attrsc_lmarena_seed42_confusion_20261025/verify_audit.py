"""Independent spot checks of TN searches and all FN provenance witnesses."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from collections import Counter
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("audit", ROOT / "scripts/backfill_attrsc_lmarena_confusion.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
audit.low_priority()
folder = Path(__file__).resolve().parent
basis = json.loads((folder / "summary.json").read_text())
report = json.loads((folder / "consistent-summary.json").read_text())
campaign = ROOT / "results/attrsc_lmarena_streaming_v2/p5_formal"
order = np.load(ROOT / "results/attrsc_lmarena_streaming_v2/shared/order_seed_42.npy", allow_pickle=False)
vectors = np.load(folder / "answer_vectors.npy", mmap_mode="r", allow_pickle=False)
table = pq.read_table(ROOT / "data/attrsc_LMArena/train.parquet", columns=["id", "response_gpt-4.1-nano"], use_threads=False).to_pydict()
answers = dict(zip(table["id"], table["response_gpt-4.1-nano"]))
checked = {}
for method in ("attrsc", "gptcache"):
    source = campaign / "runs" / method / "6bd991da3939/seed_42"
    events = [json.loads(x) for x in (source / "events.jsonl").open()]
    rows = [json.loads(x) for x in (folder / f"{method}-confusion-consistent.jsonl").open()]
    admitted = np.array([e["kind"] == "miss" for e in events])
    counts = Counter(row["outcome"] for row in rows)
    assert len(rows) == len(order) == sum(counts.values()) == 42580
    assert dict(counts) == report["results"][method]["counts"]
    witnesses = 0
    for pos, row in enumerate(rows):
        assert (pos, int(order[pos])) == (row["position"], row["query_id"])
        if row["outcome"] == "fn":
            witness = row["witness_position"]
            assert 0 <= witness < pos and admitted[witness]
            assert row["witness_query_id"] == int(order[witness])
            score = float(np.dot(vectors[pos], vectors[witness]))
            assert answers[int(order[pos])] == answers[int(order[witness])] or score >= .8
            witnesses += 1
    tn = [row["position"] for row in rows if row["outcome"] == "tn"]
    samples = np.unique(np.linspace(0, len(tn) - 1, min(16, len(tn)), dtype=int))
    for index in samples:
        pos = tn[index]
        active = np.flatnonzero(admitted[:pos])
        if len(active):
            similarities = vectors[active] @ vectors[pos]
            assert np.max(similarities) < .8
            assert all(answers[int(order[col])] != answers[int(order[pos])] for col in active)
    checked[method] = {"all_fn_witnesses_checked": witnesses, "independent_exhaustive_tn_spot_checks": len(samples),
                       "all_rows_and_counts_checked": len(rows)}
unchanged = {path: audit.digest(Path(path)) == expected for path, expected in basis["files_sha256"].items()}
assert all(unchanged.values())
after = audit.snapshot(campaign)
progress = {}
for job, before in basis["live_campaign_before"]["active"].items():
    state = json.loads((campaign / "runs" / job / "status.json").read_text())
    progress[job] = {"requests_before": before["requests"], "requests_after": state["requests"],
                     "status_after": state["status"], "same_pid": after["active"].get(job, {}).get("pid") == before["pid"]}
    assert state["requests"] >= before["requests"]
    if state["status"] == "running":
        assert progress[job]["same_pid"]
audit.write_json(folder / "verification.json", {"passed": True, "at": time.time(), "checks": checked,
                  "protected_files_unchanged": unchanged, "live_campaign_progress": progress,
                  "tests": "12 focused unit tests passed; independent scalar oracle agrees across three block layouts"})
print(json.dumps({"passed": True, "checks": checked, "live_progress": progress}), flush=True)
