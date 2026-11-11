"""Bounded durable event output and physical LLM billing across attempts."""

from collections import Counter
import json
import os
from pathlib import Path
import shutil
from time import perf_counter
import uuid

from .engine import event_dict


class DurableLog:
    def __init__(self, path, *, committed_bytes=None, maximum=128 * 1024**2, reserve=15 * 1024**3):
        self.path, self.maximum, self.reserve = Path(path), maximum, reserve
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tail_costs = {}
        if self.path.exists():
            if committed_bytes is None:
                raise FileExistsError("log exists without an evaluator checkpoint")
            if self.path.stat().st_size < committed_bytes:
                raise ValueError("log is shorter than its committed checkpoint offset")
            with self.path.open("rb+") as handle:
                handle.seek(committed_bytes)
                for line in handle:
                    try:
                        row = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        break  # Interrupted final write, not a committed event.
                    for cost in row.get("costs", []):
                        bucket = self.tail_costs.setdefault(cost["category"], Counter())
                        bucket.update({k: v for k, v in cost.items() if k != "category"})
                handle.truncate(committed_bytes)
        elif committed_bytes not in (None, 0):
            raise ValueError("missing committed event log")
        self.handle = self.path.open("ab")

    @property
    def offset(self):
        return self.handle.tell()

    def write(self, value):
        data = (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()
        if self.offset + len(data) > self.maximum or shutil.disk_usage(self.path.parent).free < self.reserve + len(data):
            raise OSError("durable output exceeds file budget or disk reserve")
        self.handle.write(data)
        self.handle.flush()
        os.fsync(self.handle.fileno())

    def __call__(self, event):
        payload = event_dict(event)
        # Low-observation MVR grids can refit thousands of gates in one update.
        # Preserve exact category totals/counts without writing millions of repeats.
        def aggregate(values):
            groups = {}
            for cost in values:
                groups.setdefault(cost["category"], Counter()).update({k: v for k, v in cost.items() if k != "category"})
            return [{"category": category, **dict(values)} for category, values in groups.items()]
        payload["costs"] = aggregate(payload["costs"])
        payload["report"]["costs"] = aggregate(payload["report"]["costs"])
        reasons = payload["report"].pop("training_stop_reasons")
        payload["report"]["training_stop_reason_counts"] = dict(Counter(reasons))
        payload["durable_event_schema"] = 1
        self.write(payload)

    def close(self):
        self.handle.close()


class BillingLLM:
    """Only a usage journal; responses are never replayed as free model calls."""
    def __init__(self, path, *, category, base_url, seed, reserve):
        from .services import LocalOllamaLLM
        path = Path(path)
        self.log = DurableLog(path, committed_bytes=path.stat().st_size if path.exists() else None,
                              reserve=reserve, maximum=64 * 1024**2)
        self.category, self.position, self.current = category, None, None
        self.model_id = "qwen3.5:9b"
        self.backend = LocalOllamaLLM(base_url=base_url, seed=seed, timeout=600, usage_observer=self._usage)

    def _usage(self, input_tokens, output_tokens):
        if all(type(v) is int and v >= 0 for v in (input_tokens, output_tokens)):
            self.log.write({"id": self.current, "kind": "usage", "category": self.category,
                            "calls": 1, "input_tokens": input_tokens, "output_tokens": output_tokens,
                            "seconds": perf_counter() - self.started})

    def generate(self, *args, **kwargs):
        self.current = uuid.uuid4().hex
        self.started = perf_counter()
        self.log.write({"id": self.current, "kind": "start", "position": self.position})
        return self.backend.generate(*args, **kwargs)

    def totals(self):
        starts, completed, costs = set(), set(), {}
        for line in self.log.path.read_text().splitlines():
            row = json.loads(line)
            if row["kind"] == "start":
                starts.add(row["id"])
            else:
                if row["id"] in completed:
                    raise ValueError("duplicate billing receipt")
                completed.add(row["id"])
                costs.setdefault(row["category"], Counter()).update({k: row[k] for k in ("calls", "input_tokens", "output_tokens", "seconds")})
        return costs, len(starts - completed)

    def close(self):
        self.backend.close()
        self.log.close()


def charge_recovery(engine_state, physical_costs):
    """Preserve physical work after a lost boundary without double-counting queries."""
    from collections import Counter
    ledger = engine_state["ledger"]
    for category, values in physical_costs.items():
        ledger["costs"].setdefault(category, Counter()).update(values)


def reconcile_billing(summary, costs):
    """Actual completed LLM receipts include failed/uncommitted updates and attempts."""
    extra = 0
    for category, receipts in costs.items():
        counted = summary["costs"].setdefault(category, {})
        for key in ("input_tokens", "output_tokens"):
            extra += max(0, receipts[key] - counted.get(key, 0))
        for key, value in receipts.items():
            counted[key] = max(counted.get(key, 0), value)
    summary["actual_extra_llm_tokens"] += extra
    summary["net_correct_hit_token_savings"] -= extra
    summary["net_tokens_per_request"] = summary["net_correct_hit_token_savings"] / summary["requests"] if summary["requests"] else None
    summary["semantic_judge_calls"] = summary["costs"].get("judge", {}).get("calls", 0)
    summary["verification_calls"] = summary["semantic_judge_calls"] + summary.get("gold_access_verification_calls", 0)
