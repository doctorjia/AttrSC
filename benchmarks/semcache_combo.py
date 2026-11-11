"""Causal full-stream comparison on the local SemBenchmarkCombo snapshot.

Run with ``python -m benchmarks.semcache_combo --output results/semcache_combo``.
The replay backend reveals the dataset answer only after a committed MISS.
GTE query vectors come from the parquet; Cortex/Krites use a real local judge.
No generation savings or true answer accuracy is inferred from class labels.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import copy
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import httpx
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics.pairwise import cosine_similarity

from attrsc.cache.attrsc import AttrSC, LookupState
from attrsc.decompose.rule_based import RuleBasedDecomposer, _get_nlp
from attrsc.evaluation.lmarena import _parse_embedding
from attrsc.llm.base import LLMResponse
from attrsc.pipeline import build_cache_entry
from baseline.cortex import CortexWrapper
from baseline.krites import KritesWrapper


METHODS = ("attrsc", "krites", "cortex")
ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def append_json(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    stream.flush()


class CurrentEncoder:
    """Only the current public query vector is exposed to cache code."""

    def expose(self, text, vector):
        self.text, self.vector = text, vector

    def encode(self, text, **_kwargs):
        if text != self.text:
            raise ValueError("attempt to encode a query not currently exposed")
        return self.vector


class DocumentMemo:
    """Reuse one unchanged spaCy document within decomposition and insertion."""

    def __init__(self, nlp):
        self.nlp = nlp
        self.text = self.doc = None

    def __call__(self, text):
        if text != self.text:
            self.doc = self.nlp(text)
            self.text = text
        return self.doc

    def __getattr__(self, name):
        return getattr(self.nlp, name)


class CosineIndex:
    """Brute-force cosine with insertion-order ties and native scalar rescoring.

    This is a matrix scan, not an ANN index. Near-ties are rescored using the
    exact sklearn operation in the existing baseline wrappers.
    """

    def __init__(self):
        self.matrix = None
        self.raw = []
        self.size = 0

    def append(self, vector):
        vector = np.asarray(vector, dtype=np.float32)
        if self.matrix is None or self.size == len(self.matrix):
            capacity = max(256, self.size * 2)
            matrix = np.empty((capacity, vector.size), dtype=np.float32)
            if self.size:
                matrix[:self.size] = self.matrix[:self.size]
            self.matrix = matrix
        self.matrix[self.size] = vector / np.linalg.norm(vector)
        self.raw.append(vector)
        self.size += 1

    def scores(self, vector):
        if not self.size:
            return np.empty(0, dtype=np.float32)
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        return self.matrix[:self.size] @ (vector / np.linalg.norm(vector))

    def best(self, vector):
        scores = self.scores(vector)
        if not scores.size:
            return None, -1.0
        contenders = np.flatnonzero(scores >= scores.max() - 1e-5)
        best, score = None, -1.0
        query = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        for index in contenders:
            scalar = float(cosine_similarity(query, self.raw[index].reshape(1, -1))[0, 0])
            if scalar > score:
                best, score = int(index), scalar
        return best, score


class FastCortex(CortexWrapper):
    """Use the native Cortex judge and insertion rules after a matrix scan."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.vectors = CosineIndex()
        self.origins = []
        self.current_origin = None
        self.last_index = None

    def insert(self, question, answer):
        super().insert(question, answer)
        self.vectors.append(self._store[-1][0])
        self.origins.append(self.current_origin)

    def lookup(self, question):
        index, _ = self.vectors.best(self._model.encode(question))
        self.last_index = index
        full = self._store
        self._store = [full[index]] if index is not None else []
        try:
            return super().lookup(question)
        finally:
            self._store = full


class FastKrites(KritesWrapper):
    """Preserve native two-tier selection and post-MISS promotions."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.static_vectors, self.dynamic_vectors = CosineIndex(), CosineIndex()
        self.static_origins, self.dynamic_origins = [], []
        self.current_origin = None
        self.last_static = self.last_dynamic = None

    def insert_static(self, question, answer):
        super().insert_static(question, answer)
        self.static_vectors.append(self._static[-1][0])
        self.static_origins.append(self.current_origin)

    def insert_dynamic(self, question, answer):
        super().insert_dynamic(question, answer)
        self.dynamic_vectors.append(self._dynamic[-1][0])
        self.dynamic_origins.append(self.current_origin)

    def _best_match(self, query, store):
        static = store is self._static
        index, score = (self.static_vectors if static else self.dynamic_vectors).best(query)
        if static:
            self.last_static = index
        else:
            self.last_dynamic = index
        return score, store[index] if index is not None else None


class FastAttrSC:
    """Threshold prefilter followed by the real AttrSC hard gate and selection.

    Entries below tau cannot be served. With no eviction, learning or adaptive
    threshold, omitting their exposure-counter updates cannot affect decisions.
    The 1e-5 margin keeps float32 boundary cases for native scalar selection.
    This runner does not report exposure statistics or native full-scan latency.
    """

    def __init__(self, threshold, decomposer=None):
        self.cache = AttrSC(max_capacity=float("inf"), gate_profile="typed",
                            missing_attribute_policy="compatible")
        self.threshold = threshold
        self.decomposer = decomposer or RuleBasedDecomposer()
        self.vectors = CosineIndex()
        self.entries = []

    def lookup(self, query, vector):
        self.decomposition = self.decomposer(query)
        scores = self.vectors.scores(vector)
        indices = np.flatnonzero(scores >= self.threshold - 1e-5)
        view = copy(self.cache)
        view.entries = {self.entries[i].entry_id: self.entries[i] for i in indices}
        result = view.lookup_two_tier(self.decomposition.sub_goals, vector,
            cosine_threshold=self.threshold, test_content_tokens=self.decomposition.content_tokens)
        if result.state == LookupState.ALL:
            entry = result.chosen_entries[0]
            return int(entry.entry_id.split(":")[1]), entry.answer, result.debug.get("score")
        return None, None, None

    def insert(self, row, query, answer, vector):
        entry = build_cache_entry(query, self.decomposition, answer, vector)
        entry.entry_id = f"combo:{row}"
        self.cache.insert(entry)
        self.entries.append(entry)
        self.vectors.append(vector)


class JournalJudge:
    """Actual Ollama receipts, with deterministic replay of completed calls.

    Incomplete calls block resumption because their token usage is unknown.
    Unknown or malformed verdicts conservatively reject, with raw text saved.
    No labels or current reference answers enter these prompts.
    """

    def __init__(self, path, *, url, model, seed, method, client=None):
        self.path = Path(path)
        self.url, self.model, self.seed, self.method = url.rstrip("/"), model, seed, method
        self.position = -1
        self.calls = self.input_tokens = self.output_tokens = self.unresolved = self.replayed = 0
        self.seconds = 0.0
        self.completed, pending = {}, set()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                item = json.loads(line)
                if item["kind"] == "start":
                    pending.add(item["key"])
                elif item["kind"] == "receipt":
                    self.completed[item["key"]] = item
                    pending.discard(item["key"])
        if pending:
            raise RuntimeError(f"unknown usage for {len(pending)} interrupted judge calls in {self.path}")
        self.stream = self.path.open("a")
        self.client = client or httpx.Client(timeout=900, trust_env=False)

    def generate(self, prompt, *, system=None, **_kwargs):
        key = content_hash([self.method, self.seed, self.position, system, prompt])
        if key in self.completed:
            item = self.completed[key]
            self.replayed += 1
        else:
            append_json(self.stream, {"kind": "start", "key": key, "method": self.method,
                "seed": self.seed, "position": self.position, "system": system, "prompt": prompt})
            os.fsync(self.stream.fileno())
            messages = ([{"role": "system", "content": system}] if system else [])
            messages.append({"role": "user", "content": prompt})
            started = time.perf_counter()
            response = self.client.post(self.url + "/api/chat", json={"model": self.model,
                "messages": messages, "stream": False, "think": False, "keep_alive": "15m",
                "options": {"temperature": 0, "seed": self.seed, "num_predict": 16, "num_ctx": 32768}})
            response.raise_for_status()
            body = response.json()
            inp, out = body.get("prompt_eval_count"), body.get("eval_count")
            if type(inp) is not int or type(out) is not int or min(inp, out) < 0 or inp + out == 0:
                raise ValueError("judge returned unknown token usage")
            raw = body.get("message", {}).get("content", "")
            verdict = raw.strip().casefold()
            item = {"kind": "receipt", "key": key, "method": self.method, "seed": self.seed,
                "position": self.position, "model": body.get("model"), "raw_text": raw,
                "verdict": verdict if verdict in {"yes", "no"} else "unresolved",
                "input_tokens": inp, "output_tokens": out, "seconds": time.perf_counter() - started,
                "done_reason": body.get("done_reason"), "prompt_eval_duration": body.get("prompt_eval_duration"),
                "eval_duration": body.get("eval_duration")}
            append_json(self.stream, item)
            os.fsync(self.stream.fileno())
            self.completed[key] = item
        self.calls += 1
        self.input_tokens += item["input_tokens"]
        self.output_tokens += item["output_tokens"]
        self.seconds += item["seconds"]
        self.unresolved += item["verdict"] == "unresolved"
        return LLMResponse("YES" if item["verdict"] == "yes" else "NO",
            usage={"prompt_tokens": item["input_tokens"], "completion_tokens": item["output_tokens"]})

    def close(self):
        self.stream.close()
        self.client.close()


def audit_rows(rows):
    grouped, prompts = defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        grouped[(row["dataset_name"], row["ID_Set"])].append(i)
        prompts[row["prompt"]].append(i)
    conflicts = [(key, indices) for key, indices in grouped.items()
                 if len({rows[i]["response_llama_3_8b"] for i in indices}) > 1]
    return {"rows": len(rows), "unique_original_ids": len({r["id"] for r in rows}),
        "duplicate_original_id_rows": len(rows) - len({r["id"] for r in rows}),
        "unique_prompts": len(prompts), "duplicate_prompt_rows": len(rows) - len(prompts),
        "duplicate_prompt_groups_crossing_classes": sum(
            len({(rows[i]["dataset_name"], rows[i]["ID_Set"]) for i in indices}) > 1
            for indices in prompts.values()),
        "sources": dict(Counter(r["dataset_name"] for r in rows)), "semantic_classes": len(grouped),
        "singleton_classes": sum(len(v) == 1 for v in grouped.values()),
        "classes_with_different_replay_answers": len(conflicts),
        "rows_in_classes_with_different_replay_answers": sum(len(v) for _, v in conflicts),
        "class_answer_conflict_examples": [{"source": k[0], "class": k[1], "rows": len(v),
            "answers": dict(Counter(rows[i]["response_llama_3_8b"] for i in v))}
            for k, v in conflicts[:4]],
        "empty_prompts": sum(not (r["prompt"] or "").strip() for r in rows),
        "empty_replay_answers": sum(not (r["response_llama_3_8b"] or "").strip() for r in rows)}


def event_metrics(events):
    n = len(events)
    hits = [e for e in events if e["hit"]]
    classes = sum(e["class_match"] for e in hits)
    exact = sum(e["answer_match"] for e in hits)
    classification = [e for e in events if e["source"] != "lm arena"]
    chits = [e for e in classification if e["hit"]]
    consistent = sum(e["answer_match"] for e in chits)
    available = [e for e in events if e["class_available_before_request"]]
    h = len(hits)
    return {"requests": n, "hits": h, "misses": n - h, "hit_rate": h / n if n else None,
        "class_correct_hits": classes, "class_incorrect_hits": h - classes,
        "class_hit_precision": classes / h if h else None,
        "class_false_hit_rate": (h - classes) / n if n else None,
        "answer_exact_hits": exact, "answer_exact_hit_precision": exact / h if h else None,
        "classification_requests": len(classification), "classification_hits": len(chits),
        "classification_answer_consistent_hits": consistent,
        "classification_answer_hit_precision": consistent / len(chits) if chits else None,
        "classification_replay_agreement": (len(classification) - len(chits) + consistent) / len(classification)
            if classification else None,
        "requests_with_cached_class": len(available),
        "class_correct_hits_when_class_available": sum(e["hit"] and e["class_match"] for e in available)}


def run_one(method, seed, rows, vectors, args, protocol):
    directory = args.output / method / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != protocol:
            raise ValueError(f"refusing to mix protocols in {directory}")
        if (directory / "summary.json").exists():
            return json.loads((directory / "summary.json").read_text())
    else:
        write_json(manifest_path, protocol)
    encoder = CurrentEncoder()
    judge = JournalJudge(directory / "judge_calls.jsonl", url=args.judge_url,
        model=args.judge_model, method=method, seed=seed)
    if method == "attrsc":
        cache = FastAttrSC(args.attrsc_threshold)
    elif method == "cortex":
        cache = FastCortex(capacity=float("inf"), sim_threshold=args.cortex_threshold,
                           sentence_model=encoder, judge_llm=judge)
    else:
        cache = FastKrites(capacity=float("inf"), threshold=args.krites_threshold,
                           sigma_min=args.krites_sigma_min, sentence_model=encoder)
    order = np.random.default_rng(seed).permutation(len(rows)).tolist()
    if args.limit:
        order = order[:args.limit]
    write_json(directory / "order.json", order)
    events, cached_classes = [], set()
    temporary = directory / "events.inprogress.jsonl"
    started = time.perf_counter()
    try:
        with temporary.open("w") as stream:
            for position, row_index in enumerate(order):
                row, vector = rows[row_index], vectors[row_index]
                query = row["prompt"]
                encoder.expose(query, vector)
                judge.position = position
                before = (judge.calls, judge.input_tokens, judge.output_tokens)
                tick = time.perf_counter()
                origin, answer, score, tier, promoted_origin = None, None, None, "miss", None
                if method == "attrsc":
                    origin, answer, score = cache.lookup(query, vector)
                elif method == "cortex":
                    result = cache.lookup(query)
                    if result:
                        answer, score, _ = result
                        if answer:
                            origin = cache.origins[cache.last_index]
                else:
                    lookup = cache.lookup(query)
                    score, tier = lookup.sim, lookup.tier
                    if lookup.hit:
                        answer = lookup.answer
                        origin = (cache.static_origins[cache.last_static] if tier == "static"
                                  else cache.dynamic_origins[cache.last_dynamic])
                lookup_seconds = time.perf_counter() - tick
                hit = origin is not None
                current_class = (row["dataset_name"], row["ID_Set"])
                class_available = current_class in cached_classes
                # The evaluator reads the reference only after lookup has committed.
                reference = row["response_llama_3_8b"]
                if not hit:
                    if method == "attrsc":
                        cache.insert(row_index, query, reference, vector)
                    elif method == "cortex":
                        cache.current_origin = row_index
                        cache.insert(query, reference)
                    else:
                        cache.current_origin = row_index
                        if position < args.krites_static_prefix:
                            cache.insert_static(query, reference)
                        else:
                            cache.insert_dynamic(query, reference)
                        if position >= args.krites_static_prefix and lookup.grey_zone:
                            cached_q, cached_a = lookup.static_candidate
                            cached_origin = cache.static_origins[cache.last_static]
                            cache.current_origin = cached_origin
                            previous = cache.promotions
                            cache.verify_and_promote(query, cached_q, cached_a, judge)
                            if cache.promotions > previous:
                                promoted_origin = cached_origin
                    cached_classes.add(current_class)
                class_match = bool(hit and (rows[origin]["dataset_name"], rows[origin]["ID_Set"]) == current_class)
                answer_match = bool(hit and answer.strip().casefold() == reference.strip().casefold())
                event = {"position": position, "row_index": row_index, "original_id": row["id"],
                    "source": row["dataset_name"], "class_id": row["ID_Set"], "hit": hit,
                    "origin_row_index": origin, "class_match": class_match, "answer_match": answer_match,
                    "class_available_before_request": class_available, "similarity": score, "tier": tier,
                    "promoted_origin_row_index": promoted_origin, "judge_calls": judge.calls - before[0],
                    "judge_input_tokens": judge.input_tokens - before[1],
                    "judge_output_tokens": judge.output_tokens - before[2],
                    "lookup_seconds": lookup_seconds, "event_seconds": time.perf_counter() - tick}
                events.append(event)
                append_json(stream, event)
                if (position + 1) % args.progress_every == 0 or position + 1 == len(order):
                    print(json.dumps({"method": method, "seed": seed, "completed": position + 1,
                        "total": len(order), "hits": sum(e["hit"] for e in events), "judge_calls": judge.calls,
                        "seconds": round(time.perf_counter() - started, 1)}), flush=True)
        os.replace(temporary, directory / "events.jsonl")
        summary = {"method": method, "seed": seed, **event_metrics(events),
            "judge_calls": judge.calls, "judge_input_tokens": judge.input_tokens,
            "judge_output_tokens": judge.output_tokens, "unresolved_judge_calls": judge.unresolved,
            "judge_call_seconds": judge.seconds, "replayed_judge_calls": judge.replayed,
            "runner_seconds": time.perf_counter() - started,
            "cache_entries": len(cache.entries) if method == "attrsc" else cache.size,
            "promotions": cache.promotions if method == "krites" else 0,
            "by_source": {source: event_metrics([e for e in events if e["source"] == source])
                          for source in sorted({e["source"] for e in events})}}
        write_json(directory / "summary.json", summary)
        return summary
    finally:
        judge.close()


def aggregate(output):
    summaries = [json.loads(path.read_text()) for path in sorted(output.glob("*/seed_*/summary.json"))]
    if not summaries:
        return
    fields = [k for k, v in summaries[0].items() if not isinstance(v, dict)]
    with (output / "comparison.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: s[k] for k in fields} for s in summaries)
    write_json(output / "comparison.json", summaries)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=ROOT / "data/vCache_SemBenchmarkCombo/train.parquet")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--limit", type=int, default=0, help="0 means all rows; nonzero is a pilot")
    parser.add_argument("--attrsc-threshold", type=float, default=0.85)
    parser.add_argument("--krites-threshold", type=float, default=0.85)
    parser.add_argument("--cortex-threshold", type=float, default=0.9)
    parser.add_argument("--krites-sigma-min", type=float, default=0.82)
    parser.add_argument("--krites-static-prefix", type=int, default=512)
    parser.add_argument("--judge-url", default="http://127.0.0.1:6390")
    parser.add_argument("--judge-model", default="qwen3.5:9b")
    parser.add_argument("--progress-every", type=int, default=250)
    args = parser.parse_args(argv)
    if args.limit < 0 or args.progress_every < 1 or args.krites_static_prefix < 0:
        parser.error("invalid limit, progress interval or static prefix")
    if not all(0 <= t <= 1 for t in (args.attrsc_threshold, args.cortex_threshold, args.krites_threshold)):
        parser.error("cosine thresholds must be in [0,1]")
    if not 0 <= args.krites_sigma_min <= args.krites_threshold:
        parser.error("require 0 <= krites sigma_min <= threshold")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    nlp = _get_nlp()
    if nlp is None or "ner" not in nlp.pipe_names:
        raise RuntimeError("spaCy en_core_web_sm with NER is required")
    from attrsc.decompose import rule_based
    rule_based._NLP = DocumentMemo(nlp)
    tags = httpx.get(args.judge_url.rstrip("/") + "/api/tags", timeout=10, trust_env=False)
    tags.raise_for_status()
    models = {m["name"]: m["digest"] for m in tags.json()["models"]}
    if args.judge_model not in models:
        raise ValueError("configured judge model is not installed")
    # Read vector strings in batches to avoid retaining their large Python representation.
    columns = ["id", "ID_Set", "dataset_name", "prompt", "response_llama_3_8b", "output_format"]
    rows = pq.read_table(args.parquet, columns=columns).to_pylist()
    audit = audit_rows(rows)
    if audit["empty_prompts"] or audit["empty_replay_answers"]:
        raise ValueError("empty prompts/answers require an explicit eligibility policy")
    vectors = []
    for batch in pq.ParquetFile(args.parquet).iter_batches(batch_size=512, columns=["emb_gte"]):
        vectors.extend(_parse_embedding(value) for value in batch.column(0).to_pylist())
    vectors = np.stack(vectors)
    write_json(args.output / "data_audit.json", audit)
    packages = {p: importlib.metadata.version(p) for p in
                ("numpy", "scipy", "spacy", "en-core-web-sm", "scikit-learn", "pyarrow", "httpx")}
    source_files = [Path(__file__), ROOT / "baseline/cortex/cortex_wrapper.py",
        ROOT / "baseline/krites/krites_wrapper.py", ROOT / "attrsc/cache/attrsc.py",
        ROOT / "attrsc/cache/entry.py", ROOT / "attrsc/pipeline.py",
        ROOT / "attrsc/decompose/rule_based.py", ROOT / "attrsc/decompose/schema.py"]
    protocol = {"protocol": "semcache_combo_stream_gte_v1", "dataset": str(args.parquet.resolve()),
        "dataset_sha256": sha256(args.parquet), "rows": len(rows), "limit": args.limit,
        "embedding": {"source": "parquet:emb_gte", "dimension": vectors.shape[1],
                      "normalization": "float32 L2", "live_embedding_calls": 0},
        "methods": args.methods, "seeds": args.seeds, "thresholds": {"attrsc": args.attrsc_threshold,
            "krites": args.krites_threshold, "cortex": args.cortex_threshold},
        "krites_sigma_min": args.krites_sigma_min, "krites_static_prefix_requests": args.krites_static_prefix,
        "initial_state": "empty", "capacity": None, "eviction": "none", "order": "numpy PCG64 permutation",
        "miss_backend": "source answer replay after MISS; no live generation",
        "online_judge": {"model": args.judge_model, "digest": models[args.judge_model],
            "url": args.judge_url, "temperature": 0, "think": False, "num_predict": 16, "num_ctx": 32768,
            "unresolved": "reject / skip promotion", "retry_policy": "no hidden retries"},
        "scoring": {"class": "(dataset_name, ID_Set) equality; proxy only",
            "answer": "strip + casefold exact agreement with replay answer; not independent truth",
            "classification_sources": sorted(set(r["dataset_name"] for r in rows) - {"lm arena"})},
        "latency": "accelerated replay on shared hardware; excludes precomputed embedding; not deployment latency",
        "acceleration": "brute-force cosine matrix scan; native scalar near-tie rescoring; AttrSC threshold prefilter; same-query spaCy document memo",
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source_files},
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "packages": packages, "python": platform.python_version()}
    manifest_path = args.output / "protocol.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != protocol:
        raise ValueError("output already contains a different protocol")
    write_json(manifest_path, protocol)
    write_json(args.output / "environment.json", {"started_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "thread_environment": {k: os.environ.get(k) for k in
            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}})
    print(json.dumps({"status": "prepared", "rows": len(rows), "dimension": vectors.shape[1],
                      "output": str(args.output)}), flush=True)
    for method in args.methods:
        for seed in args.seeds:
            run_one(method, seed, rows, vectors, args, protocol)
            aggregate(args.output)
    print(json.dumps({"status": "complete", "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
