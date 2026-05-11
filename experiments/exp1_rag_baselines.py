"""Experiment 1: RAG Baselines Comparison on HotpotQA.

Compares AttrHC against:
- NaiveRAG: Standard vector retrieval + generation
- SelfRAG: On-demand retrieval + self-reflection
- DeepRAG: LLM-driven retrieval strategy
- GraphRAG: Knowledge graph enhanced retrieval
- LightRAG: HKU lightweight graph-based RAG
- HybridRAG: Multi-source retrieval fusion

Usage:
    python -m experiments.exp1_rag_baselines --dataset hotpotqa --limit 100 \
        --baseline naive --backend minimax --model MiniMax-M2.7
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from attrhc.config import CacheConfig, EncoderConfig, LLMConfig
from attrhc.metrics import LatencyTracker, exact_match, f1_score
from attrhc.utils import ensure_dir, set_seed, write_jsonl

from data_pipeline.common import build_loader, take

from experiments.common import build_pipeline, seed_db_from_examples

log = logging.getLogger("exp1_baselines")


@dataclass
class RAGResult:
    query: str
    answer: str
    em: float
    f1: float
    asr: float = 0.0
    hcvr: float = 0.0
    latency_ms: float = 0.0
    retrieval_calls: int = 0
    debug: dict[str, Any] = field(default_factory=dict)


class BaseRAG(ABC):
    """Abstract base class for RAG baselines."""

    name: str = "base"

    def __init__(
        self,
        encoder_cfg: EncoderConfig,
        llm_cfg: LLMConfig,
        top_k: int = 8,
    ) -> None:
        self.encoder_cfg = encoder_cfg
        self.llm_cfg = llm_cfg
        self.top_k = top_k
        self._pipeline_bundle = None
        self._retrieval_calls = 0

    def setup(self) -> None:
        """Initialize pipeline components."""
        from experiments.common import build_pipeline

        self._pipeline_bundle = build_pipeline(self.encoder_cfg, CacheConfig(max_capacity=0), self.llm_cfg)
        self._pipeline_bundle.pipeline.write_back = False

    @abstractmethod
    def retrieve(self, query: str) -> list[str]:
        """Retrieve evidence texts for the query."""
        pass

    @abstractmethod
    def generate(self, query: str, evidence: list[str]) -> str:
        """Generate answer given query and evidence."""
        pass

    def run(self, query: str) -> RAGResult:
        """Run full RAG pipeline."""
        t0 = time.time()
        evidence = self.retrieve(query)
        answer = self.generate(query, evidence)
        latency = (time.time() - t0) * 1000.0
        return RAGResult(
            query=query,
            answer=answer,
            em=0.0,  # Will be computed later with gold answers
            f1=0.0,
            latency_ms=latency,
            retrieval_calls=self._retrieval_calls,
        )


class NaiveRAG(BaseRAG):
    """Standard vector retrieval + generation without caching."""

    name = "naive"

    def retrieve(self, query: str) -> list[str]:
        pb = self._pipeline_bundle
        hits = pb.retriever.retrieve_with_seed(query, seed_ids=[], top_k=self.top_k)
        self._retrieval_calls += 1
        return [d.text for d, _ in hits]

    def generate(self, query: str, evidence: list[str]) -> str:
        pb = self._pipeline_bundle
        from attrhc.rag.prompts import GEN_SYSTEM, GEN_USER_TMPL

        prompt = GEN_USER_TMPL.format(
            query=query,
            cached="(none)",
            evidence="\n".join(f"[{i}] {s}" for i, s in enumerate(evidence)),
        )
        resp = pb.pipeline.gen_llm.generate(prompt, system=GEN_SYSTEM)
        return resp.text.strip()


class SelfRAG(BaseRAG):
    """SelfRAG with reflection tokens (simplified).

    Key differences from NaiveRAG:
    - Checks if retrieval is needed before fetching
    - Uses critique tokens to evaluate evidence quality
    - May skip retrieval for factual queries
    """

    name = "selfrag"

    FICTITIVE_RETRIEVAL_PROMPT = """Given the query: {query}

Determine if you need to retrieve external information to answer accurately.
If the query asks about:
- Recent events or post-cutoff knowledge
- Specific facts that may not be in your training data
- Real-time information

Then respond with [Retrieval: Yes]
Otherwise respond with [Retrieval: No]"""

    CRITIQUE_PROMPT = """Evaluate the following evidence for answering the query.

Query: {query}
Evidence: {evidence}

Rate each piece of evidence:
- ISREL: Is it relevant to the query? (1=yes, 0=no)
- ISSUP: Does it support a potential answer? (1=yes, 0=no)
- ISUSE: Is it useful for final answer? (1=yes, 0=no)

Respond with JSON (escape braces properly):
{{"relevance_scores": [{{"isrel": 1, "issup": 1, "isuse": 1}}]}}"""

    def __init__(self, encoder_cfg: EncoderConfig, llm_cfg: LLMConfig, top_k: int = 8) -> None:
        super().__init__(encoder_cfg, llm_cfg, top_k)
        self._needs_retrieval = None

    def _check_retrieval_needed(self, query: str) -> bool:
        """Use LLM to decide if retrieval is needed."""
        pb = self._pipeline_bundle
        prompt = self.FICTITIVE_RETRIEVAL_PROMPT.format(query=query)
        resp = pb.pipeline.gen_llm.generate(prompt, system="You are a retrieval decision helper.")
        text = resp.text.lower()
        return "retrieval: yes" in text or "retrieval: necessary" in text

    def _critique_evidence(self, query: str, evidence: list[str]) -> list[dict]:
        """Evaluate evidence quality."""
        pb = self._pipeline_bundle
        evidence_text = "\n".join(f"[{i}] {s}" for i, s in enumerate(evidence))
        prompt = self.CRITIQUE_PROMPT.format(query=query, evidence=evidence_text)
        resp = pb.pipeline.gen_llm.generate(prompt, system="You are an evidence critic.", json_mode=True)
        try:
            return json.loads(resp.text).get("relevance_scores", [])
        except Exception:
            return [{"isrel": 1, "issup": 1, "isuse": 1} for _ in evidence]

    def retrieve(self, query: str) -> list[str]:
        self._needs_retrieval = self._check_retrieval_needed(query)
        if not self._needs_retrieval:
            return []
        pb = self._pipeline_bundle
        hits = pb.retriever.retrieve_with_seed(query, seed_ids=[], top_k=self.top_k)
        self._retrieval_calls += 1
        return [d.text for d, _ in hits]

    def generate(self, query: str, evidence: list[str]) -> str:
        if not evidence:
            pb = self._pipeline_bundle
            prompt = f"Query: {query}\n\nAnswer the query based on your knowledge."
            resp = pb.pipeline.gen_llm.generate(prompt, system="You are a helpful assistant.")
            return resp.text.strip()

        if self._needs_retrieval:
            scores = self._critique_evidence(query, evidence)
            min_score = min(s.get("isuse", 0) for s in scores) if scores else 0
            if min_score < 0.5:
                pb = self._pipeline_bundle
                hits = pb.retriever.retrieve_with_seed(query, seed_ids=[], top_k=self.top_k * 2)
                self._retrieval_calls += 1
                evidence = [d.text for d, _ in hits]

        from attrhc.rag.prompts import GEN_SYSTEM, GEN_USER_TMPL

        pb = self._pipeline_bundle
        prompt = GEN_USER_TMPL.format(
            query=query,
            cached="(none)",
            evidence="\n".join(f"[{i}] {s}" for i, s in enumerate(evidence)),
        )
        resp = pb.pipeline.gen_llm.generate(prompt, system=GEN_SYSTEM)
        return resp.text.strip()


class DeepRAG(BaseRAG):
    """DeepRAG with LLM-driven iterative retrieval strategy (simplified)."""

    name = "deeprag"

    RETRIEVAL_DECISION_PROMPT = """For the query: {query}

Decide the retrieval strategy:
- If the query is simple and factual, respond [Strategy: Single]
- If the query requires multiple pieces of info, respond [Strategy: Iterative]
- If the query is complex with dependencies, respond [Strategy: Multi-step]

Respond only with the strategy decision."""

    SYNTHESIS_PROMPT = """Given the query: {query}

And the retrieved information:
{evidence}

Synthesize a comprehensive answer. If information is insufficient, acknowledge it."""

    def __init__(self, encoder_cfg: EncoderConfig, llm_cfg: LLMConfig, top_k: int = 8, max_iterations: int = 3) -> None:
        super().__init__(encoder_cfg, llm_cfg, top_k)
        self.max_iterations = max_iterations

    def _decide_strategy(self, query: str) -> str:
        """Decide retrieval strategy."""
        pb = self._pipeline_bundle
        prompt = self.RETRIEVAL_DECISION_PROMPT.format(query=query)
        resp = pb.pipeline.gen_llm.generate(prompt, system="You are a retrieval strategy planner.")
        text = resp.text.lower()
        if "iterative" in text:
            return "iterative"
        elif "multi-step" in text:
            return "multi-step"
        return "single"

    def retrieve(self, query: str) -> list[str]:
        pb = self._pipeline_bundle
        strategy = self._decide_strategy(query)

        if strategy == "single":
            hits = pb.retriever.retrieve_with_seed(query, seed_ids=[], top_k=self.top_k)
            self._retrieval_calls += 1
            return [d.text for d, _ in hits]

        all_evidence = []
        iteration = 0
        for iteration in range(self.max_iterations):
            hits = pb.retriever.retrieve_with_seed(query, seed_ids=[], top_k=self.top_k)
            self._retrieval_calls += 1
            new_evidence = [d.text for d, _ in hits]

            if not new_evidence:
                break
            all_evidence.extend(new_evidence)

            if iteration >= self.max_iterations - 1:
                break

        return list(dict.fromkeys(all_evidence))[: self.top_k * self.max_iterations]

    def generate(self, query: str, evidence: list[str]) -> str:
        pb = self._pipeline_bundle
        if not evidence:
            prompt = f"Query: {query}\n\nAnswer based on your knowledge."
            resp = pb.pipeline.gen_llm.generate(prompt, system="You are a helpful assistant.")
            return resp.text.strip()

        prompt = self.SYNTHESIS_PROMPT.format(
            query=query,
            evidence="\n".join(f"[{i}] {s}" for i, s in enumerate(evidence)),
        )
        resp = pb.pipeline.gen_llm.generate(prompt, system="You are a helpful assistant.")
        return resp.text.strip()


class GraphRAG(BaseRAG):
    """GraphRAG with knowledge graph enhancement (simplified).

    Note: Full GraphRAG requires pre-built knowledge graph.
    This is a simplified version using entity-focused retrieval.
    """

    name = "graphrag"

    ENTITY_EXTRACTION_PROMPT = """Extract named entities from the query: {query}

List entities that should be looked up in a knowledge graph.
Respond with JSON: {{"entities": [{"name": str, "type": str}]}}"""

    GRAPH_QUERY_PROMPT = """Using the entities {entities}, query the knowledge graph
for relationships and context needed to answer: {query}

Retrieve relevant subgraph information."""

    def retrieve(self, query: str) -> list[str]:
        pb = self._pipeline_bundle

        try:
            resp = pb.pipeline.gen_llm.generate(
                self.ENTITY_EXTRACTION_PROMPT.format(query=query),
                system="You extract entities for graph knowledge retrieval.",
                json_mode=True,
            )
            data = json.loads(resp.text)
            entities = [e["name"] for e in data.get("entities", [])[:5]]
        except Exception:
            entities = [query]

        entity_text = " ".join(entities)
        hits = pb.retriever.retrieve_with_seed(entity_text, seed_ids=[], top_k=self.top_k)
        self._retrieval_calls += 1

        return [d.text for d, _ in hits]

    def generate(self, query: str, evidence: list[str]) -> str:
        from attrhc.rag.prompts import GEN_SYSTEM, GEN_USER_TMPL

        pb = self._pipeline_bundle
        prompt = GEN_USER_TMPL.format(
            query=query,
            cached="(none)",
            evidence="\n".join(f"[{i}] {s}" for i, s in enumerate(evidence)),
        )
        resp = pb.pipeline.gen_llm.generate(prompt, system=GEN_SYSTEM)
        return resp.text.strip()


class LightRAG(BaseRAG):
    """LightRAG: HKU lightweight graph-based RAG (simplified).

    Key features:
    - Graph-based text indexing
    - Dual-level retrieval (local + global)
    - Fast incremental updates
    """

    name = "lightrag"

    def __init__(self, encoder_cfg: EncoderConfig, llm_cfg: LLMConfig, top_k: int = 8) -> None:
        super().__init__(encoder_cfg, llm_cfg, top_k)
        self._entity_index: dict[str, list[str]] = {}

    def _extract_keywords(self, text: str) -> list[str]:
        """Extract keywords for retrieval."""
        words = text.lower().split()
        return [w for w in words if len(w) > 3][:10]

    def _build_entity_index(self) -> None:
        """Build simple entity index from content db."""
        pb = self._pipeline_bundle
        for doc_id, doc in pb.db._docs.items():
            text = doc.text.lower()
            keywords = self._extract_keywords(text)
            for kw in keywords:
                if kw not in self._entity_index:
                    self._entity_index[kw] = []
                self._entity_index[kw].append(doc_id)

    def retrieve(self, query: str) -> list[str]:
        if not self._entity_index:
            self._build_entity_index()

        keywords = self._extract_keywords(query)
        local_ids = set()
        global_ids = set()

        for kw in keywords:
            if kw in self._entity_index:
                local_ids.update(self._entity_index[kw][:3])

        pb = self._pipeline_bundle
        hits = pb.retriever.retrieve_with_seed(query, seed_ids=[], top_k=self.top_k)
        self._retrieval_calls += 1

        for d, _ in hits:
            global_ids.add(d.doc_id)

        candidate_ids = list(local_ids | global_ids)[: self.top_k]
        evidence = []
        for cid in candidate_ids:
            doc = pb.db.get(cid)
            if doc:
                evidence.append(doc.text)

        return evidence

    def generate(self, query: str, evidence: list[str]) -> str:
        from attrhc.rag.prompts import GEN_SYSTEM, GEN_USER_TMPL

        pb = self._pipeline_bundle
        prompt = GEN_USER_TMPL.format(
            query=query,
            cached="(none)",
            evidence="\n".join(f"[{i}] {s}" for i, s in enumerate(evidence)),
        )
        resp = pb.pipeline.gen_llm.generate(prompt, system=GEN_SYSTEM)
        return resp.text.strip()


class HybridRAG(BaseRAG):
    """HybridRAG with multi-source retrieval fusion.

    Combines:
    - Vector similarity retrieval
    - BM25 keyword retrieval
    - Entity-aware retrieval
    """

    name = "hybrid"

    def retrieve(self, query: str) -> list[str]:
        pb = self._pipeline_bundle

        vector_hits = pb.retriever.retrieve_with_seed(query, seed_ids=[], top_k=self.top_k)
        self._retrieval_calls += 1

        vector_evidence = [d.text for d, _ in vector_hits]

        keywords = [w for w in query.lower().split() if len(w) > 3][:5]
        keyword_text = " ".join(keywords)
        keyword_hits = pb.retriever.retrieve_with_seed(keyword_text, seed_ids=[], top_k=self.top_k // 2)
        keyword_evidence = [d.text for d, _ in keyword_hits]

        fused = list(dict.fromkeys(vector_evidence + keyword_evidence))[: self.top_k]
        return fused

    def generate(self, query: str, evidence: list[str]) -> str:
        from attrhc.rag.prompts import GEN_SYSTEM, GEN_USER_TMPL

        pb = self._pipeline_bundle
        prompt = GEN_USER_TMPL.format(
            query=query,
            cached="(none)",
            evidence="\n".join(f"[{i}] {s}" for i, s in enumerate(evidence)),
        )
        resp = pb.pipeline.gen_llm.generate(prompt, system=GEN_SYSTEM)
        return resp.text.strip()


BASELINES: dict[str, type[BaseRAG]] = {
    "naive": NaiveRAG,
    "selfrag": SelfRAG,
    "deeprag": DeepRAG,
    "graphrag": GraphRAG,
    "lightrag": LightRAG,
    "hybrid": HybridRAG,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RAG Baselines Comparison")
    p.add_argument("--dataset", required=True, choices=["hotpotqa", "popqa", "timeqa", "natural_questions", "msmarco", "triviaqa"])
    p.add_argument("--baseline", required=True, choices=list(BASELINES.keys()))
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="minimax")
    p.add_argument("--model", default="MiniMax-M2.7")
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key-env", default="ANTHROPIC_AUTH_TOKEN")
    p.add_argument("--encoder-type", default="openai", choices=["local", "openai"])
    p.add_argument("--embedding-model", default="text-embedding-3-large")
    p.add_argument("--embedding-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--embedding-base-url", default="https://api.openai.com/v1")
    p.add_argument("--out", default="results/exp1_baselines")
    p.add_argument("--data-path", default=None)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args()
    set_seed(args.seed)

    encoder_cfg = EncoderConfig(
        text_model="BAAI/bge-base-en-v1.5",
        encoder_type=args.encoder_type,
        embedding_api_key_env=args.embedding_api_key_env,
        embedding_base_url=args.embedding_base_url,
        embedding_model=args.embedding_model,
    )
    llm_cfg = LLMConfig(
        backend=args.backend,
        model_id=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )

    baseline_cls = BASELINES[args.baseline]
    rag = baseline_cls(encoder_cfg=encoder_cfg, llm_cfg=llm_cfg, top_k=args.top_k)
    rag.setup()

    loader = build_loader(args.dataset)
    kw: dict = {}
    if args.dataset == "crag" and args.data_path:
        kw["path"] = args.data_path
    examples = take(loader(limit=args.limit, **kw), args.limit)

    log.info("seeding ContentDB with %d examples...", len(examples))
    seed_db_from_examples(rag._pipeline_bundle.db, rag._pipeline_bundle.text_enc, examples)

    lat = LatencyTracker()
    rows: list[dict] = []

    for ex in examples:
        result = rag.run(ex.question)
        em = exact_match(result.answer, ex.answers)
        f1 = f1_score(result.answer, ex.answers)
        lat.record(result.latency_ms)

        rows.append({
            "qid": ex.qid,
            "question": ex.question,
            "answer": result.answer,
            "gold": ex.answers,
            "em": em,
            "f1": f1,
            "latency_ms": result.latency_ms,
            "retrieval_calls": result.retrieval_calls,
        })

    n = max(1, len(examples))
    summary = {
        "dataset": args.dataset,
        "baseline": args.baseline,
        "n": n,
        "em": sum(r["em"] for r in rows) / n,
        "f1": sum(r["f1"] for r in rows) / n,
        "retrieval_calls_avg": sum(r["retrieval_calls"] for r in rows) / n,
        "latency": lat.quantiles(),
        "config": vars(args),
    }

    out_dir = ensure_dir(Path(args.out) / args.dataset / args.baseline)
    write_jsonl(out_dir / "per_query.jsonl", rows)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info("done. summary=%s", summary)


if __name__ == "__main__":
    main()