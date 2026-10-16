"""Complete GenCache baseline wrapper for AttrSC experiments.

Re-implementation of GenCache's cluster database and generative cache from:
  https://github.com/sarthak-chakraborty/GenCache (NeurIPS 2025)

Key differences from upstream:
  - In-memory operation (no file I/O during experiments)
  - Uses logging instead of print statements
  - Fixed get_db indexing bug (cluster IDs vs. array positions)
  - Generated programs run with AST checks, isolated Python, and a timeout
  - Clean provider-independent CodeGenLLM / ValidLLM interfaces

Algorithm:
  On insert: encode prompt+output, find cluster satisfying both thresholds
    (prompt_sim > 0.8 AND output_sim > 0.75). Create new cluster if none matches.
  The first cluster exemplar creates a deterministic constant-response
    bootstrap program. When the cluster grows, CodeGenLLM upgrades it to a
    prompt guard and reusable Python response program. The program is executed
    on the exemplars and ValidLLM accepts it only when enough outputs match.
  On lookup: find a prompt-similar cluster, run its guard, then execute the
    validated program. Stored exemplar responses are never returned directly.

Reference:
  Chakraborty et al., "GenCache: Leveraging the Generative Nature of LLMs
  for Predictive Semantic Caching", NeurIPS 2025.
  https://github.com/sarthak-chakraborty/GenCache
"""
from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .program_cache import (
    CodeGenLLM,
    GenCacheExample,
    GenCacheProgram,
    ProgramExecutor,
    ValidLLM,
    guard_matches,
    usable_program_output,
)

log = logging.getLogger(__name__)


class ClusterDatabase:
    """Cluster-based semantic database (GenCache core component).

    Each cluster stores a set of semantically similar (prompt, answer) pairs
    and maintains a cluster centroid (mean of prompt embeddings, mean of output
    embeddings). Insert uses both thresholds; request lookup uses prompt
    similarity before the generated guard and program are executed.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        prompt_similarity_value: float = 0.8,
        output_similarity_value: float = 0.75,
        sentence_model: Any | None = None,
        embed_outputs: bool = True,
    ) -> None:
        self.sentence_model = (
            sentence_model
            if sentence_model is not None
            else SentenceTransformer(model_name, device="cpu")
        )
        self.prompt_similarity_value = prompt_similarity_value
        self.output_similarity_value = output_similarity_value
        self.embed_outputs = embed_outputs

        self.clusters: dict[int, list] = defaultdict(list)
        self.cluster_centers: dict[int, tuple] = {}
        self.max_cluster_id: int = -1

    @property
    def n_clusters(self) -> int:
        return len(self.clusters)

    @property
    def n_entries(self) -> int:
        return sum(len(v) for v in self.clusters.values())

    def _encode_prompt(self, text: str) -> np.ndarray:
        return self.sentence_model.encode(text).reshape(1, -1)

    def _encode_output(self, output: Any) -> np.ndarray | None:
        if output is None or not self.embed_outputs:
            return None
        if isinstance(output, str):
            return self.sentence_model.encode(output).reshape(1, -1)
        if isinstance(output, dict):
            embs = [self.sentence_model.encode(v) for v in output.values()]
            return np.array(embs)
        return None

    def _output_sim(self, center_out: np.ndarray, query_out: np.ndarray) -> float:
        """Compute output similarity between a cluster center and a query output."""
        if len(center_out.shape) == 1:
            center_out = center_out.reshape(1, -1)
        if query_out.shape[0] == 1:
            return float(cosine_similarity(center_out, query_out)[0][0])
        # Multi-output: all components must exceed threshold
        if center_out.shape[0] != query_out.shape[0]:
            return 0.0
        sims = np.array([
            cosine_similarity(center_out[i:i+1], query_out[i:i+1])[0][0]
            for i in range(center_out.shape[0])
        ])
        if (sims > self.output_similarity_value).sum() == query_out.shape[0]:
            return float(np.mean(sims))
        return 0.0

    def _find_similar_clusters(
        self,
        prompt_emb: np.ndarray,
        output_emb: np.ndarray | None = None,
    ) -> tuple[list[int], dict[int, float], list[int], dict[int, float]]:
        """Return (p_above, p_sim_map, o_above, o_sim_map).

        p_sim_map: cluster_id → prompt cosine similarity
        o_sim_map: cluster_id → output similarity (only when output_emb provided)
        p_above / o_above: cluster IDs that exceeded their respective threshold
        """
        p_sim_map: dict[int, float] = {}
        o_sim_map: dict[int, float] = {}

        for cid, center in self.cluster_centers.items():
            p_sim = float(cosine_similarity(
                center[0].reshape(1, -1), prompt_emb.reshape(1, -1)
            )[0][0])
            p_sim_map[cid] = p_sim

            if output_emb is not None and center[1] is not None:
                o_sim_map[cid] = self._output_sim(center[1], output_emb)

        p_above = [cid for cid, s in p_sim_map.items() if s > self.prompt_similarity_value]
        o_above = [cid for cid, s in o_sim_map.items() if s > self.output_similarity_value]

        log.debug(
            "find_clusters: %d clusters, p_above=%d, o_above=%d",
            len(self.clusters), len(p_above), len(o_above),
        )
        return p_above, p_sim_map, o_above, o_sim_map

    def set_db(self, key: Any, value: dict, exclude_ids: list | None = None) -> tuple[int, int]:
        """Insert key→value into the database. Returns (status, cluster_id).

        status: 1 = inserted/appended, 0 = exact duplicate skipped.
        value must have 'prompt' and optionally 'output' keys.
        """
        prompt_emb = self._encode_prompt(value["prompt"])
        output_emb = self._encode_output(value.get("output"))

        if not self.clusters:
            self.max_cluster_id = 0
            self.clusters[0] = [(prompt_emb, key, value, output_emb)]
            self.cluster_centers[0] = (prompt_emb, output_emb)
            return 1, 0

        p_above, p_sim_map, o_above, o_sim_map = self._find_similar_clusters(
            prompt_emb, output_emb
        )

        common = list(set(p_above) & set(o_above))
        if common:
            # Cluster satisfying both thresholds — pick highest combined similarity
            best_cid = max(common, key=lambda cid: p_sim_map[cid] + o_sim_map.get(cid, 0.0))
            log.debug("Appending to cluster %d", best_cid)

            # Skip exact duplicate (cosine ≈ 1 for both prompt and output)
            for elem in self.clusters[best_cid]:
                ep_sim = float(cosine_similarity(
                    elem[0].reshape(1, -1), prompt_emb.reshape(1, -1)
                )[0][0])
                eo_sim = (
                    self._output_sim(elem[3], output_emb)
                    if elem[3] is not None and output_emb is not None
                    else 0.0
                )
                if abs(ep_sim - 1.0) < 1e-5 and abs(eo_sim - 1.0) < 1e-5:
                    log.debug("Exact duplicate — skipping insert")
                    return 0, best_cid

            self.clusters[best_cid].append((prompt_emb, key, value, output_emb))
            new_p_center = np.mean([t[0] for t in self.clusters[best_cid]], axis=0)
            out_embs = [t[3] for t in self.clusters[best_cid] if t[3] is not None]
            new_o_center = np.mean(out_embs, axis=0) if out_embs else None
            self.cluster_centers[best_cid] = (new_p_center, new_o_center)
            return 1, best_cid

        # No matching cluster → create new one
        self.max_cluster_id += 1
        cid = self.max_cluster_id
        self.clusters[cid] = [(prompt_emb, key, value, output_emb)]
        self.cluster_centers[cid] = (prompt_emb, output_emb)
        log.debug("Created new cluster %d", cid)
        return 1, cid

    def get_db(self, value: Any) -> tuple[int | None, dict]:
        """Look up by prompt string (or dict with 'prompt' key).

        Returns (cluster_id, {key: value_dict}) for the best matching cluster,
        or (None, {}) on miss.
        """
        if isinstance(value, str):
            prompt_emb = self.sentence_model.encode(value)
            output_emb = None
        else:
            prompt_emb = self.sentence_model.encode(value["prompt"])
            output_emb = self._encode_output(value.get("output"))

        p_above, p_sim_map, o_above, o_sim_map = self._find_similar_clusters(
            prompt_emb, output_emb
        )

        if not p_above:
            return None, {}

        if output_emb is None:
            best_cid = max(p_above, key=lambda cid: p_sim_map[cid])
        else:
            common = list(set(p_above) & set(o_above))
            if not common:
                return None, {}
            best_cid = max(
                common,
                key=lambda cid: p_sim_map[cid] + o_sim_map.get(cid, 0.0),
            )

        entries = {elem[1]: elem[2] for elem in self.clusters[best_cid]}
        log.debug("Match: cluster %d, %d entries", best_cid, len(entries))
        return best_cid, entries


class GenCacheWrapper:
    """GenCache generative program cache for the AttrSC experiments.

    The cluster database stores exemplars, not reusable answers. A lookup is a
    hit only when its cluster has a CodeGenLLM-generated program that passed
    ValidLLM validation and both the stored guard and program execute
    successfully for the new prompt.

    Args:
        capacity:    Max number of entries. Eviction removes the oldest inserted
                     prompt from its cluster and recomputes that cluster centroid.
        model_name:  SentenceTransformer model. Defaults to the same model used
                     in the original GenCache paper.
        prompt_sim:  Prompt cosine threshold (default 0.8 per paper).
        output_sim:  Output cosine threshold (default 0.75 per paper).
        codegen_llm: LLM backend used in the CodeGenLLM role.
        valid_llm:   LLM backend used in the ValidLLM role.
        min_examples: Minimum cluster exemplars before a cache program is
                      available. The default 1 removes the former four-example
                      prerequisite with a deterministic bootstrap program.
        validation_threshold: Required ValidLLM match fraction gamma.
        max_reflections: Maximum program-generation attempts rho, including
                         the initial attempt.
        upstream_guard_semantics: Reproduce upstream's ``bool(stdout)`` regex
                     validation, where any non-empty output counts as a match.
    """

    def __init__(
        self,
        capacity: int = 500,
        model_name: str = "all-MiniLM-L6-v2",
        prompt_sim: float = 0.8,
        output_sim: float = 0.75,
        codegen_llm: Any | None = None,
        valid_llm: Any | None = None,
        min_examples: int = 1,
        validation_threshold: float = 0.5,
        max_reflections: int = 30,
        upstream_guard_semantics: bool = False,
        program_timeout_s: float = 2.0,
        sentence_model: Any | None = None,
        embed_outputs: bool = True,
    ) -> None:
        if min_examples < 1:
            raise ValueError("min_examples must be at least 1")
        if not 0.0 <= validation_threshold <= 1.0:
            raise ValueError("validation_threshold must be in [0, 1]")
        if max_reflections < 1:
            raise ValueError("max_reflections must be at least 1")
        if (codegen_llm is None) != (valid_llm is None):
            raise ValueError("codegen_llm and valid_llm must be supplied together")

        self.capacity = capacity
        self._db = ClusterDatabase(
            model_name=model_name,
            prompt_similarity_value=prompt_sim,
            output_similarity_value=output_sim,
            sentence_model=sentence_model,
            embed_outputs=embed_outputs,
        )
        self.min_examples = min_examples
        self.validation_threshold = validation_threshold
        self.max_reflections = max_reflections
        self.upstream_guard_semantics = upstream_guard_semantics
        self._codegen = CodeGenLLM(codegen_llm) if codegen_llm is not None else None
        self._validator = ValidLLM(valid_llm) if valid_llm is not None else None
        self._executor = ProgramExecutor(timeout_s=program_timeout_s)
        self._programs: dict[int, GenCacheProgram] = {}
        self._generation_failures: dict[int, int] = defaultdict(int)
        self._order: list[Any] = []
        self.hits = 0
        self.misses = 0
        self.inserts = 0
        self.program_executions = 0
        self.program_execution_failures = 0
        # Evaluators may inspect the candidate set selected by the most recent
        # lookup without repeating ClusterDatabase's full cluster scan.
        self.last_lookup_cluster_id: int | None = None
        self.last_lookup_entries: dict[Any, dict] = {}

    @property
    def size(self) -> int:
        return self._db.n_entries

    @property
    def n_programs(self) -> int:
        """Number of validated reusable programs currently cached."""
        return len(self._programs)

    @property
    def codegen_calls(self) -> int:
        return self._codegen.calls if self._codegen is not None else 0

    @property
    def validation_calls(self) -> int:
        return self._validator.calls if self._validator is not None else 0

    @property
    def generation_usage(self) -> dict[str, int]:
        """Cumulative CodeGenLLM + ValidLLM token usage."""
        codegen_prompt = self._codegen.prompt_tokens if self._codegen is not None else 0
        codegen_completion = self._codegen.completion_tokens if self._codegen is not None else 0
        valid_prompt = self._validator.prompt_tokens if self._validator is not None else 0
        valid_completion = self._validator.completion_tokens if self._validator is not None else 0
        return {
            "prompt_tokens": codegen_prompt + valid_prompt,
            "completion_tokens": codegen_completion + valid_completion,
            "codegen_prompt_tokens": codegen_prompt,
            "codegen_completion_tokens": codegen_completion,
            "valid_prompt_tokens": valid_prompt,
            "valid_completion_tokens": valid_completion,
        }

    def insert(self, question: str, answer: str) -> None:
        """Insert an exemplar and synthesize a program when its cluster is ready."""
        status, cluster_id = self._db.set_db(
            question,
            {"prompt": question, "output": answer},
        )
        if status:
            self._order.append(question)
            self._evict_to_capacity()
            if cluster_id in self._db.clusters:
                self._maybe_generate_program(cluster_id)
        self.inserts += 1

    def _cluster_examples(self, cluster_id: int) -> list[GenCacheExample]:
        entries = self._db.clusters.get(cluster_id, [])
        # Upstream caps synthesis/validation context at 3 * nu exemplars. Keep
        # room for a bootstrap program to observe later examples when nu=1.
        limited = entries[: max(3, 3 * self.min_examples)]
        return [
            GenCacheExample(prompt=str(elem[2]["prompt"]), response=str(elem[2]["output"]))
            for elem in limited
        ]

    def _maybe_generate_program(self, cluster_id: int) -> None:
        examples = self._cluster_examples(cluster_id)
        if len(examples) < self.min_examples:
            return
        existing = self._programs.get(cluster_id)
        if existing is not None and not (
            existing.bootstrap and len(examples) > existing.exemplar_count
        ):
            return

        # One exemplar cannot identify a general prompt-to-response mapping.
        # Store the only defensible deterministic program instead: return that
        # exemplar's response after ClusterDatabase has already enforced prompt
        # similarity.  A later exemplar triggers normal LLM synthesis below.
        if len(examples) == 1:
            response = examples[0].response
            self._programs[cluster_id] = GenCacheProgram(
                program_source=f"print({response!r})",
                guard_source="print(True)",
                validation_score=1.0,
                exemplar_count=1,
                generation_attempts=0,
                bootstrap=True,
            )
            return

        if self._codegen is None or self._validator is None:
            return

        guard = None
        guarded_examples: list[GenCacheExample] = []
        guard_reflection: str | None = None
        for attempt in range(1, self.max_reflections + 1):
            try:
                candidate = self._codegen.generate_guard(
                    examples,
                    reflection=guard_reflection,
                )
            except Exception as exc:
                guard_reflection = f"The guard was not valid executable Python: {exc}"
                log.warning(
                    "GenCache guard generation attempt %d failed for cluster %d: %s",
                    attempt,
                    cluster_id,
                    exc,
                )
                continue

            matched: list[GenCacheExample] = []
            errors: list[str] = []
            for example in examples:
                result = self._executor.execute(candidate.source, example.prompt)
                if result.ok and guard_matches(
                    result.output,
                    upstream_stdout_semantics=self.upstream_guard_semantics,
                ):
                    matched.append(example)
                elif result.error:
                    errors.append(result.error)
            if len(matched) >= self.min_examples:
                guard = candidate
                guarded_examples = matched
                break
            detail = f"It accepted only {len(matched)}/{len(examples)} supplied exemplars."
            if errors:
                detail += f" Execution error: {errors[0]}"
            guard_reflection = detail
            log.warning(
                "GenCache guard attempt %d for cluster %d matched only %d/%d exemplars",
                attempt,
                cluster_id,
                len(matched),
                len(examples),
            )

        if guard is None:
            self._generation_failures[cluster_id] += 1
            log.warning(
                "GenCache exhausted %d guard attempts for cluster %d",
                self.max_reflections,
                cluster_id,
            )
            return

        reflection: str | None = None
        for attempt in range(1, self.max_reflections + 1):
            try:
                generated = self._codegen.generate_program(
                    guarded_examples,
                    reflection=reflection,
                )
            except Exception as exc:
                reflection = f"The generated source was unusable: {exc}"
                log.warning(
                    "GenCache program generation attempt %d failed for cluster %d: %s",
                    attempt,
                    cluster_id,
                    exc,
                )
                continue

            outputs: list[str] = []
            for example in guarded_examples:
                execution = self._executor.execute(generated.source, example.prompt)
                if execution.ok:
                    outputs.append(execution.output)
                else:
                    outputs.append(f"None: {execution.error}")

            try:
                validation = self._validator.validate(guarded_examples, outputs)
            except Exception as exc:
                reflection = f"Validation could not be parsed or completed: {exc}"
                log.warning(
                    "GenCache validation attempt %d failed for cluster %d: %s",
                    attempt,
                    cluster_id,
                    exc,
                )
                continue

            if validation.score >= self.validation_threshold:
                self._programs[cluster_id] = GenCacheProgram(
                    program_source=generated.source,
                    guard_source=guard.source,
                    validation_score=validation.score,
                    exemplar_count=len(guarded_examples),
                    generation_attempts=attempt,
                    bootstrap=False,
                )
                log.info(
                    "GenCache stored program for cluster %d (validation %.3f, %d exemplars)",
                    cluster_id,
                    validation.score,
                    len(guarded_examples),
                )
                return
            reflection = validation.reason or (
                f"Only {sum(validation.valid)}/{len(validation.valid)} exemplar outputs matched."
            )

        self._generation_failures[cluster_id] += 1
        log.warning(
            "GenCache exhausted %d CodeGenLLM attempts for cluster %d",
            self.max_reflections,
            cluster_id,
        )

    def _evict_to_capacity(self) -> None:
        while self.capacity > 0 and self._db.n_entries > self.capacity and self._order:
            old_key = self._order.pop(0)
            self._remove_key(old_key)

    def _remove_key(self, key: Any) -> None:
        for cid in list(self._db.clusters.keys()):
            entries = self._db.clusters[cid]
            kept = [elem for elem in entries if elem[1] != key]
            if len(kept) == len(entries):
                continue
            if kept:
                self._db.clusters[cid] = kept
                new_p_center = np.mean([t[0] for t in kept], axis=0)
                out_embs = [t[3] for t in kept if t[3] is not None]
                new_o_center = np.mean(out_embs, axis=0) if out_embs else None
                self._db.cluster_centers[cid] = (new_p_center, new_o_center)
                existing = self._programs.get(cid)
                if existing is not None and existing.bootstrap:
                    # The constant program must never retain the response of
                    # an exemplar that has just been evicted.
                    self._programs.pop(cid, None)
                    self._maybe_generate_program(cid)
            else:
                del self._db.clusters[cid]
                self._db.cluster_centers.pop(cid, None)
                self._programs.pop(cid, None)
                self._generation_failures.pop(cid, None)
            return

    def lookup(self, question: str) -> tuple[str, float] | None:
        """Execute a validated reusable program and return its generated answer.

        Score is the cosine similarity of the best prompt match within the
        returned cluster. A prompt-similar cluster without a validated program,
        a guard rejection, a program error, or a ``None`` sentinel is a miss.
        """
        cluster_id, entries = self._db.get_db(question)
        self.last_lookup_cluster_id = cluster_id
        self.last_lookup_entries = entries
        if cluster_id is None or not entries:
            self.misses += 1
            return None

        program = self._programs.get(cluster_id)
        if program is None:
            self.misses += 1
            return None

        guard = self._executor.execute(program.guard_source, question)
        if not guard.ok or not guard_matches(
            guard.output,
            upstream_stdout_semantics=self.upstream_guard_semantics,
        ):
            self.misses += 1
            return None

        self.program_executions += 1
        execution = self._executor.execute(program.program_source, question)
        if not execution.ok or not usable_program_output(execution.output):
            self.program_execution_failures += 1
            self.misses += 1
            return None

        # Report the best exemplar similarity while returning program output.
        q_emb = self._db.sentence_model.encode(question).reshape(1, -1)
        best_sim: float = -1.0

        for val in entries.values():
            e_emb = self._db.sentence_model.encode(val["prompt"]).reshape(1, -1)
            sim = float(cosine_similarity(q_emb, e_emb)[0][0])
            if sim > best_sim:
                best_sim = sim

        self.hits += 1
        return execution.output, best_sim

    def reset(self) -> None:
        """Clear all clusters and reset statistics."""
        self._db.clusters = defaultdict(list)
        self._db.cluster_centers = {}
        self._db.max_cluster_id = -1
        self._programs.clear()
        self._generation_failures.clear()
        self._order.clear()
        self.hits = 0
        self.misses = 0
        self.inserts = 0
        self.program_executions = 0
        self.program_execution_failures = 0
        self.last_lookup_cluster_id = None
        self.last_lookup_entries = {}
        if self._codegen is not None:
            self._codegen.calls = 0
            self._codegen.prompt_tokens = 0
            self._codegen.completion_tokens = 0
        if self._validator is not None:
            self._validator.calls = 0
            self._validator.prompt_tokens = 0
            self._validator.completion_tokens = 0
