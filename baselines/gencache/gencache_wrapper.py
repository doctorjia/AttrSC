"""GenCache semantic cache wrapper for AttrSC experiments.

Faithful re-implementation of GenCache's ClusterDatabase from:
  https://github.com/sarthak-chakraborty/GenCache (NeurIPS 2025)

Key differences from original:
  - In-memory operation (no file I/O during experiments)
  - Uses logging instead of print statements
  - Fixed get_db indexing bug (cluster IDs vs. array positions)
  - Clean class-based interface without pydantic BaseModel

Algorithm: Dual-threshold cluster matching.
  On insert: encode prompt+output, find cluster satisfying both thresholds
    (prompt_sim > 0.8 AND output_sim > 0.75). Create new cluster if none matches.
  On lookup: encode query, find cluster by prompt similarity only, return
    best-matching answer from that cluster.

Reference:
  Chakraborty et al., "GenCache: Leveraging the Generative Nature of LLMs
  for Predictive Semantic Caching", NeurIPS 2025.
  https://github.com/sarthak-chakraborty/GenCache
"""
from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

log = logging.getLogger(__name__)


class ClusterDatabase:
    """Cluster-based semantic database (GenCache core component).

    Each cluster stores a set of semantically similar (prompt, answer) pairs
    and maintains a cluster centroid (mean of prompt embeddings, mean of output
    embeddings). Lookup matches by both prompt and output similarity thresholds.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        prompt_similarity_value: float = 0.8,
        output_similarity_value: float = 0.75,
    ) -> None:
        self.sentence_model = SentenceTransformer(model_name, device="cpu")
        self.prompt_similarity_value = prompt_similarity_value
        self.output_similarity_value = output_similarity_value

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
        if output is None:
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
    """GenCache semantic cache for the AttrSC experiment framework.

    Wraps ClusterDatabase with the same insert/lookup/reset/size interface
    as GPTCacheWrapper, enabling drop-in substitution in experiment runners.

    Args:
        capacity:    Max number of entries. Eviction removes the oldest inserted
                     prompt from its cluster and recomputes that cluster centroid.
        model_name:  SentenceTransformer model. Defaults to the same model used
                     in the original GenCache paper.
        prompt_sim:  Prompt cosine threshold (default 0.8 per paper).
        output_sim:  Output cosine threshold (default 0.75 per paper).
    """

    def __init__(
        self,
        capacity: int = 500,
        model_name: str = "all-MiniLM-L6-v2",
        prompt_sim: float = 0.8,
        output_sim: float = 0.75,
    ) -> None:
        self.capacity = capacity
        self._db = ClusterDatabase(
            model_name=model_name,
            prompt_similarity_value=prompt_sim,
            output_similarity_value=output_sim,
        )
        self._order: list[Any] = []
        self.hits = 0
        self.misses = 0
        self.inserts = 0

    @property
    def size(self) -> int:
        return self._db.n_entries

    def insert(self, question: str, answer: str) -> None:
        """Insert a question→answer pair into the cluster database."""
        status, _ = self._db.set_db(question, {"prompt": question, "output": answer})
        if status:
            self._order.append(question)
            self._evict_to_capacity()
        self.inserts += 1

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
            else:
                del self._db.clusters[cid]
                self._db.cluster_centers.pop(cid, None)
            return

    def lookup(self, question: str) -> tuple[str, float] | None:
        """Return (answer, score) if a cluster matches, else None.

        Score is the cosine similarity of the best prompt match within the
        returned cluster. Returns None on miss (no cluster above threshold).
        """
        cluster_id, entries = self._db.get_db(question)
        if cluster_id is None or not entries:
            self.misses += 1
            return None

        # Find the best matching entry within the cluster by prompt similarity
        q_emb = self._db.sentence_model.encode(question).reshape(1, -1)
        best_ans: str | None = None
        best_sim: float = -1.0

        for val in entries.values():
            e_emb = self._db.sentence_model.encode(val["prompt"]).reshape(1, -1)
            sim = float(cosine_similarity(q_emb, e_emb)[0][0])
            if sim > best_sim:
                best_sim = sim
                best_ans = val["output"]

        if best_ans is None:
            self.misses += 1
            return None

        self.hits += 1
        return best_ans, best_sim

    def reset(self) -> None:
        """Clear all clusters and reset statistics."""
        self._db.clusters = defaultdict(list)
        self._db.cluster_centers = {}
        self._db.max_cluster_id = -1
        self._order.clear()
        self.hits = 0
        self.misses = 0
        self.inserts = 0
