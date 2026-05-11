"""Global configuration & default hyper-parameters for AttrHC."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_STORE_DIR = PROJECT_ROOT / "cache_store"


VALID_DATASETS = (
    "crag",
    "popqa",
    "hotpotqa",
    "timeqa",
    "loong",
)


@dataclass
class EncoderConfig:
    text_model: str = "BAAI/bge-base-en-v1.5"
    text_dim: int = 768
    device: str = "auto"  # "cuda" / "cpu" / "auto"
    batch_size: int = 64
    max_length: int = 256
    normalize: bool = True
    # API mode: "local" (sentence-transformers) or "openai" (OpenAI-compatible API)
    encoder_type: str = "local"
    # For OpenAI-compatible embedding API
    embedding_api_key_env: str = "OPENAI_API_KEY"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"


@dataclass
class DecomposerConfig:
    m_min: int = 1
    m_max: int = 6
    confidence_threshold: float = 0.5
    icl_pool_size: int = 64
    icl_shots: int = 2
    cov_lambda: float = 0.7  # λ_cov in coverage predicate


@dataclass
class CacheConfig:
    max_capacity: int = 1000
    similarity_threshold: float = 0.8
    decay_lambda: float = 1e-4  # per-second exponential decay for r(C)
    ewma_beta: float = 0.3  # confidence update rate
    skyline_dims: tuple = ("r", "c", "b", "e")
    hv_reference: tuple = (0.0, 0.0, 0.0, 0.0)


@dataclass
class RetrievalConfig:
    top_k: int = 5
    plan_max: int = 16
    rerank_alpha: float = 0.6  # text-similarity weight in hybrid score


@dataclass
class EvaluatorConfig:
    enable: bool = True
    judge_threshold: float = 0.7
    max_retry: int = 1
    retry_gamma: float = 1.5
    write_back_threshold: float = 0.3  # Lowered from 0.6 to increase cache utilization


@dataclass
class LLMConfig:
    backend: str = "qwen_local"  # "qwen_local" | "openai_compat" | "anthropic_compat" | "minimax"
    model_id: str = "Qwen/Qwen2.5-7B-Instruct"
    base_url: str | None = None  # used by openai_compat / anthropic_compat
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.1
    max_new_tokens: int = 512


@dataclass
class AttrHCConfig:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    decomposer: DecomposerConfig = field(default_factory=DecomposerConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    evaluator: EvaluatorConfig = field(default_factory=EvaluatorConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    seed: int = 42


def default_config() -> AttrHCConfig:
    return AttrHCConfig()
