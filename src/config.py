"""Central configuration for ChessRuleRAG (CPU-optimized retrieval + Gemini API)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

REFUSAL_MESSAGE = "tui không biết thông tin này nó không có trong tài liệu"

FIDE_HANDBOOK_URL = "https://handbook.fide.com/chapter/E012023"

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
)


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment with sensible defaults."""

    # Paths
    project_root: Path = PROJECT_ROOT
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    eval_data_dir: Path = PROJECT_ROOT / "data" / "eval"
    eval_results_dir: Path = PROJECT_ROOT / "data" / "eval" / "results"
    vectorstore_dir: Path = PROJECT_ROOT / "vectorstore"

    # Gemini API (OpenAI-compatible endpoint; also supports custom LLM_BASE_URL)
    gemini_api_key: str = field(
        default_factory=lambda: (
            os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        ).strip()
    )
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("LLM_BASE_URL", GEMINI_OPENAI_BASE_URL).strip()
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", DEFAULT_FALLBACK_MODELS[0]).strip()
    )
    fallback_models: tuple[str, ...] = DEFAULT_FALLBACK_MODELS
    llm_timeout_seconds: float = 25.0
    llm_max_retries: int = 1

    # Local CPU Retrieval Models (~210MB total)
    device: str = "cpu"
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chroma_collection_name: str = "fide_laws_of_chess_2023"

    # Retrieval & Refusal Gate Hyperparameters
    dense_top_k: int = 12
    bm25_top_k: int = 12
    rrf_k: int = 60
    rerank_candidates: int = 12  # Balanced recall & fast CPU reranking
    final_top_k: int = 5
    # Logit threshold for ms-marco-MiniLM-L-6-v2 (calibrated on Golden Dataset)
    rerank_threshold: float = -1.5

    # Refusal string (exact required output)
    refusal_message: str = REFUSAL_MESSAGE

    # Online Evaluation
    enable_online_llm_judge: bool = field(
        default_factory=lambda: os.getenv("ENABLE_ONLINE_LLM_JUDGE", "false").lower()
        in {"1", "true", "yes"}
    )

    @property
    def chunks_file(self) -> Path:
        return self.processed_data_dir / "fide_chunks.json"

    @property
    def golden_dataset_file(self) -> Path:
        return self.eval_data_dir / "golden_dataset.jsonl"

    @property
    def benchmark_results_file(self) -> Path:
        return self.eval_results_dir / "latest_benchmark.json"

    def ordered_models(self) -> list[str]:
        """Return primary model followed by deduplicated fallbacks."""
        models = [self.gemini_model]
        for model in self.fallback_models:
            if model not in models:
                models.append(model)
        return models


def get_settings() -> Settings:
    """Create a fresh Settings instance reflecting current environment."""
    return Settings()
