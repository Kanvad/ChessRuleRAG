"""Shared data models for chunks, retrieval traces, and evaluation results."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RuleChunk:
    """A structure-aware chunk corresponding to a FIDE Law Article or Sub-article."""

    chunk_id: str
    article_id: str
    parent_article: str
    section_title: str
    source_doc: str
    page_number: int
    text: str
    raw_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RuleChunk:
        return cls(**data)


@dataclass
class RetrievedChunk:
    """A retrieved chunk annotated with scores from each retrieval stage."""

    chunk: RuleChunk
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None
    passed_threshold: bool = False


@dataclass
class LatencyBreakdown:
    """Execution time (in milliseconds) for each pipeline stage."""

    query_translate_ms: float = 0.0
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    generate_ms: float = 0.0
    eval_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (
            self.query_translate_ms
            + self.retrieve_ms
            + self.rerank_ms
            + self.generate_ms
            + self.eval_ms
        )


@dataclass
class OnlineEvalResult:
    """Per-query online evaluation metrics displayed in the UI."""

    retrieval_confidence: float  # 0.0 - 1.0 (sigmoid of max rerank score)
    citation_verified: bool
    cited_articles: list[str] = field(default_factory=list)
    valid_citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    groundedness_score: float | None = None  # 0.0 - 1.0
    groundedness_method: str = "heuristic"  # "heuristic" | "llm_judge" | "refusal_gate"
    groundedness_note: str = ""
    is_refusal: bool = False
    refusal_layer: str = "none"  # "none" | "layer1_retrieval_gate" | "layer2_llm_guardrail"


@dataclass
class PipelineTrace:
    """Complete observable trace of a single RAG Q&A turn."""

    original_query: str
    translated_query: str
    expanded_terms: str = ""
    matched_glossary_terms: list[str] = field(default_factory=list)
    model_used: str = ""
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    selected_chunks: list[RetrievedChunk] = field(default_factory=list)
    answer: str = ""
    evaluation: OnlineEvalResult | None = None
    latency: LatencyBreakdown = field(default_factory=LatencyBreakdown)
    error: str | None = None
