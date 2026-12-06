"""CPU-optimized Cross-Encoder Reranker and Layer-1 Refusal Gate."""

from __future__ import annotations

import math

from sentence_transformers import CrossEncoder

from src.config import Settings, get_settings
from src.models import RetrievedChunk


def score_to_confidence(rerank_score: float | None) -> float:
    """Convert raw MS-MARCO cross-encoder logit into a 0.0-1.0 confidence score."""
    if rerank_score is None:
        return 0.0
    # Sigmoid shifted slightly so score=0 -> ~0.5, score=4 -> ~0.98, score=-4 -> ~0.02
    clamped = max(-20.0, min(20.0, float(rerank_score)))
    return 1.0 / (1.0 + math.exp(-clamped))


class CrossEncoderReranker:
    """Reranks Top-N candidate chunks on CPU and enforces Layer-1 Refusal Gate."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._model: CrossEncoder | None = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            self._model = CrossEncoder(
                self.settings.reranker_model_name,
                device=self.settings.device,
            )

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        threshold: float | None = None,
        top_k: int | None = None,
    ) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """Score candidates and return (all_reranked, selected_passing_threshold)."""
        if not candidates:
            return [], []

        self._ensure_loaded()
        assert self._model is not None

        gate = self.settings.rerank_threshold if threshold is None else threshold
        k = self.settings.final_top_k if top_k is None else top_k

        pairs = [(query, item.chunk.text) for item in candidates]
        raw_scores = self._model.predict(pairs)

        reranked: list[RetrievedChunk] = []
        for item, score in zip(candidates, raw_scores):
            numeric_score = float(score)
            reranked.append(
                RetrievedChunk(
                    chunk=item.chunk,
                    dense_score=item.dense_score,
                    bm25_score=item.bm25_score,
                    rrf_score=item.rrf_score,
                    rerank_score=numeric_score,
                    passed_threshold=numeric_score >= gate,
                )
            )

        reranked.sort(
            key=lambda c: c.rerank_score if c.rerank_score is not None else -999.0,
            reverse=True,
        )
        selected = [c for c in reranked if c.passed_threshold][:k]
        return reranked, selected
