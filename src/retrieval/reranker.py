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
        """Score candidates, enforce Layer-1 Refusal Gate on max score, and select Top-K.

        Layer-1 Refusal Gate checks whether the top rerank score clears `threshold`.
        Once a query is verified in-domain, Top-K selection blends cross-encoder confidence
        with original Hybrid (Dense+BM25) rank so multi-hop/terminology-gap chunks (e.g.,
        Article 3.8 using 'attacked' instead of 'check') are not dropped by a small CPU reranker.
        """
        if not candidates:
            return [], []

        self._ensure_loaded()
        assert self._model is not None

        gate = self.settings.rerank_threshold if threshold is None else threshold
        k = self.settings.final_top_k if top_k is None else top_k

        pairs = [(query, item.chunk.text) for item in candidates]
        raw_scores = self._model.predict(pairs)

        scored: list[tuple[RetrievedChunk, float]] = []
        max_score = -999.0
        for hybrid_rank, (item, score) in enumerate(zip(candidates, raw_scores), start=1):
            numeric_score = float(score)
            if numeric_score > max_score:
                max_score = numeric_score

            # Blend cross-encoder confidence (0..1) with Hybrid RRF rank bonus (0..1)
            rerank_conf = score_to_confidence(numeric_score)
            hybrid_bonus = 1.0 / (1.0 + 0.35 * (hybrid_rank - 1))
            blended = 0.68 * rerank_conf + 0.32 * hybrid_bonus

            scored.append(
                (
                    RetrievedChunk(
                        chunk=item.chunk,
                        dense_score=item.dense_score,
                        bm25_score=item.bm25_score,
                        rrf_score=item.rrf_score,
                        rerank_score=numeric_score,
                        passed_threshold=numeric_score >= gate,
                    ),
                    blended,
                )
            )

        # Layer-1 Refusal Gate: if even the best chunk falls below gate, refuse immediately
        if max_score < gate:
            reranked_only = [
                c for c, _ in sorted(
                    scored,
                    key=lambda pair: pair[0].rerank_score if pair[0].rerank_score is not None else -999.0,
                    reverse=True,
                )
            ]
            return reranked_only, []

        # Query is in-domain: rank by blended relevance while filtering extreme noise (< -6.5)
        scored.sort(key=lambda pair: pair[1], reverse=True)
        reranked = [c for c, _ in scored]

        selected: list[RetrievedChunk] = []
        seen_articles: set[str] = set()
        deferred: list[RetrievedChunk] = []
        for item in reranked:
            if item.rerank_score is not None and item.rerank_score < -6.5:
                continue
            art_key = item.chunk.article_id.lower()
            if art_key not in seen_articles:
                seen_articles.add(art_key)
                selected.append(item)
            else:
                deferred.append(item)
            if len(selected) >= k:
                break
        if len(selected) < k:
            selected.extend(deferred[: k - len(selected)])

        # Mark selected chunks as passed_threshold so UI badges accurately reflect selection
        selected_ids = {c.chunk.chunk_id for c in selected}
        for item in reranked:
            if item.chunk.chunk_id in selected_ids:
                item.passed_threshold = True

        return reranked, selected
