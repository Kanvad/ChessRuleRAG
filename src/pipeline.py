"""End-to-end ChessRuleRAG pipeline returning full observable traces."""

from __future__ import annotations

import time

from src.config import Settings, get_settings
from src.evaluation.online_eval import OnlineEvaluator
from src.generation.generator import GroundedGenerator
from src.generation.llm_client import GeminiClient
from src.models import LatencyBreakdown, PipelineTrace
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.query_processor import QueryProcessor
from src.retrieval.reranker import CrossEncoderReranker


class ChessRAGPipeline:
    """Orchestrates Cross-lingual Query -> Hybrid Retrieval -> Rerank Gate -> Grounded Answer -> Eval."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm_client = GeminiClient(self.settings)
        self.query_processor = QueryProcessor(self.llm_client)
        self.retriever = HybridRetriever(self.settings)
        self.reranker = CrossEncoderReranker(self.settings)
        self.generator = GroundedGenerator(self.llm_client)
        self.evaluator = OnlineEvaluator(
            llm_client=self.llm_client,
            enable_llm_judge=self.settings.enable_online_llm_judge,
        )

    def warmup(self) -> None:
        """Pre-load local CPU embedding and reranker models so the first query is fast."""
        self.retriever._ensure_loaded()
        self.reranker._ensure_loaded()

    def retrieve_only(
        self,
        question: str,
        translation_mode: str = "llm",
        use_bm25: bool = True,
        use_reranker: bool = True,
        threshold: float | None = None,
    ) -> PipelineTrace:
        """Run retrieval stages only (useful for fast offline retrieval ablation benchmarks)."""
        latency = LatencyBreakdown()

        # 1. Cross-lingual query processing (+ controlled FIDE query expansion)
        t0 = time.perf_counter()
        qp = self.query_processor.process(question, mode=translation_mode)
        latency.query_translate_ms = (time.perf_counter() - t0) * 1000.0

        search_query = qp.search_query

        # 2. Hybrid Retrieval (Dense + BM25 + RRF)
        # When controlled expansion terms exist, fuse candidates from BOTH the faithful query
        # and the expanded query so primary articles (e.g. Article 3.8) are never crowded out.
        t1 = time.perf_counter()
        candidates = self.retriever.retrieve(
            query=qp.translated_query,
            use_bm25=use_bm25,
            top_k=self.settings.rerank_candidates,
        )
        if qp.expanded_terms:
            exp_candidates = self.retriever.retrieve(
                query=qp.search_query,
                use_bm25=use_bm25,
                top_k=self.settings.rerank_candidates,
            )
            merged_by_id = {c.chunk.chunk_id: c for c in candidates}
            for ec in exp_candidates:
                cid = ec.chunk.chunk_id
                if cid not in merged_by_id:
                    merged_by_id[cid] = ec
                else:
                    existing = merged_by_id[cid]
                    existing.dense_score = max(existing.dense_score, ec.dense_score)
                    existing.bm25_score = max(existing.bm25_score, ec.bm25_score)
                    existing.rrf_score = existing.rrf_score + 0.7 * ec.rrf_score
            candidates = sorted(
                merged_by_id.values(),
                key=lambda item: item.rrf_score,
                reverse=True,
            )[: self.settings.rerank_candidates]
        latency.retrieve_ms = (time.perf_counter() - t1) * 1000.0

        # 3. Cross-Encoder Reranking & Layer-1 Refusal Gate
        t2 = time.perf_counter()
        if use_reranker:
            reranked, selected = self.reranker.rerank(
                query=search_query,
                candidates=candidates,
                threshold=threshold,
                top_k=self.settings.final_top_k,
            )
        else:
            reranked = candidates
            selected = candidates[: self.settings.final_top_k]
            for item in selected:
                item.passed_threshold = True
        latency.rerank_ms = (time.perf_counter() - t2) * 1000.0

        return PipelineTrace(
            original_query=qp.original_query,
            translated_query=qp.translated_query,
            expanded_terms=qp.expanded_terms,
            matched_glossary_terms=qp.matched_glossary_terms,
            retrieved_chunks=reranked,
            selected_chunks=selected,
            latency=latency,
        )

    def ask(self, question: str) -> PipelineTrace:
        """Execute the full RAG pipeline for a user question and return a complete trace."""
        cleaned = question.strip()
        if not cleaned:
            return PipelineTrace(
                original_query="",
                translated_query="",
                answer="Vui lòng nhập câu hỏi về luật cờ vua.",
            )

        trace = self.retrieve_only(
            question=cleaned,
            translation_mode="llm",
            use_bm25=True,
            use_reranker=True,
        )

        # Layer-1 Refusal Gate: no chunk passed reranker confidence threshold
        if not trace.selected_chunks:
            trace.answer = self.settings.refusal_message
            trace.model_used = "refusal-gate-layer1 (local)"
            t_eval = time.perf_counter()
            trace.evaluation = self.evaluator.evaluate(
                question=cleaned,
                answer=trace.answer,
                retrieved_chunks=trace.retrieved_chunks,
                selected_chunks=[],
                is_refusal=True,
                refusal_layer="layer1_retrieval_gate",
            )
            trace.latency.eval_ms = (time.perf_counter() - t_eval) * 1000.0
            return trace

        # Grounded Generation + Layer-2 Refusal Guardrail
        try:
            gen_result = self.generator.generate(
                cleaned,
                trace.selected_chunks,
                translated_query=trace.translated_query,
                expanded_terms=trace.expanded_terms,
            )
            trace.answer = gen_result.answer
            trace.model_used = gen_result.model_used
            trace.latency.generate_ms = gen_result.latency_ms
            is_refusal = gen_result.is_refusal
            refusal_layer = "layer2_llm_guardrail" if is_refusal else "none"
        except Exception as exc:
            trace.error = str(exc)
            trace.answer = (
                f"Không thể gọi Gemini API: {exc}\n\n"
                "Mẹo: Kiểm tra lại `GEMINI_API_KEY` trong file `.env` "
                "(lấy miễn phí tại https://aistudio.google.com/apikey)."
            )
            return trace

        # Online Evaluation
        t_eval = time.perf_counter()
        trace.evaluation = self.evaluator.evaluate(
            question=cleaned,
            answer=trace.answer,
            retrieved_chunks=trace.retrieved_chunks,
            selected_chunks=trace.selected_chunks,
            is_refusal=is_refusal,
            refusal_layer=refusal_layer,
        )
        trace.latency.eval_ms = (time.perf_counter() - t_eval) * 1000.0
        return trace
