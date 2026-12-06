"""Tests for UI formatters and Gradio handler edge cases."""

from __future__ import annotations

from pathlib import Path

from src.config import REFUSAL_MESSAGE
from src.models import LatencyBreakdown, OnlineEvalResult, PipelineTrace, RetrievedChunk, RuleChunk
from ui.formatters import (
    format_chat_answer,
    format_eval_html,
    format_query_html,
    format_retrieval_html,
    format_retrieval_table,
    format_selected_snippets,
    load_benchmark_views,
)


def _sample_trace(is_refusal: bool = False) -> PipelineTrace:
    c1 = RuleChunk(
        chunk_id="fide_article_3_8",
        article_id="Article 3.8",
        parent_article="Article 3",
        section_title="Article 3: The Moves of the Pieces",
        source_doc="fide_laws_of_chess_2023.html",
        page_number=1,
        text="[Article 3 | Article 3.8]\n3.8.2 Castling is prevented if king is in check.",
        raw_text="3.8.2 Castling is prevented if king is in check.",
    )
    c2 = RuleChunk(
        chunk_id="fide_article_3_7",
        article_id="Article 3.7",
        parent_article="Article 3",
        section_title="Article 3: The Moves of the Pieces",
        source_doc="fide_laws_of_chess_2023.html",
        page_number=1,
        text="[Article 3 | Article 3.7]\n3.7 The pawn moves forward.",
        raw_text="3.7 The pawn moves forward.",
    )
    ret1 = RetrievedChunk(
        chunk=c1,
        dense_score=0.81,
        bm25_score=6.2,
        rrf_score=0.032,
        rerank_score=-5.2 if is_refusal else 3.4,
        passed_threshold=not is_refusal,
    )
    ret2 = RetrievedChunk(
        chunk=c2,
        dense_score=0.70,
        bm25_score=0.0,
        rrf_score=0.015,
        rerank_score=-6.0 if is_refusal else 1.2,
        passed_threshold=not is_refusal,
    )
    return PipelineTrace(
        original_query="Khi vua bị chiếu có nhập thành được không?",
        translated_query="castling king in check",
        matched_glossary_terms=["vua -> king", "nhập thành -> castling"],
        model_used="refusal-gate-layer1 (local)" if is_refusal else "baidu/ernie-5.5-flash-preview:free",
        retrieved_chunks=[ret1, ret2],
        selected_chunks=[] if is_refusal else [ret1, ret2],
        answer=REFUSAL_MESSAGE if is_refusal else "Không được nhập thành khi vua đang bị chiếu [Article 3.8].",
        evaluation=OnlineEvalResult(
            retrieval_confidence=0.01 if is_refusal else 0.96,
            citation_verified=True,
            cited_articles=[] if is_refusal else ["Article 3.8"],
            valid_citations=[] if is_refusal else ["Article 3.8"],
            invalid_citations=[],
            groundedness_score=1.0 if is_refusal else 0.98,
            groundedness_method="refusal_gate" if is_refusal else "heuristic",
            groundedness_note="Hợp lệ: 1/1 nguồn trích dẫn khớp ngữ cảnh truy xuất.",
            is_refusal=is_refusal,
            refusal_layer="layer1_retrieval_gate" if is_refusal else "none",
        ),
        latency=LatencyBreakdown(
            query_translate_ms=120.0,
            retrieve_ms=45.0,
            rerank_ms=180.0,
            generate_ms=0.0 if is_refusal else 800.0,
            eval_ms=2.0,
        ),
    )


def test_formatters_grounded_answer_shows_only_cited_sources() -> None:
    trace = _sample_trace(is_refusal=False)
    chat_md = format_chat_answer(trace)
    assert "[Article 3.8]" in chat_md
    assert "Nguồn trích xuất" in chat_md
    # Uncited chunk Article 3.7 should NOT clutter the chat bubble
    assert "Article 3.7" not in chat_md

    query_html = format_query_html(trace)
    assert "castling king in check" in query_html

    ret_html = format_retrieval_html(trace)
    assert "Article 3.8" in ret_html
    assert "Đã chọn" in ret_html

    df = format_retrieval_table(trace)
    assert len(df) == 2
    assert df.iloc[0]["Trạng thái"] == "Đã chọn"

    snippets = format_selected_snippets(trace)
    assert "Castling is prevented" in snippets

    eval_html = format_eval_html(trace)
    assert "Hợp lệ" in eval_html
    assert "96%" in eval_html


def test_formatters_refusal_keeps_exact_message() -> None:
    trace = _sample_trace(is_refusal=True)
    chat_md = format_chat_answer(trace)
    assert chat_md == REFUSAL_MESSAGE

    eval_html = format_eval_html(trace)
    assert "Từ chối" in eval_html


def test_load_benchmark_views_handles_missing_file(tmp_path: Path) -> None:
    summary, ablation_df, detail_df = load_benchmark_views(tmp_path / "missing.json")
    assert "run_benchmark.py" in summary
    assert ablation_df.empty
    assert detail_df.empty
