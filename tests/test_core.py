"""Unit tests for ChessRuleRAG ingestion, query processing, citations, refusal, and metrics."""

from __future__ import annotations

from pathlib import Path

from src.config import GEMINI_OPENAI_BASE_URL, REFUSAL_MESSAGE, Settings
from src.evaluation.metrics import compute_refusal_metrics, hit_at_k, mrr_at_k, recall_at_k
from src.evaluation.online_eval import OnlineEvaluator
from src.generation.generator import extract_citations, normalize_refusal, verify_citations
from src.generation.llm_client import GeminiClient
from src.ingestion.chunker import build_rule_chunks
from src.ingestion.parser import load_source_blocks
from src.models import RetrievedChunk, RuleChunk
from src.retrieval.query_processor import QueryProcessResult, QueryProcessor, parse_translation_response


def _make_retrieved(article_id: str, raw_text: str, rerank_score: float = 2.5) -> RetrievedChunk:
    chunk = RuleChunk(
        chunk_id=f"test_{article_id.lower().replace(' ', '_')}",
        article_id=article_id,
        parent_article=article_id.split(".")[0],
        section_title=f"Section {article_id}",
        source_doc="fide_laws_of_chess_2023.html",
        page_number=1,
        text=f"[Section | {article_id}]\n{raw_text}",
        raw_text=raw_text,
    )
    return RetrievedChunk(
        chunk=chunk,
        dense_score=0.82,
        bm25_score=5.4,
        rrf_score=0.03,
        rerank_score=rerank_score,
        passed_threshold=rerank_score >= -1.5,
    )


def test_fide_ingestion_creates_key_articles() -> None:
    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    source_name, blocks = load_source_blocks(raw_dir)
    chunks = build_rule_chunks(source_name, blocks)

    assert len(chunks) >= 140
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "chunk_ids must be unique"

    article_ids = {c.article_id for c in chunks}
    for required in (
        "Article 3.7",
        "Article 3.8",
        "Article 5.1",
        "Article 5.2",
        "Article 7.5",
        "Article 9.2",
        "Article 9.3",
        "Appendix A.1",
        "Appendix B.1",
    ):
        assert required in article_ids, f"Missing expected chunk: {required}"


def test_query_processor_glossary_and_passthrough() -> None:
    qp = QueryProcessor(llm_client=None)

    res_vi = qp.process("Khi nào được bắt tốt qua đường và nhập thành?", mode="glossary")
    assert "en passant" in res_vi.translated_query.lower()
    assert "castling" in res_vi.translated_query.lower()
    assert len(res_vi.matched_glossary_terms) >= 2

    res_en = qp.process("What is the 50-move rule in chess?", mode="llm")
    assert res_en.translated_query == "What is the 50-move rule in chess?"

    res_ood = qp.process("Cách nấu phở bò Hà Nội?", mode="glossary")
    assert res_ood.matched_glossary_terms == []
    assert "castling" not in res_ood.translated_query.lower()

    # Near-domain trap containing "cờ vua" must NOT falsely match "vua -> king"
    res_trap = qp.process("Ai là nhà vô địch cờ vua thế giới năm 2024?", mode="glossary")
    assert "king" not in res_trap.translated_query.lower()
    assert res_trap.translated_query == "Ai là nhà vô địch cờ vua thế giới năm 2024?"

    # Must NOT hallucinate "initial position at the beginning of the game" for "bao nhiêu"
    res_after5 = qp.process("sau 5 nước đi thì bàn cờ còn bao nhiêu quân", mode="glossary")
    assert "initial position" not in res_after5.translated_query.lower()
    assert "beginning of the game" not in res_after5.translated_query.lower()


def test_refusal_normalization() -> None:
    ans, is_ref = normalize_refusal(REFUSAL_MESSAGE)
    assert is_ref and ans == REFUSAL_MESSAGE

    ans2, is_ref2 = normalize_refusal(f'"{REFUSAL_MESSAGE}."')
    assert is_ref2 and ans2 == REFUSAL_MESSAGE

    # Evasive "document doesn't provide... however..." ramble must normalize to exact refusal
    ans_evasive, is_ref_evasive = normalize_refusal(
        "Tài liệu không cung cấp số lượng cụ thể của con tốt. Tuy nhiên, nó mô tả luật di chuyển [Article 3.7]."
    )
    assert is_ref_evasive and ans_evasive == REFUSAL_MESSAGE

    # Trailing refusal after explanation preamble must also collapse strictly to REFUSAL_MESSAGE
    ans_trailing, is_ref_trailing = normalize_refusal(
        f"Tài liệu chỉ liệt kê số quân ban đầu [Article 2.2], không có thông tin sau 5 nước.\n\n{REFUSAL_MESSAGE}"
    )
    assert is_ref_trailing and ans_trailing == REFUSAL_MESSAGE

    ans3, is_ref3 = normalize_refusal("Vua không được nhập thành khi đang bị chiếu [Article 3.8.2].")
    assert not is_ref3 and "[Article 3.8.2]" in ans3


def test_citation_extraction_and_hierarchical_verification() -> None:
    answer = "Vua không thể nhập thành nếu đang bị chiếu [Article 3.8.2] hoặc [Article 99.9]."
    cited = extract_citations(answer)
    assert cited == ["Article 3.8.2", "Article 99.9"]

    chunk = _make_retrieved(
        "Article 3.8",
        "3.8.2 by castling. 3.8.2.2 Castling is prevented temporarily if king is in check.",
    )
    valid, invalid = verify_citations(cited, [chunk])
    assert valid == ["Article 3.8.2"]
    assert invalid == ["Article 99.9"]

    # Case-insensitive Appendix sub-clause check (Appendix A.5.2 inside Appendix A.5)
    app_chunk = _make_retrieved("Appendix A.5", "A.5.2 If the arbiter observes an illegal move...")
    valid_app, invalid_app = verify_citations(["Appendix A.5.2"], [app_chunk])
    assert valid_app == ["Appendix A.5.2"]
    assert invalid_app == []


def test_online_evaluator_refusal_and_grounded_answer() -> None:
    evaluator = OnlineEvaluator(llm_client=None, enable_llm_judge=False)

    # Layer-1 refusal
    ev_ref = evaluator.evaluate(
        question="Cách nấu phở?",
        answer=REFUSAL_MESSAGE,
        retrieved_chunks=[_make_retrieved("Article 1.1", "1.1 Chess...", rerank_score=-6.0)],
        selected_chunks=[],
        is_refusal=True,
        refusal_layer="layer1_retrieval_gate",
    )
    assert ev_ref.is_refusal is True
    assert ev_ref.groundedness_score == 1.0
    assert ev_ref.retrieval_confidence < 0.05

    # Grounded answer with valid citation
    chunk = _make_retrieved("Article 4.1", "4.1 Each move must be played with one hand only.", 4.2)
    ev_ok = evaluator.evaluate(
        question="Có được đi bằng hai tay không?",
        answer="Không, mỗi nước đi chỉ được thực hiện bằng một tay [Article 4.1].",
        retrieved_chunks=[chunk],
        selected_chunks=[chunk],
        is_refusal=False,
        refusal_layer="none",
    )
    assert ev_ok.citation_verified is True
    assert ev_ok.valid_citations == ["Article 4.1"]
    assert ev_ok.groundedness_score is not None and ev_ok.groundedness_score > 0.9


def test_offline_metrics() -> None:
    retrieved = ["Article 3.1", "Article 3.8", "Article 3.9"]
    assert hit_at_k(retrieved, ["Article 3.8"], k=5) == 1.0
    assert mrr_at_k(retrieved, ["Article 3.8"], k=5) == 0.5
    assert recall_at_k(retrieved, ["Article 3.8", "Article 3.9"], k=5) == 1.0

    ref = compute_refusal_metrics(
        y_true_refuse=[True, True, False, False],
        y_pred_refuse=[True, False, False, False],
    )
    assert ref.precision == 1.0
    assert ref.recall == 0.5
    assert ref.false_refusal_rate == 0.0


def test_gemini_settings_and_client_defaults() -> None:
    cfg = Settings(gemini_api_key="", gemini_model="gemini-2.5-flash")
    assert cfg.llm_base_url == GEMINI_OPENAI_BASE_URL
    assert cfg.ordered_models() == [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]
    client = GeminiClient(cfg)
    assert client.is_configured is False


def test_parse_translation_response_and_search_query() -> None:
    trans, exp = parse_translation_response(
        '```json\n{"translated_query": "King in check ignored", "expanded_terms": "illegal move penalty"}\n```'
    )
    assert trans == "King in check ignored"
    assert exp == "illegal move penalty"

    res = QueryProcessResult(
        original_query="test",
        translated_query=trans,
        expanded_terms=exp,
    )
    assert res.search_query == "King in check ignored illegal move penalty"

    # Out-of-domain empty expansion & plain text fallback
    trans2, exp2 = parse_translation_response(
        '{"translated_query": "What is Magnus Carlsen Elo?", "expanded_terms": ""}'
    )
    assert trans2 == "What is Magnus Carlsen Elo?"
    assert exp2 == ""

    trans3, exp3 = parse_translation_response("How does a knight move?")
    assert trans3 == "How does a knight move?"
    assert exp3 == ""


