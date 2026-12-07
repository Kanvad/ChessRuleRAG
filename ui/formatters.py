"""Clean HTML and Markdown formatters for the minimalist ChessRuleRAG UI."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.models import PipelineTrace, RetrievedChunk


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _match_cited_chunks(trace: PipelineTrace) -> list[RetrievedChunk]:
    """Return only the selected chunks that were actually cited in the answer."""
    ev = trace.evaluation
    if not trace.selected_chunks:
        return []
    if not ev or not ev.valid_citations:
        return trace.selected_chunks[:2]

    matched: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    for cite in ev.valid_citations:
        cite_lower = cite.lower()
        code_m = re.search(r"\b((?:\d+|[A-D]|I{1,3})(?:\.\d+)+)\b", cite, re.IGNORECASE)
        code = code_m.group(1).lower() if code_m else ""

        for item in trace.selected_chunks:
            cid = item.chunk.chunk_id
            if cid in seen_ids:
                continue
            art_lower = item.chunk.article_id.lower()
            art_code_m = re.search(r"\b((?:\d+|[A-D]|I{1,3})(?:\.\d+)+)\b", art_lower, re.IGNORECASE)
            is_subclause = bool(
                code and art_code_m and code.startswith(art_code_m.group(1).lower() + ".")
            )
            if (
                cite_lower == art_lower
                or cite_lower == item.chunk.parent_article.lower()
                or is_subclause
            ):
                seen_ids.add(cid)
                matched.append(item)
                break

    return matched or trace.selected_chunks[:2]


def format_chat_answer(trace: PipelineTrace) -> str:
    """Format assistant response with only the cited & verified source(s)."""
    if trace.error:
        return trace.answer
    if trace.evaluation and trace.evaluation.is_refusal:
        return trace.answer
    if not trace.selected_chunks:
        return trace.answer

    cited_chunks = _match_cited_chunks(trace)
    source_parts = [f"`{c.chunk.article_id}` ({c.chunk.section_title})" for c in cited_chunks]
    return f"{trace.answer}\n\n**Nguồn trích xuất:** " + " · ".join(source_parts)


def format_query_html(trace: PipelineTrace | None) -> str:
    """Render compact card showing VI -> EN query processing."""
    if trace is None or not trace.original_query:
        return (
            '<div class="cr-card cr-empty">'
            "Nhập câu hỏi về luật cờ vua để xem quá trình truy xuất."
            "</div>"
        )

    expanded_html = ""
    if trace.expanded_terms:
        expanded_html = (
            '<div class="cr-q-row">'
            '<span class="cr-lang cr-lang-exp">Mở rộng</span>'
            f'<code class="cr-q-code">{_esc(trace.expanded_terms)}</code>'
            "</div>"
        )

    glossary_html = ""
    if trace.matched_glossary_terms:
        pills = "".join(
            f'<span class="cr-tag">{_esc(term)}</span>'
            for term in trace.matched_glossary_terms[:5]
        )
        glossary_html = f'<div class="cr-tags">{pills}</div>'

    return (
        '<div class="cr-card">'
        '<div class="cr-card-title">1. Xử lý truy vấn</div>'
        '<div class="cr-q-row">'
        '<span class="cr-lang">VI</span>'
        f'<span class="cr-q-text">{_esc(trace.original_query)}</span>'
        "</div>"
        '<div class="cr-q-row">'
        '<span class="cr-lang cr-lang-en">EN</span>'
        f'<code class="cr-q-code">{_esc(trace.translated_query)}</code>'
        "</div>"
        f"{expanded_html}"
        f"{glossary_html}"
        "</div>"
    )


def format_retrieval_html(trace: PipelineTrace | None) -> str:
    """Render clean HTML table of retrieved chunks with clear selection status badges."""
    if trace is None or not trace.retrieved_chunks:
        return (
            '<div class="cr-card cr-empty">'
            "Chưa có kết quả truy xuất."
            "</div>"
        )

    selected_ids = {c.chunk.chunk_id for c in trace.selected_chunks}
    rows_html: list[str] = []

    for item in trace.retrieved_chunks[:5]:
        c = item.chunk
        rerank_str = f"{item.rerank_score:.2f}" if item.rerank_score is not None else "—"
        if c.chunk_id in selected_ids:
            badge = '<span class="cr-badge cr-badge-ok">Đã chọn</span>'
        elif item.passed_threshold:
            badge = '<span class="cr-badge cr-badge-sub">Dự bị</span>'
        else:
            badge = '<span class="cr-badge cr-badge-fail">Loại</span>'

        rows_html.append(
            "<tr>"
            f'<td class="cr-art">{_esc(c.article_id)}</td>'
            f'<td class="cr-num">{item.dense_score:.3f}</td>'
            f'<td class="cr-num">{item.bm25_score:.1f}</td>'
            f'<td class="cr-num cr-strong">{rerank_str}</td>'
            f'<td class="cr-status">{badge}</td>'
            "</tr>"
        )

    return (
        '<div class="cr-card">'
        '<div class="cr-card-title">2. Truy xuất &amp; Xếp hạng (Hybrid + Reranker)</div>'
        '<table class="cr-table">'
        "<thead><tr>"
        "<th>Điều luật</th>"
        '<th class="cr-num">Vector</th>'
        '<th class="cr-num">BM25</th>'
        '<th class="cr-num">Rerank</th>'
        '<th class="cr-status">Trạng thái</th>'
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
        "</div>"
    )


def format_selected_snippets(trace: PipelineTrace | None) -> str:
    """Render English FIDE excerpts passed into the prompt."""
    if trace is None or not trace.selected_chunks:
        return "_Không có đoạn luật nào vượt ngưỡng độ tin cậy._"

    blocks = []
    for idx, item in enumerate(trace.selected_chunks, start=1):
        c = item.chunk
        score = f"{item.rerank_score:.2f}" if item.rerank_score is not None else "—"
        excerpt = c.raw_text if len(c.raw_text) <= 600 else c.raw_text[:600].rstrip() + "..."
        blocks.append(f"**{idx}. {c.article_id}** _(Rerank: {score})_\n> {excerpt}")
    return "\n\n".join(blocks)


def format_eval_html(trace: PipelineTrace | None) -> str:
    """Render clean 3-metric KPI evaluation card with concise latency footer."""
    if trace is None:
        return (
            '<div class="cr-card cr-empty">'
            "Chưa có dữ liệu đánh giá."
            "</div>"
        )

    if trace.error:
        return (
            '<div class="cr-card cr-error">'
            '<div class="cr-card-title">3. Đánh giá câu trả lời</div>'
            f"<div>Lỗi gọi API: {_esc(trace.error)}</div>"
            "</div>"
        )

    ev = trace.evaluation
    lat = trace.latency
    if ev is None:
        return '<div class="cr-card cr-empty">Chưa có dữ liệu đánh giá.</div>'

    conf_pct = f"{ev.retrieval_confidence * 100:.0f}%"
    ground_pct = (
        f"{ev.groundedness_score * 100:.0f}%"
        if ev.groundedness_score is not None
        else "—"
    )

    if ev.is_refusal:
        cite_val = "Từ chối"
        cite_cls = "cr-kpi-ok"
    elif ev.citation_verified:
        cite_val = f"Hợp lệ ({len(ev.valid_citations)})"
        cite_cls = "cr-kpi-ok"
    elif ev.invalid_citations:
        cite_val = "Cảnh báo"
        cite_cls = "cr-kpi-warn"
    else:
        cite_val = "Thiếu nguồn"
        cite_cls = "cr-kpi-warn"

    total_sec = f"{lat.total_ms / 1000:.2f}s" if lat.total_ms >= 1000 else f"{lat.total_ms:.0f}ms"
    step_detail = (
        f"Dịch {lat.query_translate_ms:.0f}ms · "
        f"Truy xuất {lat.retrieve_ms:.0f}ms · "
        f"Rerank {lat.rerank_ms:.0f}ms · "
        f"LLM {lat.generate_ms:.0f}ms"
    )

    return (
        '<div class="cr-card">'
        '<div class="cr-card-title">3. Đánh giá câu trả lời</div>'
        '<div class="cr-kpi-grid">'
        '<div class="cr-kpi">'
        '<div class="cr-kpi-label">Độ tin cậy</div>'
        f'<div class="cr-kpi-val">{conf_pct}</div>'
        "</div>"
        '<div class="cr-kpi">'
        '<div class="cr-kpi-label">Trích dẫn</div>'
        f'<div class="cr-kpi-val {cite_cls}">{_esc(cite_val)}</div>'
        "</div>"
        '<div class="cr-kpi">'
        '<div class="cr-kpi-label">Bám sát nguồn</div>'
        f'<div class="cr-kpi-val">{ground_pct}</div>'
        "</div>"
        "</div>"
        f'<div class="cr-eval-note">{_esc(ev.groundedness_note)}</div>'
        '<div class="cr-meta">'
        f"<span>Model: <code>{_esc(trace.model_used or 'N/A')}</code></span>"
        f"<span>Tổng: <strong>{total_sec}</strong> ({step_detail})</span>"
        "</div>"
        "</div>"
    )


# Backward-compatible helpers used by tests
def format_query_summary(trace: PipelineTrace) -> str:
    return format_query_html(trace)


def format_retrieval_table(trace: PipelineTrace) -> pd.DataFrame:
    columns = ["Điều luật", "Vector", "BM25", "Rerank", "Trạng thái"]
    if not trace.retrieved_chunks:
        return pd.DataFrame(columns=columns)
    selected_ids = {c.chunk.chunk_id for c in trace.selected_chunks}
    rows = []
    for item in trace.retrieved_chunks[:8]:
        rerank_str = f"{item.rerank_score:.2f}" if item.rerank_score is not None else "-"
        if item.chunk.chunk_id in selected_ids:
            status = "Đã chọn"
        elif item.passed_threshold:
            status = "Dự bị"
        else:
            status = "Loại"
        rows.append(
            {
                "Điều luật": item.chunk.article_id,
                "Vector": round(item.dense_score, 3),
                "BM25": round(item.bm25_score, 2),
                "Rerank": rerank_str,
                "Trạng thái": status,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def format_eval_summary(trace: PipelineTrace) -> str:
    return format_eval_html(trace)


def load_benchmark_views(
    results_path: Path,
) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Load offline benchmark JSON and format clean HTML summary + DataFrames."""
    ablation_cols = [
        "Cấu hình",
        "Hit@5",
        "MRR@5",
        "Recall@5",
        "Refusal F1",
        "False Refusal",
        "Avg (ms)",
    ]
    detail_cols = [
        "ID",
        "Nhóm",
        "Câu hỏi",
        "Kỳ vọng",
        "Top-3 truy xuất",
        "Rerank",
        "Kết quả",
    ]

    if not results_path.exists():
        msg = (
            '<div class="cr-card cr-empty">'
            "Chưa có kết quả benchmark. Chạy <code>python scripts/run_benchmark.py</code> để tạo báo cáo."
            "</div>"
        )
        return msg, pd.DataFrame(columns=ablation_cols), pd.DataFrame(columns=detail_cols)

    data: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8"))
    dist = data.get("score_distribution", {})
    full_row = data.get("ablation", [{}])[-1]

    summary_html = (
        '<div class="cr-card">'
        '<div class="cr-kpi-grid cr-kpi-grid-4">'
        '<div class="cr-kpi">'
        '<div class="cr-kpi-label">Golden Dataset</div>'
        f'<div class="cr-kpi-val">{data.get("dataset_size", 0)} câu</div>'
        f'<div class="cr-kpi-sub">{data.get("in_domain_count", 0)} luật · {data.get("out_of_domain_count", 0)} ngoài lề</div>'
        "</div>"
        '<div class="cr-kpi">'
        '<div class="cr-kpi-label">Hit Rate@5</div>'
        f'<div class="cr-kpi-val cr-kpi-ok">{full_row.get("hit_rate_at_5", 0) * 100:.1f}%</div>'
        f'<div class="cr-kpi-sub">MRR@5: {full_row.get("mrr_at_5", 0):.3f}</div>'
        "</div>"
        '<div class="cr-kpi">'
        '<div class="cr-kpi-label">Refusal F1</div>'
        f'<div class="cr-kpi-val cr-kpi-ok">{full_row.get("refusal_f1", 0) * 100:.1f}%</div>'
        f'<div class="cr-kpi-sub">Từ chối nhầm: {full_row.get("false_refusal_rate", 0) * 100:.1f}%</div>'
        "</div>"
        '<div class="cr-kpi">'
        '<div class="cr-kpi-label">Ngưỡng Rerank</div>'
        f'<div class="cr-kpi-val">{data.get("rerank_threshold_used")}</div>'
        f'<div class="cr-kpi-sub">Luật min {dist.get("answerable_min")} · Bẫy max {dist.get("unanswerable_max")}</div>'
        "</div>"
        "</div>"
        "</div>"
    )

    ablation_rows = [
        {
            "Cấu hình": r["config"],
            "Hit@5": f"{r['hit_rate_at_5'] * 100:.1f}%",
            "MRR@5": f"{r['mrr_at_5']:.3f}",
            "Recall@5": f"{r['recall_at_5'] * 100:.1f}%",
            "Refusal F1": f"{r['refusal_f1'] * 100:.1f}%",
            "False Refusal": f"{r['false_refusal_rate'] * 100:.1f}%",
            "Avg (ms)": f"{r['avg_retrieval_ms']:.0f}",
        }
        for r in data.get("ablation", [])
    ]

    detail_rows = [
        {
            "ID": c["id"],
            "Nhóm": c["category"],
            "Câu hỏi": c["question"],
            "Kỳ vọng": c["expected_articles"],
            "Top-3 truy xuất": c["top3_retrieved"],
            "Rerank": c["max_rerank_score"],
            "Kết quả": c["status"],
        }
        for c in data.get("detailed_cases", [])
    ]

    return (
        summary_html,
        pd.DataFrame(ablation_rows, columns=ablation_cols),
        pd.DataFrame(detail_rows, columns=detail_cols),
    )
