"""Clean, modern, minimalist 2-tab Gradio application for ChessRuleRAG."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import gradio as gr
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.pipeline import ChessRAGPipeline
from ui.formatters import (
    format_chat_answer,
    format_eval_html,
    format_query_html,
    format_retrieval_html,
    format_selected_snippets,
    load_benchmark_views,
)

SAMPLE_QUESTIONS = [
    ("Nhập thành khi bị chiếu?", "Khi vua đang bị chiếu có được nhập thành không?"),
    ("Bắt tốt qua đường?", "Luật bắt tốt qua đường được thực hiện khi nào?"),
    ("Phạt nước đi sai luật?", "Đi nước không hợp lệ lần 1 và lần 2 bị phạt thế nào?"),
    ("Elo Magnus Carlsen?", "Magnus Carlsen hiện tại có hệ số Elo là bao nhiêu?"),
]

CUSTOM_CSS = """
.gradio-container {
    max-width: 1320px !important;
    margin: 0 auto !important;
    padding: 6px 14px 8px 14px !important;
}
.cr-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    padding: 0 2px 6px 2px;
    border-bottom: 1px solid var(--border-color-primary);
    margin-bottom: 2px;
}
.cr-header h1 {
    font-size: 1.2rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    letter-spacing: -0.02em;
}
.cr-header p {
    font-size: 0.82rem !important;
    color: var(--body-text-color-subdued);
    margin: 0 !important;
}
.cr-chat-col, .cr-side-col {
    gap: 8px !important;
}
.cr-chatbot {
    height: calc(100vh - 245px) !important;
    min-height: 290px !important;
    max-height: 460px !important;
}
.cr-card {
    background: var(--block-background-fill);
    border: 1px solid var(--border-color-primary);
    border-radius: 10px;
    padding: 9px 12px;
    font-size: 0.84rem;
    line-height: 1.4;
}
.cr-empty {
    color: var(--body-text-color-subdued);
    font-style: italic;
}
.cr-error {
    border-color: rgba(239, 68, 68, 0.45);
}
.cr-card-title {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--body-text-color-subdued);
    margin-bottom: 5px;
}
.cr-q-row {
    display: flex;
    align-items: center;
    gap: 7px;
    margin-bottom: 4px;
}
.cr-lang {
    font-size: 0.68rem;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 5px;
    background: rgba(113, 113, 122, 0.22);
    color: var(--body-text-color);
    flex-shrink: 0;
}
.cr-lang-en {
    background: rgba(16, 185, 129, 0.18);
    color: #10b981;
}
.cr-lang-exp {
    background: rgba(56, 189, 248, 0.18);
    color: #38bdf8;
}
.cr-q-code {
    font-size: 0.8rem;
    padding: 1px 6px;
    border-radius: 5px;
    background: rgba(113, 113, 122, 0.14);
}
.cr-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-top: 4px;
}
.cr-tag {
    font-size: 0.7rem;
    padding: 1px 7px;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.12);
    color: #10b981;
}
.cr-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.8rem;
}
.cr-table th {
    text-align: left;
    font-weight: 600;
    font-size: 0.72rem;
    color: var(--body-text-color-subdued);
    padding: 4px 5px;
    border-bottom: 1px solid var(--border-color-primary);
}
.cr-table td {
    padding: 4px 5px;
    border-bottom: 1px solid rgba(113, 113, 122, 0.14);
}
.cr-table tr:last-child td {
    border-bottom: none;
}
.cr-art {
    font-weight: 500;
}
.cr-num {
    text-align: right !important;
    font-variant-numeric: tabular-nums;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.cr-strong {
    font-weight: 600;
}
.cr-status {
    text-align: right !important;
}
.cr-badge {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 600;
    padding: 1px 7px;
    border-radius: 999px;
}
.cr-badge-ok {
    background: rgba(16, 185, 129, 0.16);
    color: #10b981;
}
.cr-badge-sub {
    background: rgba(113, 113, 122, 0.2);
    color: var(--body-text-color-subdued);
}
.cr-badge-fail {
    background: rgba(239, 68, 68, 0.15);
    color: #ef4444;
}
.cr-kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
    margin-bottom: 6px;
}
.cr-kpi-grid-4 {
    grid-template-columns: repeat(4, 1fr);
    margin-bottom: 0;
}
.cr-kpi {
    background: rgba(113, 113, 122, 0.08);
    border-radius: 7px;
    padding: 6px 8px;
}
.cr-kpi-label {
    font-size: 0.7rem;
    color: var(--body-text-color-subdued);
    margin-bottom: 1px;
}
.cr-kpi-val {
    font-size: 0.98rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}
.cr-kpi-sub {
    font-size: 0.72rem;
    color: var(--body-text-color-subdued);
    margin-top: 1px;
}
.cr-kpi-ok {
    color: #10b981;
}
.cr-kpi-warn {
    color: #f59e0b;
}
.cr-eval-note {
    font-size: 0.78rem;
    color: var(--body-text-color);
    margin-bottom: 5px;
}
.cr-meta {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 4px;
    font-size: 0.72rem;
    color: var(--body-text-color-subdued);
    padding-top: 5px;
    border-top: 1px solid rgba(113, 113, 122, 0.15);
}
.cr-input-row {
    align-items: center !important;
    gap: 8px !important;
}
.cr-samples {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 6px !important;
    margin-top: 0 !important;
}
.cr-sample-btn {
    font-size: 0.76rem !important;
    padding: 3px 10px !important;
    min-width: unset !important;
    flex: 0 1 auto !important;
    border-radius: 999px !important;
}
"""

_PIPELINE: ChessRAGPipeline | None = None
_PIPELINE_LOCK = threading.Lock()


def _get_pipeline() -> ChessRAGPipeline:
    global _PIPELINE
    with _PIPELINE_LOCK:
        if _PIPELINE is None:
            _PIPELINE = ChessRAGPipeline(get_settings())
    return _PIPELINE


def _warmup_in_background() -> None:
    """Pre-load CPU embedding & reranker in background right after server starts."""
    try:
        _get_pipeline().warmup()
    except Exception:
        pass


def handle_chat(
    user_message: str,
    history: list[dict[str, str]] | None,
) -> tuple[str, list[dict[str, str]], str, str, str, str]:
    """Process one user turn and return updated chat history + sleek inspector cards."""
    history = list(history or [])
    question = (user_message or "").strip()
    if not question:
        return (
            "",
            history,
            format_query_html(None),
            format_retrieval_html(None),
            "_Chưa có trích đoạn._",
            format_eval_html(None),
        )

    pipeline = _get_pipeline()
    trace = pipeline.ask(question)

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": format_chat_answer(trace)})

    return (
        "",
        history,
        format_query_html(trace),
        format_retrieval_html(trace),
        format_selected_snippets(trace),
        format_eval_html(trace),
    )


def clear_chat() -> tuple[str, list[dict[str, str]], str, str, str, str]:
    """Reset chat history and inspector panels."""
    return (
        "",
        [],
        format_query_html(None),
        format_retrieval_html(None),
        "_Chưa có trích đoạn._",
        format_eval_html(None),
    )


def refresh_benchmark() -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Reload latest offline benchmark report from disk."""
    settings = get_settings()
    return load_benchmark_views(settings.benchmark_results_file)


def build_app() -> gr.Blocks:
    """Construct the sleek minimalist 2-tab Gradio Blocks interface."""
    settings = get_settings()
    bench_summary, bench_ablation, bench_details = load_benchmark_views(
        settings.benchmark_results_file
    )

    with gr.Blocks(title="ChessRuleRAG — Hỏi đáp Luật Cờ vua FIDE") as demo:
        gr.HTML(
            '<div class="cr-header">'
            "<h1>♞ ChessRuleRAG</h1>"
            "<p>Hỏi đáp Luật Cờ vua FIDE (2023) · Có nguồn trích xuất, truy xuất minh bạch &amp; đánh giá</p>"
            "</div>"
        )

        with gr.Tabs():
            with gr.Tab("Hỏi đáp"):
                with gr.Row(equal_height=False):
                    # Left column: Clean Chat (viewport-responsive height so input bar never overflows)
                    with gr.Column(scale=6, elem_classes=["cr-chat-col"]):
                        chatbot = gr.Chatbot(
                            show_label=False,
                            height="calc(100vh - 245px)",
                            min_height=290,
                            max_height=460,
                            elem_classes=["cr-chatbot"],
                            layout="bubble",
                            buttons=["copy"],
                            placeholder="Đặt câu hỏi về Luật Cờ vua FIDE bằng tiếng Việt...",
                        )
                        with gr.Row(elem_classes=["cr-input-row"]):
                            msg_input = gr.Textbox(
                                placeholder="Nhập câu hỏi về luật cờ vua...",
                                show_label=False,
                                container=False,
                                scale=8,
                            )
                            send_btn = gr.Button(
                                "Gửi",
                                variant="primary",
                                scale=1,
                                min_width=72,
                            )
                            clear_btn = gr.Button(
                                "Xóa",
                                variant="secondary",
                                scale=1,
                                min_width=60,
                            )

                        with gr.Row(elem_classes=["cr-samples"]):
                            sample_btns = [
                                gr.Button(
                                    label,
                                    size="sm",
                                    variant="secondary",
                                    elem_classes=["cr-sample-btn"],
                                )
                                for label, _ in SAMPLE_QUESTIONS
                            ]

                    # Right column: Sleek Retrieval & Eval Cards
                    with gr.Column(scale=5, elem_classes=["cr-side-col"]):
                        query_html = gr.HTML(format_query_html(None))
                        retrieval_html = gr.HTML(format_retrieval_html(None))
                        with gr.Accordion("Xem nguyên văn tiếng Anh đã chọn", open=False):
                            snippets_md = gr.Markdown("_Chưa có trích đoạn._")
                        eval_html = gr.HTML(format_eval_html(None))

                outputs = [msg_input, chatbot, query_html, retrieval_html, snippets_md, eval_html]

                send_btn.click(fn=handle_chat, inputs=[msg_input, chatbot], outputs=outputs)
                msg_input.submit(fn=handle_chat, inputs=[msg_input, chatbot], outputs=outputs)
                clear_btn.click(fn=clear_chat, outputs=outputs)

                for btn, (_, q_text) in zip(sample_btns, SAMPLE_QUESTIONS):
                    btn.click(
                        fn=lambda hist, q=q_text: handle_chat(q, hist),
                        inputs=[chatbot],
                        outputs=outputs,
                    )

            with gr.Tab("Đánh giá hệ thống"):
                bench_summary_html = gr.HTML(bench_summary)
                bench_ablation_df = gr.Dataframe(
                    value=bench_ablation,
                    label="So sánh cấu hình (Ablation Study)",
                    interactive=False,
                )
                bench_details_df = gr.Dataframe(
                    value=bench_details,
                    label="Chi tiết bộ test (Golden Dataset)",
                    interactive=False,
                )
                reload_btn = gr.Button("Tải lại kết quả benchmark", size="sm")
                reload_btn.click(
                    fn=refresh_benchmark,
                    outputs=[bench_summary_html, bench_ablation_df, bench_details_df],
                )

    return demo


def main() -> None:
    threading.Thread(target=_warmup_in_background, daemon=True).start()
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.emerald,
        neutral_hue=gr.themes.colors.zinc,
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    )
    app = build_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=theme,
        css=CUSTOM_CSS,
        footer_links=[],
    )


if __name__ == "__main__":
    main()
