"""Per-query online evaluation: retrieval confidence, citation verification, groundedness."""

from __future__ import annotations

import json
import logging
import re

from src.generation.generator import extract_citations, verify_citations
from src.generation.llm_client import OpenRouterClient
from src.generation.prompts import FAITHFULNESS_JUDGE_SYSTEM_PROMPT, build_context_block
from src.models import OnlineEvalResult, RetrievedChunk
from src.retrieval.reranker import score_to_confidence

logger = logging.getLogger(__name__)


def _parse_judge_json(raw: str) -> tuple[float, str] | None:
    """Safely extract score and reason from an LLM-as-a-Judge JSON response."""
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        score = float(data["score"])
        score = max(0.0, min(1.0, score))
        reason = str(data.get("reason", "")).strip()
        return score, reason
    except Exception:
        return None


class OnlineEvaluator:
    """Evaluates each answer turn with fast local checks and optional LLM-as-a-Judge."""

    def __init__(
        self,
        llm_client: OpenRouterClient | None = None,
        enable_llm_judge: bool = False,
    ) -> None:
        self.llm_client = llm_client
        self.enable_llm_judge = enable_llm_judge

    def evaluate(
        self,
        question: str,
        answer: str,
        retrieved_chunks: list[RetrievedChunk],
        selected_chunks: list[RetrievedChunk],
        is_refusal: bool,
        refusal_layer: str,
    ) -> OnlineEvalResult:
        """Compute retrieval confidence, citation accuracy, and groundedness score."""
        max_rerank = max(
            (c.rerank_score for c in retrieved_chunks if c.rerank_score is not None),
            default=None,
        )
        confidence = score_to_confidence(max_rerank)

        if is_refusal:
            note = (
                "Từ chối an toàn ở Tầng 1 (điểm truy xuất dưới ngưỡng)"
                if refusal_layer == "layer1_retrieval_gate"
                else "Từ chối an toàn ở Tầng 2 (ngữ cảnh không đủ thông tin)"
            )
            return OnlineEvalResult(
                retrieval_confidence=confidence,
                citation_verified=True,
                cited_articles=[],
                valid_citations=[],
                invalid_citations=[],
                groundedness_score=1.0,
                groundedness_method="refusal_gate",
                groundedness_note=note,
                is_refusal=True,
                refusal_layer=refusal_layer,
            )

        cited = extract_citations(answer)
        valid, invalid = verify_citations(cited, selected_chunks)
        citation_verified = len(valid) > 0 and len(invalid) == 0

        # Fast deterministic groundedness proxy (zero extra API cost)
        if not cited:
            heuristic_score = round(0.45 * confidence, 3)
            heuristic_note = "Chưa có thẻ trích dẫn [Article X.Y] rõ ràng trong câu trả lời."
        elif invalid:
            valid_ratio = len(valid) / len(cited)
            heuristic_score = round(max(0.1, valid_ratio * confidence * 0.7), 3)
            heuristic_note = f"Phát hiện nguồn trích dẫn ngoài ngữ cảnh: {', '.join(invalid)}."
        else:
            heuristic_score = round(min(1.0, 0.5 + 0.5 * confidence), 3)
            heuristic_note = (
                f"Hợp lệ: {len(valid)}/{len(cited)} nguồn trích dẫn khớp ngữ cảnh truy xuất."
            )

        groundedness_score = heuristic_score
        groundedness_method = "heuristic"
        groundedness_note = heuristic_note

        # Optional LLM-as-a-Judge (disabled by default to preserve OpenRouter free quota)
        if (
            self.enable_llm_judge
            and self.llm_client is not None
            and self.llm_client.is_configured
            and selected_chunks
        ):
            try:
                context_text = build_context_block(selected_chunks)
                judge_prompt = (
                    f"Question (Vietnamese): {question}\n\n"
                    f"<context>\n{context_text}\n</context>\n\n"
                    f"Assistant Answer (Vietnamese): {answer}\n\n"
                    "Evaluate faithfulness strictly against <context>."
                )
                resp = self.llm_client.chat(
                    system_prompt=FAITHFULNESS_JUDGE_SYSTEM_PROMPT,
                    user_prompt=judge_prompt,
                    temperature=0.0,
                    max_tokens=150,
                )
                parsed = _parse_judge_json(resp.content)
                if parsed is not None:
                    groundedness_score, judge_reason = parsed
                    groundedness_method = "llm_judge"
                    if judge_reason:
                        groundedness_note = judge_reason
            except Exception as exc:
                logger.warning("Online LLM judge skipped (%s); using heuristic score.", exc)

        return OnlineEvalResult(
            retrieval_confidence=confidence,
            citation_verified=citation_verified,
            cited_articles=cited,
            valid_citations=valid,
            invalid_citations=invalid,
            groundedness_score=groundedness_score,
            groundedness_method=groundedness_method,
            groundedness_note=groundedness_note,
            is_refusal=False,
            refusal_layer="none",
        )
