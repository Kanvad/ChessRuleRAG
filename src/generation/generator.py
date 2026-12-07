"""Grounded Vietnamese answer generator with Layer-2 refusal enforcement and citation verification."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.config import REFUSAL_MESSAGE
from src.generation.llm_client import GeminiClient
from src.generation.prompts import (
    ANSWER_GENERATION_SYSTEM_PROMPT,
    build_answer_user_prompt,
)
from src.models import RetrievedChunk

CITATION_BRACKET_RE = re.compile(
    r"\[(?:SOURCE_ID\s*:\s*)?((?:Article|Appendix|Guidelines|Preface|Glossary)[^\]]*)\]",
    re.IGNORECASE,
)
CITATION_INLINE_RE = re.compile(
    r"\b((?:Article|Appendix|Guidelines|Preface)\s+(?:\d+(?:\.\d+)*|[A-D](?:\.\d+)*|I{1,3}(?:\.\d+)*))\b",
    re.IGNORECASE,
)
CITATION_VI_INLINE_RE = re.compile(
    r"\b(?:điều)\s+(\d+(?:\.\d+)+)\b",
    re.IGNORECASE,
)
CODE_EXTRACT_RE = re.compile(r"\b((?:\d+|[A-D]|I{1,3})(?:\.\d+)+)\b", re.IGNORECASE)


@dataclass
class GenerationResult:
    """Output of the grounded answer generator."""

    answer: str
    model_used: str
    is_refusal: bool
    latency_ms: float


EVASIVE_REFUSAL_RE = re.compile(
    r"^(?:dựa trên (?:tài liệu|ngữ cảnh)[^.,:\n]*[,:\s]+)?"
    r"(?:tài liệu|ngữ cảnh|đoạn trích)\s+(?:được cung cấp\s+)?"
    r"(?:không cung cấp|không đề cập|không chứa|không có thông tin|không nêu|không ghi rõ)",
    re.IGNORECASE,
)


def normalize_refusal(text: str) -> tuple[str, bool]:
    """Check if the LLM output is a refusal (including evasive partial refusals) and normalize it."""
    cleaned = text.strip()
    lowered = cleaned.lower().strip(" .!\"'""''")
    target_lower = REFUSAL_MESSAGE.lower()

    # If the model explicitly emitted the exact refusal phrase anywhere in its reply
    # (even after a preamble), normalize strictly to ONLY the exact refusal string.
    if lowered == target_lower or target_lower in lowered:
        return REFUSAL_MESSAGE, True
    if (
        "không có trong tài liệu" in lowered
        and ("không biết" in lowered or "không tìm thấy" in lowered)
        and not CITATION_BRACKET_RE.search(cleaned)
    ):
        return REFUSAL_MESSAGE, True
    if EVASIVE_REFUSAL_RE.search(cleaned):
        return REFUSAL_MESSAGE, True

    return cleaned, False


def extract_citations(answer: str) -> list[str]:
    """Extract unique citation tags like 'Article 3.8.2' from bracketed or inline references."""
    seen: set[str] = set()
    citations: list[str] = []

    def _add(raw: str) -> None:
        norm = " ".join(raw.strip().split())
        key = norm.lower()
        if norm and key not in seen:
            seen.add(key)
            citations.append(norm)

    for match in CITATION_BRACKET_RE.finditer(answer):
        raw_inner = match.group(1).strip()
        parts = [p.strip() for p in re.split(r"[,;]", raw_inner) if p.strip()]
        for part in parts:
            _add(part)

    # Fallback: detect inline "Article 3.8.2" or Vietnamese "Điều 3.9.2" if brackets were omitted
    if not citations:
        for match in CITATION_INLINE_RE.finditer(answer):
            _add(match.group(1))
        for match in CITATION_VI_INLINE_RE.finditer(answer):
            _add(f"Article {match.group(1)}")

    return citations


def verify_citations(
    cited_articles: list[str],
    selected_chunks: list[RetrievedChunk],
) -> tuple[list[str], list[str]]:
    """Verify every cited source against retrieved chunks (including valid sub-clauses)."""
    if not cited_articles:
        return [], []

    chunk_ids_lower = {c.chunk.article_id.lower() for c in selected_chunks}
    parent_ids_lower = {c.chunk.parent_article.lower() for c in selected_chunks}
    combined_context = "\n".join(c.chunk.text for c in selected_chunks)
    combined_context_lower = combined_context.lower()

    valid: list[str] = []
    invalid: list[str] = []

    for cite in cited_articles:
        cite_lower = cite.lower()
        # 1. Exact article_id or parent_article match
        if cite_lower in chunk_ids_lower or cite_lower in parent_ids_lower:
            valid.append(cite)
            continue

        # 2. Glossary citation match
        if cite_lower.startswith("glossary") and any(
            cid.startswith("glossary") for cid in chunk_ids_lower
        ):
            valid.append(cite)
            continue

        # 3. Sub-clause match ONLY within a chunk belonging to the same parent article/appendix
        code_match = CODE_EXTRACT_RE.search(cite)
        if code_match:
            code = code_match.group(1)
            code_l = code.lower()
            matched_sub = False
            for item in selected_chunks:
                art_l = item.chunk.article_id.lower()
                # Chunk's article_id must be a prefix of the cited code (e.g., Article 3.8 -> 3.8.2, Appendix A.5 -> A.5.2)
                art_code_m = CODE_EXTRACT_RE.search(art_l)
                if art_code_m and code_l.startswith(art_code_m.group(1).lower() + "."):
                    if re.search(rf"(?<!\w){re.escape(code)}(?!\d)", item.chunk.raw_text, re.IGNORECASE):
                        matched_sub = True
                        break
            if matched_sub:
                valid.append(cite)
                continue

        # 4. Exact substring fallback for headers like 'Appendix A'
        if cite_lower in combined_context_lower:
            valid.append(cite)
        else:
            invalid.append(cite)

    return valid, invalid


class GroundedGenerator:
    """Generates strictly grounded Vietnamese answers from retrieved FIDE rule chunks."""

    def __init__(self, llm_client: GeminiClient) -> None:
        self.llm_client = llm_client

    def generate(
        self,
        question: str,
        selected_chunks: list[RetrievedChunk],
        translated_query: str = "",
        expanded_terms: str = "",
    ) -> GenerationResult:
        """Generate grounded answer with Layer-2 refusal detection."""
        user_prompt = build_answer_user_prompt(
            question,
            selected_chunks,
            translated_query=translated_query,
            expanded_terms=expanded_terms,
        )
        resp = self.llm_client.chat(
            system_prompt=ANSWER_GENERATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=1200,
            reasoning_effort="low",
        )
        normalized_answer, is_refusal = normalize_refusal(resp.content)
        return GenerationResult(
            answer=normalized_answer,
            model_used=resp.model,
            is_refusal=is_refusal,
            latency_ms=resp.latency_ms,
        )
