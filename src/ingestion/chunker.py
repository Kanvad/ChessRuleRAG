"""Structure-aware hierarchical chunker for FIDE Laws of Chess."""

from __future__ import annotations

import re

from src.ingestion.parser import ParsedBlock
from src.models import RuleChunk

SUB_CODE_RE = re.compile(r"^((?:\d+|[A-D]|I{1,3})\.\d+(?:\.\d+)*)\b")
ARTICLE_NUM_RE = re.compile(r"^(Article\s+\d+|Appendix\s+[A-D]|Guidelines\s+[I]+)", re.IGNORECASE)

MAX_CHUNK_CHARS = 1800
GLOSSARY_GROUP_SIZE = 8


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "chunk"


def _infer_article_id(parent_article: str, first_line: str) -> str:
    """Build a canonical FIDE citation ID such as 'Article 3.8' or 'Appendix A.4'."""
    match = SUB_CODE_RE.match(first_line)
    if match:
        code = match.group(1)
        if code[0].isdigit():
            if code.startswith("0."):
                return f"Preface {code}"
            return f"Article {code}"
        if code[0] in {"A", "B", "C", "D"}:
            return f"Appendix {code}"
        if code.startswith("I"):
            return f"Guidelines {code}"
        return code

    parent_match = ARTICLE_NUM_RE.match(parent_article)
    if parent_match:
        return parent_match.group(1)
    return parent_article or "FIDE Laws"


def _split_long_lines(
    lines: list[str],
    parent_article: str,
    section_title: str,
    source_doc: str,
    page_number: int,
    base_article_id: str,
) -> list[RuleChunk]:
    """Split oversized sub-articles cleanly at clause boundaries."""
    full_raw = "\n".join(lines).strip()
    if len(full_raw) <= MAX_CHUNK_CHARS or len(lines) <= 2:
        context_header = f"[{section_title} | {base_article_id}]"
        return [
            RuleChunk(
                chunk_id="",  # assigned uniquely after collection
                article_id=base_article_id,
                parent_article=parent_article,
                section_title=section_title,
                source_doc=source_doc,
                page_number=page_number,
                text=f"{context_header}\n{full_raw}",
                raw_text=full_raw,
            )
        ]

    # Split into parts while carrying the leading intro line for context continuity
    lead_line = lines[0]
    parts: list[list[str]] = []
    current: list[str] = [lead_line]
    current_len = len(lead_line)

    for line in lines[1:]:
        if current_len + len(line) + 1 > MAX_CHUNK_CHARS and len(current) > 1:
            parts.append(current)
            current = [lead_line, line]
            current_len = len(lead_line) + len(line) + 1
        else:
            current.append(line)
            current_len += len(line) + 1
    if current:
        parts.append(current)

    chunks: list[RuleChunk] = []
    for idx, part_lines in enumerate(parts, start=1):
        # Use first specific sub-clause ID if available
        specific_id = base_article_id
        if idx > 1 and len(part_lines) > 1:
            sub_m = SUB_CODE_RE.match(part_lines[1])
            if sub_m:
                specific_id = _infer_article_id(parent_article, part_lines[1])
        raw_part = "\n".join(part_lines).strip()
        context_header = f"[{section_title} | {specific_id}]"
        chunks.append(
            RuleChunk(
                chunk_id="",
                article_id=specific_id,
                parent_article=parent_article,
                section_title=section_title,
                source_doc=source_doc,
                page_number=page_number,
                text=f"{context_header}\n{raw_part}",
                raw_text=raw_part,
            )
        )
    return chunks


def build_rule_chunks(source_doc: str, blocks: list[ParsedBlock]) -> list[RuleChunk]:
    """Convert parsed FIDE blocks into cohesive, metadata-rich RuleChunks."""
    chunks: list[RuleChunk] = []

    current_section_title = "FIDE Laws of Chess (2023)"
    current_parent_article = "Introduction"
    current_lines: list[str] = []
    current_page = 1
    current_l2_prefix: str | None = None

    def flush_current() -> None:
        nonlocal current_lines, current_l2_prefix
        if not current_lines:
            return
        raw_joined = "\n".join(current_lines).strip()
        # Skip boilerplate approval header lines with no rule content
        if len(raw_joined) < 35 and current_parent_article == "Introduction":
            current_lines = []
            current_l2_prefix = None
            return
        first_id = _infer_article_id(current_parent_article, current_lines[0])
        # If an Article has only level-3 clauses (e.g., 5.1.1, 5.1.2 without a 5.1 header),
        # promote the chunk label to its clean X.Y sub-article (Article 5.1 / Article 5.2).
        if current_l2_prefix and first_id.startswith(f"Article {current_l2_prefix}."):
            article_id = f"Article {current_l2_prefix}"
        else:
            article_id = first_id
        chunks.extend(
            _split_long_lines(
                lines=current_lines,
                parent_article=current_parent_article,
                section_title=current_section_title,
                source_doc=source_doc,
                page_number=current_page,
                base_article_id=article_id,
            )
        )
        current_lines = []
        current_l2_prefix = None

    for block in blocks:
        if block.is_glossary_table and block.glossary_rows:
            flush_current()
            rows = block.glossary_rows
            for start in range(0, len(rows), GLOSSARY_GROUP_SIZE):
                group = rows[start : start + GLOSSARY_GROUP_SIZE]
                first_term = group[0][0]
                last_term = group[-1][0]
                article_id = (
                    f"Glossary ({first_term})"
                    if first_term == last_term
                    else f"Glossary ({first_term} - {last_term})"
                )
                formatted_lines = [
                    f"{term} (Ref: {ref}): {defn}" if ref else f"{term}: {defn}"
                    for term, ref, defn in group
                ]
                raw_text = "\n".join(formatted_lines)
                chunks.append(
                    RuleChunk(
                        chunk_id="",
                        article_id=article_id,
                        parent_article="Glossary",
                        section_title="Glossary of Terms in the Laws of Chess",
                        source_doc=source_doc,
                        page_number=block.page_number,
                        text=f"[Glossary of Terms in the Laws of Chess | {article_id}]\n{raw_text}",
                        raw_text=raw_text,
                    )
                )
            continue

        if block.level == 0:
            flush_current()
            continue

        if block.level == 1:
            # Skip non-substantive title banner lines at top of FIDE page
            if block.text.startswith(("Approved by the FIDE", "Applied from")):
                continue
            flush_current()
            current_section_title = block.text
            parent_m = ARTICLE_NUM_RE.match(block.text)
            current_parent_article = parent_m.group(1) if parent_m else block.text
            current_page = block.page_number
            continue

        if block.level == 2:
            flush_current()
            current_lines = [block.text]
            current_page = block.page_number
            sub_m = SUB_CODE_RE.match(block.text)
            current_l2_prefix = sub_m.group(1) if sub_m else None
            continue

        # Handle level-3 clauses whose parent level-2 heading was omitted (e.g., Article 5.1.1 / 5.2.1)
        if block.level == 3:
            sub_m = SUB_CODE_RE.match(block.text)
            if sub_m:
                parts = sub_m.group(1).split(".")
                if len(parts) >= 3:
                    l2_prefix = f"{parts[0]}.{parts[1]}"
                    if current_l2_prefix is None:
                        current_l2_prefix = l2_prefix
                    elif current_l2_prefix != l2_prefix and current_lines:
                        flush_current()
                        current_l2_prefix = l2_prefix

        # Levels 3 & 4 attach to the current sub-article (or start a section intro block)
        if not current_lines:
            current_page = block.page_number
        current_lines.append(block.text)

    flush_current()

    # Assign deterministic unique chunk_ids
    seen_ids: dict[str, int] = {}
    for chunk in chunks:
        base = f"fide_{_slugify(chunk.article_id)}"
        count = seen_ids.get(base, 0) + 1
        seen_ids[base] = count
        chunk.chunk_id = base if count == 1 else f"{base}_p{count}"

    return chunks
