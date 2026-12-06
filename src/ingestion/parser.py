"""Document parsers for FIDE Laws of Chess (official HTML Handbook and PDF)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from bs4 import BeautifulSoup, Tag


@dataclass
class ParsedBlock:
    """A normalized structural block extracted from the FIDE Laws document."""

    level: int  # 0=section banner, 1=Article/Appendix/Guideline, 2=Sub-article, 3=Clause, 4=Sub-clause, 5=Table/Glossary
    text: str
    page_number: int = 1
    is_glossary_table: bool = False
    glossary_rows: list[tuple[str, str, str]] | None = None


def _clean_whitespace(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\u200b", "")
    return " ".join(text.split()).strip()


def _format_table_text(table: Tag) -> tuple[str, bool, list[tuple[str, str, str]] | None]:
    """Extract readable text from FIDE HTML tables, detecting the Glossary table."""
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = [_clean_whitespace(td.get_text(" ", strip=True)) for td in tr.find_all(["th", "td"])]
        if any(cells):
            rows.append(cells)

    if not rows:
        return "", False, None

    header_joined = " ".join(rows[0]).lower()
    if "term" in header_joined and "definition" in header_joined:
        glossary_rows: list[tuple[str, str, str]] = []
        for row in rows[1:]:
            if len(row) >= 3:
                glossary_rows.append((row[0], row[1], row[2]))
            elif len(row) == 2:
                glossary_rows.append((row[0], "", row[1]))
        return "", True, glossary_rows

    # Skip pure diagram caption tables (e.g., castling illustration captions with no prose)
    joined_all = " ".join(" ".join(r) for r in rows)
    if "before white kingside castling" in joined_all.lower():
        return "", False, None

    lines = [" | ".join(c for c in r if c) for r in rows]
    return "\n".join(lines), False, None


def parse_fide_html(html_path: Path) -> list[ParsedBlock]:
    """Parse official FIDE Handbook HTML (E012023) into hierarchical blocks."""
    html = html_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")
    container = soup.find("div", class_="detail-text-block")
    if container is None:
        raise ValueError(f"Could not find 'div.detail-text-block' in {html_path}")

    blocks: list[ParsedBlock] = []
    for el in container.find_all(["p", "table", "ul", "ol"], recursive=False):
        if el.name == "table":
            table_text, is_glossary, glossary_rows = _format_table_text(el)
            if is_glossary and glossary_rows:
                blocks.append(
                    ParsedBlock(
                        level=5,
                        text="Glossary of Terms",
                        is_glossary_table=True,
                        glossary_rows=glossary_rows,
                    )
                )
            elif table_text:
                blocks.append(ParsedBlock(level=3, text=table_text))
            continue

        if el.name in {"ul", "ol"}:
            items = [
                f"- {_clean_whitespace(li.get_text(' ', strip=True))}"
                for li in el.find_all("li")
                if _clean_whitespace(li.get_text(" ", strip=True))
            ]
            if items:
                blocks.append(ParsedBlock(level=4, text="\n".join(items)))
            continue

        classes = set(el.get("class") or [])
        text = _clean_whitespace(el.get_text(" ", strip=True))
        if not text:
            continue

        if "HBLevel1" in classes:
            # Distinguish top banners (BASIC RULES OF PLAY, APPENDICES) from Articles/Appendices
            if text.isupper() and not text.startswith(("ARTICLE", "APPENDIX", "GUIDELINES")):
                blocks.append(ParsedBlock(level=0, text=text))
            else:
                blocks.append(ParsedBlock(level=1, text=text))
        elif "HBLevel2" in classes:
            blocks.append(ParsedBlock(level=2, text=text))
        elif "HBLevel3" in classes:
            blocks.append(ParsedBlock(level=3, text=text))
        elif "HBLevel4" in classes:
            blocks.append(ParsedBlock(level=4, text=text))
        else:
            # HBLevel*nonumber or MsoNormal: continuation paragraph attached to current block
            blocks.append(ParsedBlock(level=4, text=text))

    return blocks


ARTICLE_HEADER_RE = re.compile(
    r"^(Article\s+\d+\s*:.*|Appendix\s+[A-D]\.?.*|Guidelines\s+[I]+\.?.*|Glossary\s+of\s+Terms.*)$",
    re.IGNORECASE,
)
SUB_ARTICLE_RE = re.compile(r"^((?:\d+|[A-D]|I{1,3})\.\d+(?:\.\d+)*)\s+(.+)$")


def parse_fide_pdf(pdf_path: Path) -> list[ParsedBlock]:
    """Fallback PDF parser using PyMuPDF for user-supplied FIDE Laws PDF files."""
    doc = pymupdf.open(pdf_path)
    blocks: list[ParsedBlock] = []
    try:
        for page_idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text")
            for raw_line in raw_text.splitlines():
                line = _clean_whitespace(raw_line)
                if not line or line.isdigit():
                    continue
                if ARTICLE_HEADER_RE.match(line):
                    blocks.append(ParsedBlock(level=1, text=line, page_number=page_idx))
                elif SUB_ARTICLE_RE.match(line):
                    code = SUB_ARTICLE_RE.match(line).group(1)  # type: ignore[union-attr]
                    depth = code.count(".")
                    lvl = 2 if depth == 1 else (3 if depth == 2 else 4)
                    blocks.append(ParsedBlock(level=lvl, text=line, page_number=page_idx))
                else:
                    blocks.append(ParsedBlock(level=4, text=line, page_number=page_idx))
    finally:
        doc.close()
    return blocks


def load_source_blocks(raw_dir: Path) -> tuple[str, list[ParsedBlock]]:
    """Locate the primary FIDE source document in data/raw/ and parse it."""
    pdf_files = sorted(raw_dir.glob("*.pdf"))
    html_files = sorted(raw_dir.glob("*.html"))

    # Prefer official FIDE Handbook HTML if present (exact semantic tags), else PDF
    preferred_html = raw_dir / "fide_laws_of_chess_2023.html"
    if preferred_html.exists():
        return preferred_html.name, parse_fide_html(preferred_html)
    if pdf_files:
        return pdf_files[0].name, parse_fide_pdf(pdf_files[0])
    if html_files:
        return html_files[0].name, parse_fide_html(html_files[0])

    raise FileNotFoundError(
        f"Không tìm thấy tài liệu FIDE trong {raw_dir}. Hãy chạy: python scripts/download_data.py"
    )
