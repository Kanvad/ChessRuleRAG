"""Cross-lingual Vietnamese -> English FIDE query processor."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from src.generation.llm_client import GeminiClient
from src.generation.prompts import QUERY_TRANSLATION_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

# Ordered longest-phrase-first to avoid partial overlaps during matching
CHESS_GLOSSARY_VI_EN: tuple[tuple[str, str], ...] = (
    ("bắt tốt qua đường", "en passant pawn capture"),
    ("ăn tốt qua đường", "en passant pawn capture"),
    ("tốt qua đường", "en passant"),
    ("nhập thành gần", "kingside castling"),
    ("nhập thành xa", "queenside castling"),
    ("nhập thành", "castling king rook"),
    ("lặp lại thế cờ 3 lần", "threefold repetition same position three times draw"),
    ("lặp lại 3 lần", "threefold repetition same position three times draw"),
    ("lặp lại thế cờ 5 lần", "fivefold repetition same position five times draw"),
    ("lặp lại 5 lần", "fivefold repetition same position five times draw"),
    ("luật 50 nước", "50-move rule fifty moves draw"),
    ("50 nước đi", "50-move rule fifty moves draw"),
    ("luật 75 nước", "75-move rule seventy-five moves draw"),
    ("75 nước đi", "75-move rule seventy-five moves draw"),
    ("thế cờ chết", "dead position neither player can checkmate draw"),
    ("không đủ lực lượng", "dead position insufficient material checkmate"),
    ("không đủ quân", "dead position insufficient material checkmate"),
    ("hết nước đi hợp lệ", "stalemate no legal move draw"),
    ("hòa pat", "stalemate draw"),
    ("thế pat", "stalemate"),
    ("chiếu hết", "checkmate"),
    ("chiếu bí", "checkmate"),
    ("chiếu tướng", "check king"),
    ("bị chiếu", "in check king attacked"),
    ("chạm quân phải đi", "touch-move rule touched piece"),
    ("luật chạm quân", "touch-move rule touched piece"),
    ("chạm vào quân", "touched piece"),
    ("chỉnh lại quân cờ", "adjusting pieces j'adoube I adjust"),
    ("chỉnh lại quân", "adjusting pieces j'adoube I adjust"),
    ("chỉnh quân", "adjusting pieces j'adoube"),
    ("sửa quân", "adjusting pieces j'adoube"),
    ("dùng hai tay", "one hand only act of moving pieces"),
    ("hai tay", "one hand only"),
    ("một tay", "one hand only"),
    ("nước đi đầu tiên", "makes the first move White"),
    ("đi nước đầu tiên", "makes the first move White"),
    ("nước đầu tiên", "makes the first move White"),
    ("đi nước không hợp lệ", "illegal move completed penalty"),
    ("nước đi không hợp lệ", "illegal move completed penalty"),
    ("nước đi sai luật", "illegal move completed penalty"),
    ("đi sai luật", "illegal move"),
    ("không hợp lệ", "illegal move"),
    ("phong cấp", "pawn promotion"),
    ("phong hậu", "pawn promotion queen"),
    ("phong quân", "pawn promotion"),
    ("bấm đồng hồ cờ vua", "pressing the chessclock same hand"),
    ("bấm đồng hồ", "pressing the chessclock same hand"),
    ("đồng hồ cờ vua", "chessclock"),
    ("đồng hồ thi đấu", "chessclock"),
    ("hết giờ", "flag has fallen time expired checkmate draw"),
    ("rụng cờ", "flag fall time expired"),
    ("đến muộn", "default time arrive late"),
    ("đi muộn", "default time arrive late"),
    ("miễn ghi biên bản", "less than five minutes recording of moves scoresheet"),
    ("ghi biên bản", "recording of moves scoresheet"),
    ("biên bản", "scoresheet"),
    ("cờ nhanh", "rapidplay rapid chess"),
    ("cờ chớp", "blitz chess"),
    ("cờ tiêu chuẩn", "standard chess"),
    ("chess960", "Chess960 starting position"),
    ("ký hiệu đại số", "algebraic notation abbreviations"),
    ("điện thoại di động", "mobile phone electronic communication device playing venue"),
    ("điện thoại", "mobile phone electronic device playing venue"),
    ("thiết bị điện tử", "electronic device playing venue"),
    ("hình thức xử phạt", "penalties arbiter options warning fine exclusion"),
    ("xử phạt", "penalties arbiter"),
    ("tính điểm", "points win draw loss score"),
    ("vị trí ban đầu", "initial position of the pieces"),
    ("bắt đầu ván cờ", "beginning of the game initial position"),
    ("ký hiệu", "symbol abbreviation notation"),
    ("xin hòa", "draw offer agree to a draw"),
    ("đề nghị hòa", "offer a draw"),
    ("hòa cờ", "drawn game draw"),
    ("đầu hàng", "resign resignation"),
    ("xin thua", "resign resignation opponent cannot checkmate draw"),
    ("bàn cờ vua", "chessboard 64 squares 8 x 8 light square"),
    ("bàn cờ", "chessboard 64 squares"),
    ("bao nhiêu ô", "64 equal squares chessboard"),
    ("trọng tài", "arbiter"),
    ("quân trắng", "white"),
    ("quân đen", "black"),
    ("quân vua", "king"),
    ("quân hậu", "queen"),
    ("quân xe", "rook"),
    ("quân tượng", "bishop"),
    ("quân mã", "knight"),
    ("con ngựa", "knight"),
    ("quân ngựa", "knight"),
    ("quân tốt", "pawn"),
    ("cờ vua", "chess"),
    ("vua", "king"),
    ("hậu", "queen"),
    ("xe", "rook"),
    ("tượng", "bishop"),
    ("mã", "knight"),
    ("ngựa", "knight"),
    ("tốt", "pawn"),
)

VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)


@dataclass
class QueryProcessResult:
    """Output of query translation, controlled FIDE expansion, and glossary matching."""

    original_query: str
    translated_query: str
    expanded_terms: str = ""
    matched_glossary_terms: list[str] = ()  # type: ignore[assignment]
    used_llm: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.matched_glossary_terms, list):
            self.matched_glossary_terms = list(self.matched_glossary_terms)

    @property
    def search_query(self) -> str:
        """Combined retrieval query appending controlled FIDE expansion terms when present."""
        if self.expanded_terms:
            return f"{self.translated_query} {self.expanded_terms}".strip()
        return self.translated_query


def parse_translation_response(raw: str) -> tuple[str, str]:
    """Parse JSON {"translated_query", "expanded_terms"} with safe plain-text fallback."""
    cleaned = raw.strip()
    # Strip optional markdown code fences
    fence_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if fence_match:
        try:
            data = json.loads(fence_match.group(0))
            translated = " ".join(str(data.get("translated_query", "")).split()).strip()
            expanded = " ".join(str(data.get("expanded_terms", "")).split()).strip()
            if translated:
                return translated, expanded
        except Exception:
            pass

    first_line = cleaned.splitlines()[0].strip().strip('"').strip("'") if cleaned else ""
    return first_line, ""


def extract_glossary_matches(query: str) -> list[tuple[str, str]]:
    """Find Vietnamese chess rule terms present in the query."""
    lowered = f" {query.lower()} "
    matched: list[tuple[str, str]] = []
    seen_en: set[str] = set()
    occupied_spans: list[tuple[int, int]] = []

    for vi_term, en_term in CHESS_GLOSSARY_VI_EN:
        pattern = re.compile(rf"(?<!\w){re.escape(vi_term)}(?!\w)", re.IGNORECASE)
        match = pattern.search(lowered)
        if not match:
            continue
        start, end = match.span()
        if any(not (end <= s or start >= e) for s, e in occupied_spans):
            continue
        occupied_spans.append((start, end))
        if en_term not in seen_en:
            seen_en.add(en_term)
            matched.append((vi_term, en_term))
    return matched


def looks_like_english(text: str) -> bool:
    """Return True if the query has no Vietnamese diacritics and is mostly ASCII."""
    if VIETNAMESE_DIACRITIC_RE.search(text):
        return False
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    return len(text) > 0 and (ascii_chars / len(text)) >= 0.95


def glossary_translate_fallback(query: str, matches: list[tuple[str, str]]) -> str:
    """Deterministic offline fallback translation using Article references + FIDE glossary."""
    article_refs = re.findall(
        r"(?:điều|article|khoản|phụ lục|appendix)\s+([0-9]+(?:\.[0-9]+)*|[A-Z])",
        query,
        flags=re.IGNORECASE,
    )
    parts: list[str] = []
    for ref in article_refs:
        if ref.isalpha():
            parts.append(f"Appendix {ref.upper()}")
        else:
            parts.append(f"Article {ref}")

    # Ignore generic-only match ("cờ vua" -> "chess") when no specific rule term or article matched
    specific_matches = [(vi, en) for vi, en in matches if en != "chess"]
    if not specific_matches and not parts:
        return query.strip()

    for _, en_term in specific_matches:
        parts.append(en_term)

    # Preserve any English parenthetical terms already written by the user (e.g., "(dead position)")
    paren_en = re.findall(r"\(([A-Za-z0-9\-\s]{3,40})\)", query)
    for term in paren_en:
        cleaned_term = term.strip()
        if cleaned_term.lower() not in " ".join(parts).lower():
            parts.append(cleaned_term)

    return " ".join(parts)


# Everyday Vietnamese words that have common non-chess meanings (e.g., "con ngựa kêu",
# "ăn cơm có tốt không", "xe máy"). Never inject these as forced chess hints into LLM translation.
AMBIGUOUS_EVERYDAY_VI_TERMS: frozenset[str] = frozenset(
    {
        "vua",
        "hậu",
        "xe",
        "tượng",
        "mã",
        "ngựa",
        "con ngựa",
        "tốt",
        "điện thoại",
        "hết giờ",
        "đầu hàng",
        "tính điểm",
        "đến muộn",
        "đi muộn",
        "biên bản",
        "ký hiệu",
        "trọng tài",
    }
)


class QueryProcessor:
    """Translates Vietnamese chess questions faithfully and applies controlled FIDE expansion."""

    def __init__(self, llm_client: GeminiClient | None = None) -> None:
        self.llm_client = llm_client
        self._cache: dict[str, tuple[str, str]] = {}

    def process(self, query: str, mode: str = "llm") -> QueryProcessResult:
        """Process user query according to mode: 'llm', 'glossary', or 'none'."""
        cleaned = " ".join(query.strip().split())
        matches = extract_glossary_matches(cleaned)
        matched_labels = [f"{vi} -> {en}" for vi, en in matches if en != "chess"]
        unambiguous_hints = [
            f"{vi} -> {en}"
            for vi, en in matches
            if en != "chess" and vi.lower() not in AMBIGUOUS_EVERYDAY_VI_TERMS
        ]

        if mode == "none" or looks_like_english(cleaned):
            return QueryProcessResult(
                original_query=cleaned,
                translated_query=cleaned,
                expanded_terms="",
                matched_glossary_terms=matched_labels,
                used_llm=False,
            )

        if mode == "glossary" or not self.llm_client or not self.llm_client.is_configured:
            translated = glossary_translate_fallback(cleaned, matches)
            return QueryProcessResult(
                original_query=cleaned,
                translated_query=translated,
                expanded_terms="",
                matched_glossary_terms=matched_labels,
                used_llm=False,
            )

        # Return cached faithful translation + expansion for repeated queries (0ms, 0 API calls)
        cache_key = cleaned.lower()
        if cache_key in self._cache:
            cached_trans, cached_exp = self._cache[cache_key]
            return QueryProcessResult(
                original_query=cleaned,
                translated_query=cached_trans,
                expanded_terms=cached_exp,
                matched_glossary_terms=unambiguous_hints,
                used_llm=True,
            )

        # Always translate the FULL natural-language question via LLM. Pass ONLY unambiguous
        # multi-word FIDE terms as hints so everyday non-chess words ("con ngựa kêu", "có tốt không")
        # are NEVER hijacked into fake chess queries.
        glossary_hint = (
            "\nOptional FIDE terminology hints (apply ONLY if the question is about chess): "
            + "; ".join(unambiguous_hints)
            if unambiguous_hints
            else ""
        )
        user_prompt = f"Vietnamese question: {cleaned}{glossary_hint}\nJSON output:"

        try:
            resp = self.llm_client.chat(
                system_prompt=QUERY_TRANSLATION_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=160,
            )
            translated, expanded = parse_translation_response(resp.content)
            if translated:
                self._cache[cache_key] = (translated, expanded)
                return QueryProcessResult(
                    original_query=cleaned,
                    translated_query=translated,
                    expanded_terms=expanded,
                    matched_glossary_terms=unambiguous_hints,
                    used_llm=True,
                )
        except Exception as exc:
            logger.warning("LLM query translation failed (%s); falling back to glossary.", exc)

        fallback = glossary_translate_fallback(cleaned, matches)
        return QueryProcessResult(
            original_query=cleaned,
            translated_query=fallback,
            expanded_terms="",
            matched_glossary_terms=matched_labels,
            used_llm=False,
        )
