"""Cross-lingual Vietnamese -> English FIDE query processor."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from src.generation.llm_client import OpenRouterClient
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
    ("bao nhiêu", "how many number of pieces initial position at the beginning of the game"),
    ("số lượng", "how many number of pieces initial position at the beginning of the game"),
    ("mấy quân", "how many number of pieces initial position at the beginning of the game"),
    ("mấy con", "how many number of pieces initial position at the beginning of the game"),
    ("vị trí ban đầu", "initial position of the pieces"),
    ("ký hiệu", "symbol abbreviation notation"),
    ("di chuyển", "moves of the pieces movement"),
    ("cách đi", "moves of the pieces movement"),
    ("đi như nào", "moves of the pieces movement"),
    ("đi như thế nào", "moves of the pieces movement"),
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
    """Output of query translation and chess glossary matching."""

    original_query: str
    translated_query: str
    matched_glossary_terms: list[str]
    used_llm: bool = False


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


GENERIC_SINGLE_TERMS: frozenset[str] = frozenset(
    {
        "chess",
        "king",
        "queen",
        "rook",
        "bishop",
        "knight",
        "pawn",
        "white",
        "black",
        "arbiter",
    }
)
# Intent modifiers only expand when paired with at least one chess piece/board/rule term
INTENT_MODIFIER_TERMS: frozenset[str] = frozenset(
    {
        "how many number of pieces initial position at the beginning of the game",
        "moves of the pieces movement",
        "symbol abbreviation notation",
    }
)


def glossary_translate_fallback(query: str, matches: list[tuple[str, str]]) -> str:
    """Deterministic fallback query translation using Article references + FIDE glossary."""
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

    # Ignore generic "chess" and bare intent modifiers ("bao nhiêu") when no chess entity/rule matched,
    # so out-of-domain questions like "Giá vé cờ vua bao nhiêu tiền?" aren't turned into chess rules.
    chess_entity_matches = [
        (vi, en)
        for vi, en in matches
        if en != "chess" and en not in INTENT_MODIFIER_TERMS
    ]
    if not chess_entity_matches and not parts:
        return query.strip()

    for _, en_term in matches:
        if en_term == "chess":
            continue
        parts.append(en_term)

    # Preserve any English parenthetical terms already written by the user (e.g., "(dead position)")
    paren_en = re.findall(r"\(([A-Za-z0-9\-\s]{3,40})\)", query)
    for term in paren_en:
        cleaned_term = term.strip()
        if cleaned_term.lower() not in " ".join(parts).lower():
            parts.append(cleaned_term)

    return " ".join(parts)


class QueryProcessor:
    """Translates Vietnamese chess questions into English FIDE search queries."""

    def __init__(self, llm_client: OpenRouterClient | None = None) -> None:
        self.llm_client = llm_client

    def process(self, query: str, mode: str = "llm") -> QueryProcessResult:
        """Process user query according to mode: 'llm', 'glossary', or 'none'."""
        cleaned = " ".join(query.strip().split())
        matches = extract_glossary_matches(cleaned)
        matched_labels = [f"{vi} -> {en}" for vi, en in matches]

        if mode == "none" or looks_like_english(cleaned):
            return QueryProcessResult(
                original_query=cleaned,
                translated_query=cleaned,
                matched_glossary_terms=matched_labels,
                used_llm=False,
            )

        if mode == "glossary" or not self.llm_client or not self.llm_client.is_configured:
            translated = glossary_translate_fallback(cleaned, matches)
            return QueryProcessResult(
                original_query=cleaned,
                translated_query=translated,
                matched_glossary_terms=matched_labels,
                used_llm=False,
            )

        # Smart quota-saving shortcut: use deterministic local FIDE translation ONLY when we have
        # at least one real chess entity/rule AND rich intent coverage (explicit Article ref, >=2
        # matched terms, or a specific multi-word rule phrase).
        entity_matches = [
            (vi, en)
            for vi, en in matches
            if en != "chess" and en not in INTENT_MODIFIER_TERMS
        ]
        non_chess_matches = [(vi, en) for vi, en in matches if en != "chess"]
        has_article_ref = bool(
            re.search(
                r"(?:điều|article|khoản|phụ lục|appendix)\s+(?:[0-9]+(?:\.[0-9]+)*|[A-Z])",
                cleaned,
                flags=re.IGNORECASE,
            )
        )
        has_specific_rule = any(en not in GENERIC_SINGLE_TERMS for _, en in entity_matches)
        if has_article_ref or (
            entity_matches and (len(non_chess_matches) >= 2 or has_specific_rule)
        ):
            translated = glossary_translate_fallback(cleaned, matches)
            return QueryProcessResult(
                original_query=cleaned,
                translated_query=translated,
                matched_glossary_terms=matched_labels,
                used_llm=False,
            )

        glossary_hint = (
            "\nRelevant FIDE terminology hints: " + "; ".join(matched_labels)
            if matched_labels
            else ""
        )
        user_prompt = f"Vietnamese question: {cleaned}{glossary_hint}\nEnglish search query:"

        try:
            resp = self.llm_client.chat(
                system_prompt=QUERY_TRANSLATION_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=120,
            )
            translated = resp.content.splitlines()[0].strip().strip('"').strip("'")
            if translated:
                return QueryProcessResult(
                    original_query=cleaned,
                    translated_query=translated,
                    matched_glossary_terms=matched_labels,
                    used_llm=True,
                )
        except Exception as exc:
            logger.warning("LLM query translation failed (%s); falling back to glossary.", exc)

        fallback = glossary_translate_fallback(cleaned, matches)
        return QueryProcessResult(
            original_query=cleaned,
            translated_query=fallback,
            matched_glossary_terms=matched_labels,
            used_llm=False,
        )
