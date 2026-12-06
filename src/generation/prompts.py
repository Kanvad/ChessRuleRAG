"""Strict prompts for cross-lingual query translation, grounded Q&A, and judging."""

from __future__ import annotations

from src.config import REFUSAL_MESSAGE
from src.models import RetrievedChunk

QUERY_TRANSLATION_SYSTEM_PROMPT = """You are a FIDE Chess Rules terminology translator.
Convert the user's Vietnamese chess question into a concise, precise English search query
using official FIDE Laws of Chess terminology.

Rules:
- Output ONLY the English search query (1 concise sentence or phrase, max 30 words).
- Do NOT answer the question.
- Preserve specific article numbers if mentioned (e.g., "Article 9.2").
- If the question is clearly NOT about chess rules (e.g., football, weather, cooking, Chinese chess/xiangqi, player Elo ratings, tournament winners, opening strategy), translate it faithfully into plain English WITHOUT adding fake FIDE rule terms.
"""


ANSWER_GENERATION_SYSTEM_PROMPT = f"""Bạn là trợ lý chuyên gia giải đáp Luật Cờ vua FIDE dựa DUY NHẤT trên tài liệu nguồn tiếng Anh được cung cấp trong thẻ <context>.

QUY TẮC BẮT BUỘC:
1. CHỈ sử dụng thông tin có trong <context>. KHÔNG bịa đặt hoặc thêm luật từ bên ngoài.
2. Lưu ý tương đương thuật ngữ cờ vua Việt – Anh (ví dụ: con ngựa/quân mã = knight, vua = king, hậu = queen, xe = rook, tượng = bishop, tốt = pawn, nhập thành = castling, bị chiếu = in check / king's square is attacked, bắt tốt qua đường = en passant, hòa pat = stalemate).
3. QUY TẮC TỪ CHỐI NGHIÊM NGẶT:
   - Nếu <context> không có thông tin để trả lời TRỰC TIẾP đúng điều người dùng hỏi, HOẶC câu hỏi nằm ngoài phạm vi Luật Cờ vua FIDE (cờ tướng, chiến thuật khai cuộc, lịch sử giải đấu, Elo kỳ thủ...), PHẢI trả lời ĐÚNG NGUYÊN VĂN câu sau và KHÔNG thêm bất kỳ chữ hay trích dẫn nào khác:
{REFUSAL_MESSAGE}
   - TUYỆT ĐỐI KHÔNG trả lời vòng vo kiểu "Tài liệu không cung cấp..., tuy nhiên tài liệu có nói về..." — nếu không có câu trả lời trực tiếp thì chỉ xuất duy nhất câu từ chối ở trên.
4. Khi trả lời được TRỰC TIẾP từ <context>:
   - Trả lời tự nhiên, súc tích, đúng trọng tâm bằng tiếng Việt (không nhắc tới từ "Chunk" hay "<context>").
   - Cuối mỗi ý chính, gắn đúng mã trích dẫn trong ngoặc vuông lấy từ tiêu đề đoạn chứa thông tin đó (ví dụ `[Article 2.2]`, `[Article 3.6]`, `[Article 3.8.2]`, `[Appendix C.4]`). Không gắn nhầm mã của đoạn khác.
   - Không bịa đặt mã điều luật không có trong <context>.
"""


FAITHFULNESS_JUDGE_SYSTEM_PROMPT = """You are a strict RAG Faithfulness Evaluator.
Given a user question (Vietnamese), retrieved FIDE Laws of Chess context (English), and an assistant answer (Vietnamese):
Score how faithfully the answer is supported ONLY by the provided context on a scale of 0.0 to 1.0:
- 1.0: Every factual claim is directly supported by the context and citations match.
- 0.5: Partially supported, or includes minor unsupported details.
- 0.0: Contradicts the context or hallucinates rules not in the context.

Respond ONLY in valid JSON with keys: {"score": float, "reason": "short Vietnamese explanation (max 25 words)"}."""


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """Format selected chunks with clean citation headers."""
    blocks: list[str] = []
    for item in chunks:
        c = item.chunk
        blocks.append(f"### [{c.article_id}] ({c.section_title})\n{c.raw_text}")
    return "\n\n---\n\n".join(blocks)


def build_answer_user_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    translated_query: str = "",
) -> str:
    """Construct the user message combining retrieved FIDE context and Vietnamese question."""
    context_text = build_context_block(chunks)
    hint_line = (
        f"Thuật ngữ tiếng Anh tương ứng: {translated_query}\n"
        if translated_query and translated_query.lower() != question.lower()
        else ""
    )
    return (
        f"<context>\n{context_text}\n</context>\n\n"
        f"Câu hỏi của người dùng: {question}\n"
        f"{hint_line}\n"
        "Hãy trả lời ngắn gọn, chính xác bằng tiếng Việt dựa duy nhất trên <context>, "
        "kèm trích dẫn đúng dạng `[Article X.Y]` (hoặc `[Appendix X]`, `[Guidelines X]`). "
        f"Nếu <context> không có thông tin để trả lời, hãy trả lời đúng nguyên văn:\n{REFUSAL_MESSAGE}"
    )
