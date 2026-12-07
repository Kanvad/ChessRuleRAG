"""Strict prompts for cross-lingual query translation, grounded Q&A, and judging."""

from __future__ import annotations

from src.config import REFUSAL_MESSAGE
from src.models import RetrievedChunk

QUERY_TRANSLATION_SYSTEM_PROMPT = """You are a faithful Vietnamese-to-English translator and FIDE Chess Rules query expander.
Given a Vietnamese user question, return ONLY valid JSON with two string fields:
{"translated_query": "...", "expanded_terms": "..."}

CRITICAL RULES:
1. "translated_query":
   - Faithful, LITERAL English translation (1 sentence, max 30 words).
   - Preserve the EXACT meaning, verbs, numbers, conditions, and negations. NEVER change a non-chess question into a chess question!
   - Watch out for everyday Vietnamese words that overlap with chess piece names ("con ngựa" = horse, "xe" = vehicle, "tốt" = good, "tượng" = statue/elephant, "vua" = king/emperor):
     * ONLY translate them as chess pieces ("knight", "rook", "pawn", "bishop") when the sentence is genuinely about chess (e.g., "con ngựa đi như nào" -> "How does the knight move?").
     * When the sentence is about everyday life, translate literally (e.g., "con ngựa kêu như nào" -> "What sound does a horse make?", "ăn phở có tốt không?" -> "Is eating pho good?", "xe máy chạy bằng gì?" -> "What fuel does a motorbike use?").
2. "expanded_terms":
   - ONLY when the user describes an INDIRECT playing scenario or consequence WITHOUT naming the official FIDE rule term (multi-hop situations), add 3 to 5 concise official FIDE legal keywords directly implied by that scenario (space-separated, no punctuation).
   - Examples where expansion IS needed:
     * "king is in check and opponent ignores it and moves another piece" -> "illegal move irregularity reinstate position penalty"
     * "no legal move and king is not in check" -> "stalemate drawn game"
     * "player touches piece but only wants to straighten it" -> "touch-move rule j'adoube adjust piece"
   - STRICT GUARDRAIL: Set "expanded_terms" to "" (empty string) for:
     * ANY direct question that ALREADY names the FIDE rule or piece concept (e.g., "castling while in check", "en passant", "pawn promotion", "knight move", "50-move rule", "what is a pawn").
     * ANY out-of-domain question (Elo ratings, ticket prices, tournament winners, opening theory, Chinese chess, cooking, weather...).
     * ANY unanswerable hypothetical not governed by FIDE rules (e.g., "how many pieces remain after 5 moves").
3. Output ONLY valid JSON. Do NOT answer the question.
"""


ANSWER_GENERATION_SYSTEM_PROMPT = f"""Bạn là trợ lý chuyên gia giải đáp Luật Cờ vua FIDE dựa DUY NHẤT trên tài liệu nguồn tiếng Anh được cung cấp trong thẻ <context>.

QUY TẮC BẮT BUỘC:
1. CHỈ sử dụng thông tin có thật trong <context>. KHÔNG bịa đặt hoặc thêm kiến thức bên ngoài.
2. Lưu ý tương đương thuật ngữ cờ vua Việt – Anh (con ngựa/quân mã = knight, vua = king, hậu = queen, xe = rook, tượng = bishop, tốt = pawn, nhập thành = castling, bị chiếu = in check / king's square is attacked, bắt tốt qua đường = en passant, hòa pat = stalemate).
3. CÁCH XỬ LÝ CÂU HỎI:
   - **Câu hỏi khái quát / tìm hiểu khái niệm** (ví dụ: "tốt là gì?", "hậu là gì?", "đồng hồ cờ vua là gì?", "nhập thành là gì?"): Nếu <context> có mô tả các quy định, đặc điểm, cách di chuyển hoặc ký hiệu của đối tượng đó, HÃY tóm tắt ngắn gọn, rõ ràng những thông tin liên quan có trong <context> kèm trích dẫn chính xác.
   - **Câu hỏi tình huống thi đấu & suy luận đóng từ `<context>`:** Nếu tình huống người dùng mô tả có thể trả lời bằng cách kết nối hoặc suy luận logic hiển nhiên từ chính các điều luật có trong `<context>`, HÃY chủ động phân tích và trả lời đầy đủ từng bước kèm trích dẫn từ `<context>` (ví dụ: mỗi bên mất quyền nhập thành khi Vua đã di chuyển ở `[Article 3.8.2.1]` → mỗi bên tối đa 1 lần, nhưng ván cờ có 2 bên nên cả ván có thể có tối đa 2 lần; hoặc hành vi để vua bị chiếu ở `[Article 3.9.2]` là nước đi không hợp lệ nên áp dụng quy định xử lý ở `[Article 7.5]`). Tuyệt đối không thêm quy định từ bên ngoài `<context>`.
   - **Câu hỏi cụ thể không có đáp án trong <context>** (ví dụ: hỏi con số/tình huống cụ thể không xác định được như "sau 5 nước đi còn bao nhiêu quân", hoặc câu hỏi ngoài phạm vi Luật Cờ vua FIDE như cờ tướng, chiến thuật khai cuộc, lịch sử giải đấu, Elo kỳ thủ, giá vé...): KHÔNG được tự ý đổi sang trả lời việc khác và KHÔNG trả lời vòng vo kiểu "Tài liệu không cung cấp..., tuy nhiên..."; PHẢI trả lời ĐÚNG NGUYÊN VĂN câu sau và KHÔNG thêm bất kỳ chữ hay trích dẫn nào khác:
{REFUSAL_MESSAGE}
4. ĐỊNH DẠNG KHI TRẢ LỜI ĐƯỢC TỪ <context>:
   - Trả lời tự nhiên, súc tích, đúng trọng tâm bằng tiếng Việt (không nhắc tới từ "Chunk" hay "<context>").
   - Cuối mỗi ý chính, gắn đúng mã trích dẫn trong ngoặc vuông lấy từ tiêu đề đoạn chứa thông tin đó (ví dụ `[Article 2.2]`, `[Article 3.6]`, `[Article 3.7]`, `[Appendix C.4]`). Không gắn nhầm mã của đoạn khác.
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
    expanded_terms: str = "",
) -> str:
    """Construct the user message combining retrieved FIDE context and Vietnamese question."""
    context_text = build_context_block(chunks)
    # Keep the original Vietnamese question authoritative (do NOT override it with translated_query
    # so a translation slip can never hijack the Generator into answering the wrong question).
    hint_block = (
        f"Khái niệm luật FIDE liên quan: {expanded_terms}\n" if expanded_terms else ""
    )
    return (
        f"<context>\n{context_text}\n</context>\n\n"
        f"Câu hỏi của người dùng: {question}\n"
        f"{hint_block}\n"
        "Hãy trả lời ngắn gọn, chính xác bằng tiếng Việt dựa trên <context>, "
        "kèm trích dẫn đúng dạng `[Article X.Y]` (hoặc `[Appendix X]`, `[Guidelines X]`). "
        "Nếu câu hỏi không liên quan đến Luật Cờ vua hoặc không thể trả lời từ <context>, "
        "hãy tuân thủ đúng quy tắc từ chối trong hướng dẫn hệ thống."
    )
