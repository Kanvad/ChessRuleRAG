# ChessRuleRAG — Chatbot Hỏi Đáp Luật Cờ Vua FIDE (Cross-lingual RAG)

Chatbot **Gradio** hỏi đáp Luật Cờ vua bằng **tiếng Việt** dựa trên tài liệu gốc tiếng Anh **FIDE Laws of Chess (hiệu lực từ 01/01/2023)**, sử dụng **Google Gemini API** (`gemini-2.5-flash`) kết hợp **Hybrid Retrieval + Cross-Encoder Reranker chạy 100% trên CPU**.

## Tính năng chính

- **Cross-lingual RAG (Anh – Việt):** Tự động dịch & chuẩn hóa thuật ngữ cờ vua FIDE (ví dụ: *bắt tốt qua đường* -> `en passant`, *hòa pat* -> `stalemate`, *nhập thành* -> `castling`) trước khi truy xuất.
- **Chunking theo cấu trúc Điều/Khoản:** Tách văn bản luật FIDE thành **152 chunks** giữ nguyên cấp bậc `Article / Appendix / Guidelines / Glossary` và metadata.
- **Hybrid Search + Reranking nhẹ cho CPU:** Kết hợp Dense Search (`BAAI/bge-small-en-v1.5`, ~130MB) + BM25 (`rank-bm25`) qua Reciprocal Rank Fusion (RRF) và Reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`, ~80MB).
- **Trích xuất nguồn minh bạch:** Câu trả lời gắn thẻ trích dẫn cụ thể `[Article X.Y]` kèm kiểm tra tự động xem trích dẫn có thực sự thuộc ngữ cảnh truy xuất hay không.
- **Cơ chế từ chối 2 tầng chống bịa đặt:** Trả lời đúng nguyên văn:
  > `"tui không biết thông tin này nó không có trong tài liệu"`
  - **Tầng 1 (Retrieval Gate):** Lọc ngay các câu ngoài miền khi điểm Rerank dưới ngưỡng đã hiệu chỉnh (không tốn lượt gọi LLM).
  - **Tầng 2 (LLM Strict Grounding):** Ép LLM chỉ trả lời từ `<context>` cho các câu hỏi "bẫy" gần miền.
- **Giao diện Gradio tối giản 2 Tab:**
  - **Tab 1 — Hỏi đáp:** Khung chat + bảng theo dõi quá trình truy xuất + thẻ đánh giá trực tiếp (Online Eval).
  - **Tab 2 — Đánh giá hệ thống:** Bảng so sánh thực nghiệm (Ablation Study) & chi tiết 45 câu hỏi Golden Dataset.

## Hướng dẫn cài đặt & chạy (CPU-only)

### 1. Tạo môi trường & cài đặt thư viện

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate

# Cài PyTorch bản CPU (nhẹ ~200MB thay vì bản CUDA ~2.5GB)
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -r requirements.txt
```

### 2. Cấu hình Google Gemini API Key (miễn phí)

```bash
cp .env.example .env
# Mở .env và điền GEMINI_API_KEY lấy từ https://aistudio.google.com/apikey
```

### 3. Tải tài liệu FIDE & tạo Vector Index

```bash
python scripts/build_index.py
```

### 4. Chạy Benchmark đánh giá hệ thống (tùy chọn)

```bash
# Chạy Ablation Study 4 cấu hình trên 45 câu Golden Dataset (chạy local CPU)
python scripts/run_benchmark.py

# Hoặc chạy kèm đánh giá End-to-End qua Gemini API
python scripts/run_benchmark.py --llm-translate --e2e --max-e2e 15
```

### 5. Khởi chạy giao diện Gradio

```bash
python ui/app.py
```

Mở trình duyệt tại `http://127.0.0.1:7860`.

## Kết quả Benchmark (45 câu Golden Dataset: 30 trong luật FIDE + 15 ngoài tài liệu)

Đo thực nghiệm trên CPU với bộ câu hỏi `data/eval/golden_dataset.jsonl` (gồm 30 câu hỏi Luật Cờ vua FIDE + 15 câu ngoài lề & câu bẫy gần miền như Elo Magnus Carlsen, khai cuộc Sicilian, vô địch thế giới 2024, cờ tướng):

| Cấu hình | Hit@5 | MRR@5 | Recall@5 | Refusal F1 | False Refusal | Avg Retrieval (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Baseline (Vector thuần, không dịch) | 30.0% | 0.212 | 28.3% | 0.0% | 0.0% | 78 ms |
| 2. + Dịch & Chuẩn hóa thuật ngữ FIDE | 90.0% | 0.794 | 85.0% | 0.0% | 0.0% | 36 ms |
| 3. + Hybrid Search (BM25 + RRF) | 96.7% | 0.806 | 93.3% | 0.0% | 0.0% | 39 ms |
| **4. Full Pipeline (+ Reranker & Gate)** | **96.7%** | **0.821** | **95.0%** | **100.0%** | **0.0%** | **~1.0 s** |

- **Phân tách ngưỡng từ chối (Reranker Logit):** Trong luật (min `+1.74`, median `+5.34`) vs Ngoài tài liệu (median `-11.13`, max `-7.84`) -> ngưỡng mặc định `-1.5` đạt **Refusal F1 = 100%**, **0% từ chối nhầm**.

## Tài liệu kiến trúc

Xem chi tiết sơ đồ kiến trúc, luồng xử lý, thiết kế từng phân hệ và các edge cases đã giải quyết tại [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Kiểm thử

```bash
pytest -v
```
