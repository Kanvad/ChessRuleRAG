# ♞ ChessRuleRAG — Chatbot Hỏi Đáp Luật Cờ Vua FIDE (Cross-lingual RAG)

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![Gradio](https://img.shields.io/badge/UI-Gradio%206-F97316)
![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini%20API-4285F4?logo=google&logoColor=white)
![CPU Only](https://img.shields.io/badge/Retrieval-100%25%20Local%20CPU-10B981)
![License](https://img.shields.io/badge/License-MIT-zinc)

**ChessRuleRAG** là chatbot **Gradio** hỏi đáp Luật Cờ vua bằng **tiếng Việt** dựa trực tiếp trên tài liệu gốc tiếng Anh **FIDE Laws of Chess (hiệu lực từ 01/01/2023)**. Hệ thống kết hợp **Hybrid Retrieval + Cross-Encoder Reranker chạy hoàn toàn trên CPU (~210 MB)** với **Google Gemini API**, đảm bảo mọi câu trả lời đều có **nguồn trích dẫn kiểm chứng được**, **từ chối tuyệt đối khi ngoài tài liệu**, và **minh bạch hóa toàn bộ quá trình truy xuất & đánh giá**.

---

## Giao diện Demo

### 1. Hỏi đáp có nguồn trích xuất, theo dõi truy xuất & đánh giá trực tiếp
![Demo Hỏi đáp Luật Cờ vua FIDE](docs/assets/demo_qa.png)

### 2. Cơ chế chống bịa đặt — Từ chối an toàn ở Tầng 1 (`LLM 0ms`)
![Demo Cơ chế từ chối câu hỏi ngoài tài liệu](docs/assets/demo_refusal.png)

### 3. Bảng Đánh giá Hệ thống (Offline Benchmark & Ablation Study)
![Demo Bảng đánh giá hệ thống](docs/assets/demo_benchmark.png)

---

## Tính năng chính

- **Cross-lingual RAG (Anh – Việt) & Controlled Query Expansion:** Dịch nguyên văn câu hỏi tiếng Việt sang tiếng Anh, chỉ mở rộng thêm từ khóa luật FIDE cho các câu hỏi tình huống nhiều chặng (*multi-hop*), đồng thời chặn nhiễu từ đồng âm đời thường (*"con ngựa kêu"*, *"ăn phở có tốt không"*).
- **Structure-Aware Chunking theo Điều/Khoản:** Phân tách văn bản *FIDE Laws of Chess 2023* thành **152 chunks** bảo toàn cấu trúc phân cấp `Article / Appendix / Guidelines / Glossary` và metadata.
- **Hybrid Search + Hybrid-Rerank Fusion nhẹ cho CPU:** Kết hợp Dense Search (`BAAI/bge-small-en-v1.5`, ~130 MB) + BM25 (`rank-bm25`) qua Dual-Query Weighted RRF và Reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`, ~80 MB) có chống trùng điều luật.
- **Trích xuất nguồn xác thực tự động (Citation Verification):** Gắn thẻ `[Article X.Y]` / `[Appendix X.Y]` kèm kiểm tra hậu kỳ phân cấp đối chiếu trực tiếp với các đoạn luật đã đưa vào ngữ cảnh.
- **Cơ chế từ chối 2 tầng chống bịa đặt:** Luôn trả lời đúng nguyên văn `"tui không biết thông tin này nó không có trong tài liệu"` khi câu hỏi ngoài miền hoặc thiếu dữ kiện:
  - **Tầng 1 (Retrieval Gate):** Lọc ngay khi `max(rerank_score) < -1.5` (0ms LLM).
  - **Tầng 2 (LLM Guardrail & Refusal Normalizer):** Bật `reasoning_effort="low"` cho suy luận đóng từ điều luật và chặn mọi dạng bịa đặt hoặc trả lời vòng vo.
- **Đánh giá 2 chế độ:** Hiển thị điểm đánh giá trực tiếp từng câu trên UI (*Online Eval*) và chạy benchmark tự động trên 45 câu Golden Dataset (*Offline Eval*).

---

## Tech Stack

| Thành phần | Công nghệ |
| :--- | :--- |
| **LLM** | Google Gemini API (`gemini-2.5-flash` + fallback `gemini-2.5-flash-lite`, `gemini-2.0-flash`) qua `openai` SDK |
| **Embedding (CPU)** | `BAAI/bge-small-en-v1.5` (`sentence-transformers`) |
| **Vector & Sparse Search** | `ChromaDB` (persistent local) + `rank-bm25` (Weighted RRF) |
| **Reranker (CPU)** | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **Document Parsing** | `BeautifulSoup4` (FIDE Handbook HTML) + `PyMuPDF` (PDF) |
| **Giao diện & Test** | `Gradio 6` (`gr.Blocks`), `pytest` |

---

## Yêu cầu hệ thống (Prerequisites)

- **Python:** 3.11 hoặc 3.12
- **Phần cứng:** Chạy hoàn toàn trên **CPU** (không cần GPU), cần tối thiểu ~2 GB RAM trống và ~1.5 GB dung lượng đĩa (đã kiểm thử mượt trên `Intel Core i5-7200U`, 8 GB RAM).
- **API Key:** Google Gemini API key miễn phí tại [Google AI Studio](https://aistudio.google.com/apikey).

---

## Hướng dẫn Cài đặt & Chạy

### 1. Clone repo & cài đặt thư viện (bản CPU-only)

**Cách A — Dùng `uv` (khuyên dùng, cài nhanh):**
```bash
git clone <repo-url>
cd ChessRuleRAG

uv venv --python 3.12 .venv
source .venv/bin/activate

# Cài PyTorch bản CPU (~200MB thay vì bản CUDA ~2.5GB)
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -r requirements.txt
```

**Cách B — Dùng `venv` + `pip` chuẩn:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate

pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
```

### 2. Cấu hình biến môi trường (`.env`)

```bash
cp .env.example .env
```

Mở `.env` và điền `GEMINI_API_KEY`:

| Biến môi trường | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(bắt buộc)* | API key lấy miễn phí từ [Google AI Studio](https://aistudio.google.com/apikey) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Model chính (tự động fallback khi gặp `429`) |
| `LLM_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` | Endpoint tương thích OpenAI (có thể trỏ sang Groq / Ollama) |
| `ENABLE_ONLINE_LLM_JUDGE` | `false` | Bật `true` nếu muốn dùng LLM chấm thêm Faithfulness từng lượt |

### 3. Tải tài liệu FIDE & lập chỉ mục (ChromaDB + BM25)

```bash
python scripts/build_index.py
```

### 4. Khởi chạy giao diện Gradio

```bash
python ui/app.py
```

Mở trình duyệt tại **`http://127.0.0.1:7860`**.

### 5. Chạy Benchmark & Kiểm thử (tùy chọn)

```bash
# Chạy Offline Ablation Study 4 cấu hình trên 45 câu Golden Dataset (chạy local CPU)
python scripts/run_benchmark.py

# Hoặc chạy kèm đánh giá End-to-End qua Gemini API
python scripts/run_benchmark.py --llm-translate --e2e --max-e2e 15

# Chạy bộ kiểm thử đơn vị (11 tests)
pytest -v
```

---

## Kết quả Benchmark (45 câu Golden Dataset)

Đo thực nghiệm trên CPU với bộ [golden_dataset.jsonl](data/eval/golden_dataset.jsonl) gồm **30 câu Luật Cờ vua FIDE** và **15 câu ngoài tài liệu / câu bẫy** (Elo Magnus Carlsen, khai cuộc Sicilian, vô địch thế giới 2024, cờ tướng...):

| Cấu hình | Hit@5 | MRR@5 | Recall@5 | Refusal F1 | False Refusal | Avg Retrieval |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Baseline (Vector thuần, không dịch) | 30.0% | 0.212 | 28.3% | 0.0% | 0.0% | 78 ms |
| 2. + Dịch & Chuẩn hóa thuật ngữ FIDE | 90.0% | 0.794 | 85.0% | 0.0% | 0.0% | 36 ms |
| 3. + Hybrid Search (BM25 + RRF) | 96.7% | 0.806 | 93.3% | 0.0% | 0.0% | 39 ms |
| **4. Full Pipeline (+ Reranker & Gate)** | **96.7%** | **0.821** | **95.0%** | **100.0%** | **0.0%** | **~1.0 s** |

- **Biên phân tách ngưỡng Rerank:** Câu trong luật (`min +1.74`, `median +5.34`) vs Câu ngoài tài liệu (`median -11.13`, `max -7.84`) → ngưỡng `-1.5` đạt **Refusal F1 = 100%** và **0% từ chối nhầm**.

---

## Cấu trúc Thư mục & Tài liệu Kiến trúc

```text
ChessRuleRAG/
├── data/
│   ├── raw/                  # Tài liệu gốc FIDE Laws of Chess 2023 (HTML/PDF)
│   └── eval/                 # Golden Dataset (45 câu), adversarial_prompts.md (30 câu) & benchmark
├── docs/
│   ├── ARCHITECTURE.md       # Tài liệu kiến trúc chi tiết kèm sơ đồ Mermaid
│   └── assets/               # Ảnh chụp màn hình demo giao diện
├── src/
│   ├── config.py             # Cấu hình tập trung & tham số RAG
│   ├── models.py             # Schema dữ liệu & PipelineTrace
│   ├── pipeline.py           # Luồng RAG đầu-cuối (ChessRAGPipeline)
│   ├── ingestion/            # Parser, Structure-Aware Chunker, ChromaDB Indexer
│   ├── retrieval/            # QueryProcessor, HybridRetriever, CrossEncoderReranker
│   ├── generation/           # GeminiClient, Prompts, GroundedGenerator & Citation Verifier
│   └── evaluation/           # OnlineEvaluator, Offline Benchmark & Metrics
├── ui/                       # Giao diện Gradio tối giản 2 Tabs
├── scripts/                  # download_data.py, build_index.py, run_benchmark.py
└── tests/                    # Unit tests & UI formatter tests
```

Xem chi tiết sơ đồ kiến trúc, luồng tuần tự và các bài học xử lý edge cases tại **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## Nguồn Dữ liệu & Giấy phép

- **Nguồn dữ liệu luật cờ vua:** *FIDE Laws of Chess taking effect from 1 January 2023* — [FIDE Official Handbook (Chapter E012023)](https://handbook.fide.com/chapter/E012023).
- **Giấy phép mã nguồn:** Phát hành theo giấy phép [MIT License](LICENSE).
