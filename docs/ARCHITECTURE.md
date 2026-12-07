# Kiến trúc Hệ thống — ChessRuleRAG

Tài liệu này mô tả chi tiết kiến trúc, luồng dữ liệu, thiết kế các phân hệ và các quyết định kỹ thuật của **ChessRuleRAG** — hệ thống Chatbot hỏi đáp Luật Cờ vua FIDE (Cross-lingual RAG Anh–Việt) chạy tối ưu trên **CPU** kết hợp **Google Gemini API** và giao diện **Gradio** tối giản.

---

## 1. Mục tiêu thiết kế

Hệ thống được thiết kế để thỏa mãn đồng thời 5 yêu cầu cốt lõi:

1. **Cross-lingual RAG (Tài liệu tiếng Anh — Hỏi đáp tiếng Việt):** Khai thác trực tiếp bản gốc chính thức *FIDE Laws of Chess (hiệu lực từ 01/01/2023)* mà không phụ thuộc bản dịch thủ công.
2. **Trích xuất nguồn xác thực được (Verifiable Citations):** Mọi câu trả lời đều gắn thẻ trích dẫn cụ thể tới Điều/Khoản (`[Article 3.8.2.2]`, `[Appendix C.4]`, `[Guidelines II.3.1]`) và được kiểm tra hậu kỳ tự động đối chiếu với ngữ cảnh truy xuất.
3. **Chống bịa đặt tuyệt đối với cơ chế từ chối 2 tầng (2-Layer Refusal):** Khi thông tin không có trong tài liệu hoặc ngoài miền Luật Cờ vua, trả về đúng nguyên văn:
   > `"tui không biết thông tin này nó không có trong tài liệu"`
4. **Minh bạch hóa truy xuất & Đánh giá 2 chế độ (Observability + Evaluation):** Hiển thị trực tiếp toàn bộ quá trình truy xuất & chỉ số đánh giá từng câu trên UI (Online Eval), đồng thời đo hiệu năng định lượng qua Golden Dataset & Ablation Study (Offline Eval).
5. **Tối ưu phần cứng CPU-only (~210 MB model local):** Toàn bộ tầng Embedding, BM25 và Reranker chạy cục bộ không cần GPU, tổng thời gian phản hồi trung bình ~2–4 giây/câu.

---

## 2. Sơ đồ Kiến trúc Tổng thể

```mermaid
flowchart TD
    subgraph OFF["1. Offline Ingestion Pipeline"]
        RAW["FIDE Laws of Chess 2023 (HTML / PDF)"] --> PARSE["Document Parser (BeautifulSoup / PyMuPDF)"]
        PARSE --> CHUNK["Structure-Aware Chunker (152 Chunks theo Điều/Khoản)"]
        CHUNK --> EMB["BGE-small-en-v1.5 (CPU, ~130MB)"]
        EMB --> CHROMA["ChromaDB Persistent Vectorstore"]
        CHUNK --> JSON["fide_chunks.json (BM25 Corpus)"]
    end

    subgraph ON["2. Online Cross-lingual RAG Pipeline"]
        U["Câu hỏi người dùng (Tiếng Việt)"] --> QP["QueryProcessor (Gemini: Dịch + Controlled Expansion)"]
        QP -->|"Truy vấn gốc EN"| DENSE["Dense Search (ChromaDB + BGE)"]
        QP -->|"Truy vấn gốc + Mở rộng"| SPARSE["Sparse Search (BM25Okapi)"]
        DENSE --> RRF["Dual-Query Weighted RRF (0.65 Dense + 0.35 BM25)"]
        SPARSE --> RRF
        RRF -->|"Top-12 Ứng viên"| RR["CPU Cross-Encoder Reranker (ms-marco-MiniLM, ~80MB)"]

        RR --> GATE{"Layer-1 Refusal Gate: max(rerank_score) >= -1.5?"}
        GATE -->|"Không đạt (Ngoài miền)"| REF1["Từ chối ngay (0ms LLM): 'tui không biết...'"]
        GATE -->|"Đạt (Trong miền)"| FUSE["Hybrid-Rerank Fusion + Deduplicate Top-5"]

        FUSE --> GEN["Grounded Generator (Gemini reasoning_effort=low)"]
        GEN --> NORM{"Layer-2 Guardrail & Refusal Normalizer"}
        NORM -->|"Thiếu thông tin / Câu bẫy"| REF2["Chuẩn hóa về: 'tui không biết...'"]
        NORM -->|"Trả lời được từ ngữ cảnh"| CITE["Citation Verifier (Kiểm tra phân cấp Article/Appendix)"]

        REF1 --> EVAL["Online Evaluator (Confidence, Citation, Groundedness, Latency)"]
        REF2 --> EVAL
        CITE --> EVAL
        EVAL --> UI["Gradio UI (2 Tabs: Hỏi đáp + Đánh giá hệ thống)"]
    end

    CHROMA -.-> DENSE
    JSON -.-> SPARSE
```

---

## 3. Luồng tuần tự một lượt hỏi đáp (Sequence Flow)

```mermaid
sequenceDiagram
    actor User as Người dùng
    participant UI as Gradio UI (ui/app.py)
    participant Pipe as ChessRAGPipeline
    participant QP as QueryProcessor
    participant Ret as HybridRetriever + Reranker (CPU)
    participant LLM as GeminiClient (Gemini 2.5 Flash)
    participant Eval as OnlineEvaluator

    User->>UI: Gửi câu hỏi tiếng Việt
    UI->>Pipe: ask(question)
    Pipe->>QP: process(question, mode="llm")
    QP->>LLM: Dịch sát nghĩa + Controlled Expansion (reasoning_effort="none")
    LLM-->>QP: JSON {translated_query, expanded_terms}
    QP-->>Pipe: QueryProcessResult (có RAM cache)

    Pipe->>Ret: Dual-Query Hybrid Search (ChromaDB + BM25 + RRF)
    Ret-->>Pipe: Top-12 ứng viên
    Pipe->>Ret: Cross-Encoder Rerank + Layer-1 Gate (max >= -1.5)

    alt max_rerank_score < -1.5 (Ngoài miền)
        Ret-->>Pipe: selected_chunks = []
        Pipe->>Eval: Đánh giá từ chối Tầng 1
    else Đạt ngưỡng Layer-1
        Ret-->>Pipe: Top-5 chunks (Hybrid-Rerank Fusion + Unique Article)
        Pipe->>LLM: Sinh câu trả lời tiếng Việt (reasoning_effort="low")
        LLM-->>Pipe: Câu trả lời + trích dẫn [Article X.Y]
        Pipe->>Eval: Kiểm tra Citation + Confidence + Groundedness
    end

    Eval-->>Pipe: OnlineEvalResult
    Pipe-->>UI: PipelineTrace đầy đủ
    UI-->>User: Hiển thị Chat + 3 Card Truy xuất & Đánh giá
```

---

## 4. Chi tiết các Phân hệ (Modules)

### 4.1. Cấu hình & Mô hình dữ liệu (`src/config.py`, `src/models.py`)
- **`Settings` (`src/config.py`):** Quản lý tập trung toàn bộ đường dẫn, khóa API (`GEMINI_API_KEY`, `GEMINI_MODEL`, `LLM_BASE_URL`), danh sách model dự phòng (`gemini-2.5-flash` → `gemini-2.5-flash-lite` → `gemini-2.0-flash`) và siêu tham số truy xuất (`dense_top_k=12`, `bm25_top_k=12`, `rerank_candidates=12`, `final_top_k=5`, `rerank_threshold=-1.5`).
- **Trace Object (`src/models.py`):** Định nghĩa các dataclass bất biến/có cấu trúc (`RuleChunk`, `RetrievedChunk`, `LatencyBreakdown`, `OnlineEvalResult`, `PipelineTrace`) để toàn bộ luồng RAG hoàn toàn quan sát được (*observable*).

### 4.2. Thu thập & Phân tách Tài liệu theo Cấu trúc (`src/ingestion/`)
- **`scripts/download_data.py`:** Tải trực tiếp bản chính thức *FIDE Laws of Chess 2023* từ `https://handbook.fide.com/chapter/E012023` vào `data/raw/`.
- **`src/ingestion/parser.py`:** Hỗ trợ cả **HTML chính thức của FIDE Handbook** (khai thác đúng thẻ phân cấp `HBLevel1/2/3/4` và bảng `Glossary`) lẫn file **PDF** người dùng tự thêm vào (`pymupdf`).
- **`src/ingestion/chunker.py`:** Áp dụng **Structure-Aware / Hierarchical Chunking** thay vì cắt cố định theo số ký tự:
  - Giữ trọn vẹn từng Điều/Khoản con (VD: `Article 3.7` gồm cả di chuyển, bắt tốt qua đường `3.7.3.1–3.7.3.2` và phong cấp `3.7.3.3–3.7.3.5`; `Article 3.8` giữ trọn toàn bộ điều kiện mất quyền và ngăn tạm thời nhập thành).
  - Bơm ngữ cảnh tiêu đề cha vào đầu mỗi chunk (`[Article 3: The Moves of the Pieces | Article 3.8]`).
  - Tự động tách các điều luật không có tiêu đề cấp 2 (như `Article 5.1` và `Article 5.2`) và chia nhỏ an toàn các mục quá 1.800 ký tự theo ranh giới khoản con.
  - Kết quả: **152 chunks** sạch, độ dài trung vị ~310 ký tự (vừa gọn cửa sổ 512 token của `bge-small-en-v1.5`).
- **`src/ingestion/indexer.py`:** Tạo vector index bền vững trong **ChromaDB** (khoảng cách cosine, chuẩn hóa vector) và xuất `data/processed/fide_chunks.json` cho BM25.

### 4.3. Xử lý Truy vấn Song ngữ & Mở rộng có Kiểm soát (`src/retrieval/query_processor.py`)
- **Dịch nguyên văn + Controlled Query Expansion (trong 1 lần gọi LLM):**
  - Trả về JSON `{"translated_query", "expanded_terms"}` với `reasoning_effort="none"` (~0.6–0.9s) và lưu cache trong RAM cho câu hỏi lặp lại.
  - `expanded_terms` **chỉ được sinh** cho các tình huống luật cờ gián tiếp/nhiều chặng (VD: *"vua bị chiếu nhưng đối thủ không nhận ra và tiếp tục đánh"* → `illegal move irregularity reinstate position penalty`), và **bắt buộc rỗng `""`** với câu ngoài miền hoặc câu đã chứa sẵn thuật ngữ FIDE chuẩn.
- **Chống nhiễu từ đồng âm đời thường (`AMBIGUOUS_EVERYDAY_VI_TERMS`):** Không ép gợi ý từ điển cờ vua cho các từ tiếng Việt đa nghĩa (`con ngựa`, `xe`, `tốt`, `tượng`, `vua`, `hậu`, `điện thoại`...) để tránh biến câu đời thường (VD: *"con ngựa kêu như nào"*, *"ăn phở có tốt không?"*) thành truy vấn cờ vua giả.

### 4.4. Truy xuất Lai & Xếp hạng trên CPU (`src/retrieval/hybrid_retriever.py`, `reranker.py`)
- **Hybrid Search (Dense + BM25 + Weighted RRF):**
  - *Dense Search:* `BAAI/bge-small-en-v1.5` (~130 MB, CPU), dùng tiền tố truy vấn bất đối xứng của BGE (`Represent this sentence for searching relevant passages: `).
  - *Sparse Search:* `BM25Okapi` với bộ tách từ giữ nguyên mã điều luật có dấu chấm (VD: `3.8.2`, `9.2.1`, `A.5.2`).
  - *Dual-Query Weighted RRF:* Trọng số `0.65` Dense + `0.35` BM25; khi có `expanded_terms`, tìm song song trên cả truy vấn gốc lẫn truy vấn mở rộng rồi hợp nhất để điều luật chính không bị đẩy rớt.
- **CPU Cross-Encoder Reranker + Layer-1 Refusal Gate (`reranker.py`):**
  - Dùng `cross-encoder/ms-marco-MiniLM-L-6-v2` (~80 MB, CPU) chấm điểm Top-12 ứng viên.
  - **Tách biệt 2 quyết định:**
    1. **Cổng từ chối Tầng 1:** Nếu `max(rerank_score) < -1.5` → xác định ngoài miền, từ chối ngay (0ms LLM).
    2. **Chọn Top-5 ngữ cảnh:** Khi đã qua Tầng 1, xếp hạng theo điểm pha trộn **`0.68 × sigmoid(rerank_score) + 0.32 × hybrid_rank_bonus`** (lọc nhiễu `< -6.5`) và **chống trùng `article_id`**, khắc phục điểm yếu lệch từ vựng của Cross-Encoder nhỏ (như `Article 3.8` dùng từ *"attacked"* thay vì *"check"*).

### 4.5. Sinh Câu trả lời Bám sát, Từ chối Tầng 2 & Kiểm tra Trích dẫn (`src/generation/`)
- **`GeminiClient` (`llm_client.py`):** Dùng chuẩn OpenAI SDK gọi endpoint chính thức của Gemini (`https://generativelanguage.googleapis.com/v1beta/openai/`), tự động fallback qua danh sách model dự phòng kèm cơ chế cooldown 60 giây khi gặp `429`/lỗi tạm thời. Hỗ trợ cấu hình `reasoning_effort` riêng từng bước (`"none"` cho dịch, `"low"` cho suy luận đóng khi sinh câu trả lời).
- **Prompts (`prompts.py`):**
  - Chỉ đưa câu hỏi tiếng Việt gốc (không ghi đè bằng câu dịch tiếng Anh) để tránh lan truyền lỗi dịch sang Generator.
  - Cho phép tóm tắt thông tin liên quan cho câu hỏi khái niệm mở (*"tốt là gì?"*) và suy luận logic đóng từ chính điều luật trong `<context>` (*"nhiều hơn 1 lần nhập thành?"*, *"vua bị chiếu nhưng đối thủ tiếp tục đánh?"*), đồng thời cấm tuyệt đối bịa đặt hoặc trả lời vòng vo.
- **Hậu xử lý & Xác thực (`generator.py`):**
  - `normalize_refusal()`: Phát hiện và chuẩn hóa dứt khoát mọi dạng từ chối (kể cả câu từ chối kèm mở đầu dài dòng hoặc câu từ chối vòng vo *"Tài liệu không cung cấp..., tuy nhiên..."*) về đúng nguyên văn `"tui không biết thông tin này nó không có trong tài liệu"`.
  - `extract_citations()` & `verify_citations()`: Hỗ trợ trích xuất `[Article X.Y]`, `[Appendix X.Y]`, `[Guidelines ...]`, kiểm tra đối chiếu **phân cấp không phân biệt hoa/thường** (VD: `[Article 3.8.2.2]` hợp lệ khi `<context>` chứa `Article 3.8` có mã `3.8.2.2`; `[Appendix A.5.2]` hợp lệ khi `<context>` chứa `Appendix A.5`).

### 4.6. Đánh giá Online & Offline (`src/evaluation/`)
- **Online Evaluator (`online_eval.py`):** Chạy tức thời (< 5ms) sau mỗi câu hỏi:
  - *Độ tin cậy truy xuất:* `sigmoid(max_rerank_score)` (0–100%).
  - *Kiểm tra trích dẫn:* Xác minh toàn bộ mã điều luật LLM trích có thuộc `<context>` hay không.
  - *Độ bám sát nguồn:* Kết hợp trạng thái từ chối / tỷ lệ trích dẫn hợp lệ / độ tin cậy (có tùy chọn bật `ENABLE_ONLINE_LLM_JUDGE=true` trong `.env` để chấm thêm bằng LLM-as-a-Judge).
- **Offline Benchmark (`offline_eval.py`, `metrics.py`, `data/eval/golden_dataset.jsonl`):**
  - Bộ **45 câu Golden Dataset** (30 câu Luật FIDE đa cấp độ + 15 câu ngoài tài liệu & câu bẫy gần miền).
  - Đo `Hit@5`, `MRR@5`, `Recall@5`, `Refusal Precision/Recall/F1`, `False Refusal Rate` và tự động hiệu chỉnh ngưỡng Rerank tối ưu qua Ablation Study 4 cấu hình.

### 4.7. Giao diện Gradio tối giản (`ui/app.py`, `ui/formatters.py`)
- Thiết kế tối giản **2 Tab** (`Hỏi đáp` và `Đánh giá hệ thống`), tông màu Zinc + Emerald, chiều cao khung chat co giãn theo màn hình (`calc(100vh - 245px)`), ẩn footer thừa của Gradio.
- **Tab 1:** Chat kèm trích dẫn chọn lọc (chỉ hiển thị đúng các điều luật thực sự được trích dẫn trong câu trả lời) bên trái; 3 thẻ HTML quan sát thời gian thực bên phải (*1. Xử lý truy vấn VI → EN → Mở rộng*, *2. Bảng truy xuất Hybrid + Reranker*, *3. Thẻ KPI Đánh giá câu trả lời & độ trễ từng bước*).
- **Tab 2:** Hiển thị trực tiếp báo cáo Ablation Study và kết quả chi tiết 45 test cases từ `data/eval/results/latest_benchmark.json`.

---

## 5. Kết quả Thực nghiệm (Ablation Study trên CPU)

Đo trên 45 câu `data/eval/golden_dataset.jsonl` (30 trong luật FIDE + 15 ngoài tài liệu/câu bẫy):

| Cấu hình | Hit@5 | MRR@5 | Recall@5 | Refusal F1 | False Refusal |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Baseline (Vector thuần, không dịch) | 30.0% | 0.212 | 28.3% | 0.0% | 0.0% |
| 2. + Dịch & Chuẩn hóa thuật ngữ FIDE | 90.0% | 0.794 | 85.0% | 0.0% | 0.0% |
| 3. + Hybrid Search (BM25 + RRF) | 96.7% | 0.806 | 93.3% | 0.0% | 0.0% |
| **4. Full Pipeline (+ Reranker & Gate)** | **96.7%** | **0.821** | **95.0%** | **100.0%** | **0.0%** |

- **Biên phân tách ngưỡng Reranker:** Câu trong luật (min `+1.74`, median `+5.34`) vs Câu ngoài tài liệu (median `-11.13`, max `-7.84`) → khoảng cách an toàn > **9.5 điểm logit**, giúp ngưỡng `-1.5` đạt **Refusal F1 = 100%** và **0% từ chối nhầm** trên tập benchmark.

---

## 6. Các bài toán biên (Edge Cases) đã xử lý trong quá trình phát triển

| Vấn đề phát hiện khi kiểm thử thực tế | Nguyên nhân gốc | Giải pháp kiến trúc đã áp dụng |
| :--- | :--- | :--- |
| *"sau 5 nước đi thì bàn cờ còn bao nhiêu quân"* bị trả lời thành số quân lúc bắt đầu (32 quân) | Shortcut từ điển rút gọn câu hỏi thành từ khóa làm mất điều kiện *"sau 5 nước đi"* | Bỏ shortcut cắt cụt câu; luôn dịch trung thành toàn câu bằng LLM + quy tắc cấm thay thế câu hỏi |
| *"con ngựa kêu như nào"* bị dịch thành *"How does the knight move?"* | Nhồi gợi ý từ điển `con ngựa → knight` cho từ đồng âm đời thường + đưa câu dịch vào Generator | Tách `AMBIGUOUS_EVERYDAY_VI_TERMS` (không ép gợi ý cờ vua) và giữ câu tiếng Việt gốc làm nguồn sự thật duy nhất ở Generator |
| *"vua bị chiếu nhưng đối thủ không nhận ra và tiếp tục đánh"* bị từ chối | Câu hỏi tình huống không chứa cụm `"illegal move"` nên bỏ sót `Article 7.5` | Bổ sung **Controlled Query Expansion** + Dual-Query RRF kéo đồng thời `Article 3.9` và `Article 7.5` |
| *"Khi vua đang bị chiếu có được nhập thành không?"* bị rớt `Article 3.8` | Reranker 22M chấm điểm thấp vì `Article 3.8.2.2` dùng từ `"attacked"` thay vì `"check"` | Tách Cổng từ chối Tầng 1 (`max_score`) khỏi bước chọn Top-5 bằng **Hybrid-Rerank Fusion + Article Deduplication** |
| *"Có thể một ván cờ có nhiều hơn 1 lần nhập thành không?"* bị từ chối nhầm | Văn bản chỉ nêu điều kiện mất quyền của từng bên (`3.8.2.1`), cần suy luận đóng 2 bước | Bật `reasoning_effort="low"` riêng cho bước sinh câu trả lời + cho phép suy luận đóng dựa hoàn toàn trên `<context>` |

---

## 7. Cấu trúc Thư mục & Yêu cầu Phần cứng

```text
ChessRuleRAG/
├── data/
│   ├── raw/                     # FIDE Laws of Chess 2023 (HTML/PDF gốc)
│   ├── processed/               # fide_chunks.json (152 chunks, gitignore)
│   └── eval/                    # golden_dataset.jsonl & results/latest_benchmark.json
├── docs/
│   └── ARCHITECTURE.md          # Tài liệu kiến trúc hệ thống (file này)
├── vectorstore/                 # ChromaDB persistent store (gitignore)
├── src/
│   ├── config.py                # Cấu hình tập trung (.env + hyperparameters)
│   ├── models.py                # Schema dữ liệu (RuleChunk, PipelineTrace, Eval)
│   ├── pipeline.py              # ChessRAGPipeline điều phối toàn luồng
│   ├── ingestion/               # parser.py, chunker.py, indexer.py
│   ├── retrieval/               # query_processor.py, hybrid_retriever.py, reranker.py
│   ├── generation/              # llm_client.py, prompts.py, generator.py
│   └── evaluation/              # online_eval.py, offline_eval.py, metrics.py
├── ui/                          # app.py, formatters.py (Gradio 2 Tabs tối giản)
├── scripts/                     # download_data.py, build_index.py, run_benchmark.py
└── tests/                       # test_core.py, test_ui_and_pipeline.py (11 tests)
```

- **Yêu cầu phần cứng thực tế:** Chạy mượt trên laptop **CPU-only** (kiểm thử trên `Intel Core i5-7200U`, 8 GB RAM):
  - Dung lượng model local tải 1 lần: **~210 MB** (`bge-small-en-v1.5` ~130 MB + `ms-marco-MiniLM-L-6-v2` ~80 MB).
  - RAM sử dụng khi chạy đầy đủ ứng dụng: **~650–900 MB**.
  - Độ trễ trung bình mỗi lượt hỏi đáp: **~2.0–4.0 giây** (với câu ngoài miền bị chặn Tầng 1 chỉ **~1.2–2.0 giây**).
