> 🌐 **Language:** [English](README.md) | **Tiếng Việt**

# LangGraph v1.x Agentic RAG Example (`langgraph-rag-example`)

> **Dự án #2 / 9 trong lộ trình học thực chiến RAG (mỗi thư viện một repo độc lập):**
> Nâng cấp từ **Linear Core RAG** (#1 `langchain-rag-example`) lên **Cyclic Stateful Agentic RAG** bằng **LangGraph v1.x** — thực hành trọn bộ **Adaptive RAG + Corrective RAG (CRAG) + Self-RAG + `MemorySaver` đa lượt**, chạy nhẹ trên Mac 16 GB RAM (không cần Docker hay API tìm kiếm ngoài).

```mermaid
flowchart TD
  START((START)) --> route_query
  route_query -->|direct| direct_answer --> END((END))
  route_query -->|retrieve| retrieve --> grade_documents
  grade_documents -->|relevant_chunks > 0| generate
  grade_documents -->|0 relevant & rewrites < max| rewrite_query --> retrieve
  grade_documents -->|0 relevant & rewrites >= max| refuse --> END
  generate --> check_grounding
  check_grounding -->|supported| END
  check_grounding -->|unsupported & retries <= max| generate
  check_grounding -->|unsupported & retries > max| refuse
```

*(Bạn có thể xuất sơ đồ Mermaid trực tiếp từ đối tượng đồ thị đã biên dịch bất kỳ lúc nào bằng lệnh `make graph`.)*

---

## 1. Năm kiến thức Agentic RAG nâng cao bạn sẽ nắm vững

| # | Kiến thức RAG | Vì sao Linear RAG thất bại & LangGraph giải quyết ra sao | Xem trong code |
|---:|---|---|---|
| 1 | **Adaptive RAG (Query Routing + Follow-up Condensation)** | Linear RAG lúc nào cũng gọi vector search kể cả với câu chào hỏi và hay trượt với câu hỏi nối tiếp dùng đại từ (*"nó"*, *"lỗi đó"*). Node `route_query` phân luồng chào hỏi sang `direct_answer` và tự viết lại câu hỏi nối tiếp thành `standalone_query` từ `chat_history`. | `route_query()` trong `src/langgraph_rag/nodes.py` |
| 2 | **Corrective RAG — CRAG (Document Grading + Rewrite Loop)** | Khi truy xuất lần đầu trả về chunk nhiễu hoặc người dùng hỏi bằng ngôn ngữ đời thường (*"ổ đầy quá chỉ đọc được thôi"*), `grade_documents` lọc bỏ chunk không liên quan rồi `rewrite_query` viết lại truy vấn giàu từ khóa hơn để quay lại `retrieve` (giới hạn `max_rewrites`). | `grade_documents()`, `rewrite_query()` |
| 3 | **Self-RAG (Hallucination Reflection & Self-Repair)** | Trước khi trả lời cho người dùng, `check_grounding` kiểm tra 2 lớp: (1) có trích dẫn và mọi `[chunk_id]` được trích đều nằm trong các chunk đã duyệt, và (2) nội dung có được hậu thuẫn bởi Context không. Nếu phát hiện ảo giác, đồ thị vòng lại `generate` kèm `grounding_feedback` (giới hạn `max_retries`). | `generate()`, `check_grounding()` |
| 4 | **Fail-Closed Safety & Bounded Cycles** | Mọi vòng lặp đều có biến đếm tường minh (`max_rewrites >= 0`, `max_retries >= 0`) cộng thêm `recursion_limit`. Khi cạn lượt thử mà vẫn không có bằng chứng, đồ thị rẽ sang node `refuse` — không trả ra bản nháp trượt kiểm tra. Kết quả chấm không đọc được bị tính là không đạt, và nhánh `direct` chỉ trả lời bằng một câu giới thiệu cố định. Lớp ngữ nghĩa vẫn dựa vào phán đoán của LLM nên có thể sai. | `src/langgraph_rag/graph.py` |
| 5 | **Stateful Multi-Turn Thread (`MemorySaver`)** | Giữ lịch sử hội thoại theo `thread_id` giữa các lượt hỏi trong `chat`, đồng thời reset sạch trạng thái từng lượt (`trace`, `rewrite_count`, `generation_attempts`) để không rò rỉ dữ liệu lượt cũ. | `run_rag_turn()` trong `src/langgraph_rag/graph.py` |

---

## 2. Cài đặt nhanh (3 bước)

Yêu cầu: **Python 3.11+** (đã kiểm thử với Python 3.13 trên macOS Apple Silicon).

```bash
# 1. Tạo môi trường ảo độc lập và cài gói
make setup

# 2. Tạo file cấu hình local (không commit .env lên Git)
cp .env.example .env

# 3. Chạy thử trọn bộ 5 demo quỹ đạo graph ngay (mặc định RAG_PROVIDER=fake, không cần API key hay Ollama)
make demo
```

---

## 3. Chuyển đổi nhà cung cấp LLM & Embedding trong `.env`

* **`RAG_PROVIDER=fake` *(mặc định — chạy thử tức thì & CI offline)*:** dùng stub tất định để bạn theo dõi trực tiếp từng nhánh của đồ thị LangGraph (`route_query`, `grade_documents`, `rewrite_query`, `check_grounding`, `refuse`, `MemorySaver`) mà không tốn RAM hay API key. Khi muốn quan sát khả năng suy luận ngữ nghĩa thật của LLM, chuyển sang `ollama` hoặc `openai`.
* **`RAG_PROVIDER=ollama` *(miễn phí local trên Mac 16 GB RAM)*:**
  ```bash
  ollama serve
  ollama pull qwen2.5:3b
  ollama pull nomic-embed-text
  ```
  Đặt `RAG_PROVIDER=ollama` trong `.env`, sau đó chạy lại `make ingest` (bắt buộc re-ingest mỗi khi đổi embedding model!).
* **`RAG_PROVIDER=openai` *(nhẹ RAM nhất ~250 MB — hỗ trợ OpenAI)*:**
  Đặt `RAG_PROVIDER=openai`, dán khóa thật vào `OPENAI_API_KEY=...` trong `.env`, rồi chạy `make ingest`.
  Chế độ này chỉ được viết cho API của chính OpenAI; bộ test không gọi endpoint thật nào. Các endpoint tương thích OpenAI khác (Gemini, OpenRouter, ...) có thể cấu hình qua `OPENAI_BASE_URL` nhưng **chưa được kiểm thử**: khi đó embedding được gửi dạng văn bản thuần thay vì token ID của OpenAI, và endpoint phải phục vụ cả chat lẫn embedding. Với endpoint chỉ có chat như Groq, hãy trỏ embedding sang nơi khác bằng `RAG_EMBED_BASE_URL` và `RAG_EMBED_API_KEY` (cũng chưa kiểm thử live; bắt buộc có key riêng để key chat không bao giờ bị gửi sang host khác).

> **Gợi ý mở rộng Web Search cho CRAG:** Repo này dùng `rewrite_query` → `retrieve` nội bộ để không đòi hỏi thêm API key bên ngoài (như Tavily). Nếu muốn thêm nhánh Web Search chuẩn bài báo CRAG gốc, bạn chỉ cần thêm một node `web_search` vào nhánh `rewrite_count >= max_rewrites` của `route_after_grading` trong `src/langgraph_rag/graph.py`.

---

## 4. Năm bài thực hành để nắm chắc LangGraph RAG

### Bài 1: Xuất sơ đồ đồ thị trực tiếp từ LangGraph
```bash
make graph
```

### Bài 2: Xem Adaptive Routing bỏ qua bước retrieval với lời chào hỏi
```bash
.venv/bin/python -m langgraph_rag ask "Xin chào, bạn có thể giúp gì cho tôi?" --trace
```

### Bài 3: Xem vòng lặp Corrective RAG (CRAG) tự viết lại câu hỏi mơ hồ
```bash
.venv/bin/python -m langgraph_rag ask "web báo hết chỗ ghi đọc thôi, ổ đầy quá phải làm sao?" --trace
```
Quan sát trace: lần truy xuất 1 bị `grade_documents` loại `0/4` → `rewrite_query (1/2)` mở rộng sang `NDB-3015 / read-only / volume` → lần truy xuất 2 trúng đúng tài liệu và trả lời có trích dẫn.

### Bài 4: Xem Self-RAG bắt ảo giác và tự sửa (hoặc từ chối fail-closed)
```bash
# Cho phép sửa (max_retries=2) -> attempt 1 bị check_grounding chặn, attempt 2 tự sửa thành công
.venv/bin/python -m langgraph_rag ask "Lỗi NDB-1042 xử lý thế nào?" --simulate-hallucination --trace

# Tắt retry (max_retries=0) -> attempt 1 bị chặn và đi thẳng vào refuse (fail-closed)
.venv/bin/python -m langgraph_rag ask "Lỗi NDB-1042 xử lý thế nào?" --simulate-hallucination --max-retries 0 --trace
```

`--simulate-hallucination` chèn một bản nháp *không có trích dẫn* nên chỉ minh họa lớp kiểm tra trích dẫn. Ở chế độ `fake`, lớp ngữ nghĩa chỉ so trùng từ khóa và sẽ bỏ lọt một câu sai nhưng có trích dẫn hợp lệ; bắt trường hợp đó cần LLM thật.

### Bài 5: Chat đa lượt với `MemorySaver` & chấm toàn bộ 6 kịch bản
```bash
# Thử hỏi lượt 1: "Lỗi NDB-2099 là gì?" -> lượt 2: "Chạy lệnh nào để xử lý nó?"
make chat

# Chạy toàn bộ 6 kịch bản đánh giá quỹ đạo graph
make eval
```

---

## 5. Kiểm thử & Lưu ý bảo mật

```bash
make test
```

* Không lưu bí mật trong mã nguồn (`.env` bị gitignore, `.env.example` để trống `OPENAI_API_KEY=`).
* Chặn path traversal & external/internal symlink escape khi nạp tài liệu; không dùng `pickle` (lưu BM25 dạng UTF-8 JSON ghi nguyên tử).
* Văn bản truy xuất nằm trong khối `<context>` không đáng tin cậy ở human message, không nằm trong system prompt (giảm chứ không loại bỏ hoàn toàn rủi ro prompt injection).
* Ingest dựng chỉ mục mới song song rồi mới thay thế, nên lỗi giữa chừng không làm mất chỉ mục cũ.
* `make setup` cài từ `requirements.lock` có khóa hash; chạy `make lock` (cần `uv`) sau khi sửa dependency.
* CLI thuần, không mở cổng mạng.

---

## 6. Tham chiếu chính thức từ LangGraph

* **Các notebook mẫu chính thức của LangGraph (Adaptive RAG, CRAG, Self-RAG, Agentic RAG):** [langchain-ai/langgraph/tree/main/examples/rag](https://github.com/langchain-ai/langgraph/tree/main/examples/rag)
* **Tài liệu chính thức LangGraph:** [LangGraph Docs](https://docs.langchain.com/oss/python/langgraph/overview)
* **Dự án tiếp theo trong lộ trình (#3/9):** [flowise-rag-example](https://github.com/AJackTi/flowise-rag-example) — dựng RAG trực quan kéo-thả & expose REST/SSE API với Flowise.
