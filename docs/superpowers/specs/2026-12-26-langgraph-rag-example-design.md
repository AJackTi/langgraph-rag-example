# Design Document: `langgraph-rag-example` (Project #2 of 8)

- **Date:** 2026-12-26
- **Target Local Directory:** `<workspace>/langgraph-rag-example` (sibling standalone repo next to `langchain-rag-example`)
- **Target GitHub Repo:** `https://github.com/AJackTi/langgraph-rag-example` (public, standalone)
- **Project Sequence Context:** Project #2 of 8 strictly independent RAG learning repos (`LangChain` [done] → **`LangGraph`** → `Flowise` → `AnythingLLM` → `Pathway` → `PrivateGPT` → `Dify`; `RAGFlow` already exists separately).

---

## 1. Intent & Why

In Project #1 (`langchain-rag-example`), the user mastered **linear Core RAG** (chunking, Chroma + BM25 Hybrid RRF, citations, refusal, Hit@K/MRR). Linear RAG breaks down in three real-world situations:
1. **Unnecessary retrieval** on casual greetings or assistant-capability prompts.
2. **Poor first-pass retrieval** when the user uses vague/colloquial wording (linear RAG passes irrelevant chunks straight to the LLM).
3. **Ungrounded generation (hallucinations)** when the LLM ignores or extrapolates beyond the retrieved chunks.

**Project #2 (`langgraph-rag-example`)** teaches **cyclic, stateful Agentic RAG** using **LangGraph v1.x (`StateGraph`, conditional edges, bounded retry loops, streaming traces, and `MemorySaver` thread checkpointing)** by implementing three industry-standard patterns in one clean, inspectable graph:
- **Adaptive RAG** (upfront query routing)
- **Corrective RAG — CRAG** (per-chunk relevance grading + bounded query-rewrite loop)
- **Self-RAG** (post-generation grounding/hallucination check + bounded self-repair loop + fail-closed refusal)

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Teach cyclic Agentic RAG hands-on** with modern **LangGraph v1.3+** (`StateGraph`, `START`, `END`, `add_conditional_edges`, `MemorySaver`, `get_graph().draw_mermaid()`, `.stream()`).
2. **Make every decision transparent:**
   - `graph` command prints the live Mermaid state diagram generated directly from the compiled LangGraph graph.
   - `ask --trace` prints every visited node, grader verdict, rewritten query, retry counter, and final decision path.
3. **Demonstrate all 5 graph trajectories deterministically** (even in zero-setup offline `fake` mode, AND with real LLMs in `ollama`/`openai` mode):
   - *Direct greeting/meta route* (`route_query` → `direct_answer` → `END`, skipping retrieval)
   - *Happy-path grounded RAG* (`route_query` → `retrieve` → `grade_documents` → `generate` → `check_grounding` → `END`)
   - *CRAG query-rewrite recovery* (vague query yields 0 relevant docs on attempt 1 → `rewrite_query` reformulates → attempt 2 retrieves & grades relevant chunks → grounded answer)
   - *Self-RAG hallucination repair* (`check_grounding` catches an uncited/unsupported draft → loops back to `generate` with corrective feedback → succeeds on retry, or fails closed to `refuse` when `max_retries` is exhausted)
   - *Fail-closed out-of-scope refusal* (`grade_documents` drops noisy docs across bounded `max_rewrites` → routes cleanly to `refuse` → `END` with zero infinite loops)
4. **Demonstrate multi-turn state persistence** via LangGraph `MemorySaver` checkpointer (`chat --thread <id>` / stateful follow-up resolution).
5. **Stay ultra-light on Apple M1 Pro (16 GB RAM):** ~200–400 MB RAM in `fake`/`openai` mode; zero Docker; isolated Python 3.13 `.venv`.
6. **Carry forward all security & quality lessons from Project #1:** path-safe ingestion (external + internal symlink checks), collision-free `chunk_id`s, non-mutating `.env` loading (`dotenv_values`), empty `OPENAI_API_KEY=` in `.env.example`, finite float validation, Lucene non-negative BM25 + empty-corpus guard, `ChromaError` dimension-mismatch handling, zero `pickle`, zero hardcoded secrets, zero local workstation paths in tracked docs.
7. **Vietnamese `README.md`** explaining Adaptive RAG, CRAG, Self-RAG, StateGraph mechanics, and linking official upstream LangGraph RAG notebooks (`langchain-ai/langgraph/tree/main/examples/rag`).

### Non-Goals
- No live external Web Search API dependency (no mandatory Tavily/Serper API key); instead, CRAG's recovery path uses **local query rewriting + hybrid retrieval re-query**, and `README.md` explains where a web-search node plugs into the graph if desired.
- No HTTP server, frontend UI, or Docker stack (CLI-only, matching Project #1's minimal attack surface).
- No sharing code or importing from `langchain-rag-example` (strictly independent repository per user requirement).

### Anti-Goals
- **Unbounded graph cycles:** every loop MUST enforce symmetric, explicit state counters:
  - `max_rewrites >= 0` (default `2`): max CRAG rewrite loops **after** initial retrieval (`rewrite_count < max_rewrites`; `0` disables rewriting).
  - `max_retries >= 0` (default `2`): max Self-RAG repair retries **after** initial generation (`generation_attempts <= max_retries`, i.e., `1` initial draft + up to `max_retries` repairs; `0` disables retries).
  - Plus LangGraph `recursion_limit` as a hard safety ceiling.
- **Silent fallback to hallucination:** exhausting retries MUST route to a fail-closed `refuse` node, never returning an ungrounded draft.
- **Hidden LLM-only behavior untestable offline:** all 5 trajectories + multi-turn follow-up resolution must be deterministically exercisable and unit-tested under `RAG_PROVIDER=fake` while keeping real structured-output prompts wired and tested for `ollama` and `openai`.

---

## 3. Constraints

- **Hardware:** macOS Apple Silicon (M1 Pro, 16 GB RAM).
- **Toolchain:** Python 3.13.5, isolated `.venv`, `langgraph>=1.3.0,<2.0.0`, `langchain-core>=1.9.0,<2.0.0`, `langchain-text-splitters>=1.2.0,<2.0.0`, `langchain-chroma>=1.2.0,<2.0.0`, `chromadb>=1.5.5,<2.0.0`, `langchain-ollama>=1.2.0,<2.0.0`, `langchain-openai>=1.8.0,<2.0.0`, `rank-bm25>=0.2.2,<1.0.0`, `pydantic>=2.7.4,<3.0.0`, `python-dotenv>=1.2.0,<2.0.0`, `pytest>=9.0.0,<10.0.0`.
- **Verification:** Strictly offline automated verification during build (`fake` end-to-end + mocked `ollama`/`openai` structured-output wiring tests; do not start Ollama daemon or download multi-GB weights).
- **Standalone isolation & publishing scope:** Own directory, own `.venv`, own git history; after all offline tests, CLI smoke checks, security/privacy checks (zero secrets, zero local workstation paths), and an independent whole-branch review pass, the implementation plan will create and push the public GitHub repo `https://github.com/AJackTi/langgraph-rag-example`.

---

## 4. Approaches Considered

1. **Approach 1 (Selected by user in conversation): Standalone lean `langgraph-rag-example` repository on `AJackTi`**
   - *Design:* Fresh standalone repo teaching Adaptive RAG + CRAG + Self-RAG + `MemorySaver` checkpointing on a dedicated small bilingual corpus, with zero Docker, offline deterministic `fake` mode + `ollama`/`openai` support, Mermaid graph export, trace CLI, scenario benchmark, and Vietnamese guide.
   - *Trade-offs:* Clean, fast to study, low RAM/disk, completely independent of Project #1; duplicates a small ~150-line ingestion/retrieval base so the repo stays 100% self-contained.
2. **Approach 2 (Rejected):** Fork `langchain-ai/langgraph` (~46.8k stars monorepo) and run its Jupyter notebooks under `examples/rag/`.
   - *Trade-offs:* Heavy monorepo, requires Tavily/OpenAI keys for most notebooks, harder to test and compare cleanly.
3. **Approach 3 (Rejected):** Import Project #1 as a shared library dependency.
   - *Trade-offs:* Violates the user's explicit rule that each library must be its own strictly independent example.

---

## 5. Architecture & Decided Design (`langgraph-rag-example`)

### 5.1 Dedicated Learning Corpus (`data/`)
A compact, fresh 4-document bilingual corpus for a fictional developer cloud platform **NovaDB** (so every repo feels clean and self-contained) under `data/docs/`:
- `cluster_ops.md` (`category: ops`): replica failover (`FAILOVER-30S`), WAL retention 72h, backup snapshot command `novadb backup --consistent`, read-replica lag SLO 250ms.
- `error_codes.md` (`category: errors`): `NDB-1042` (connection pool saturation / PgBouncer `max_client_conn`), `NDB-2099` (TLS certificate expired — renew via `novadb cert rotate`), `NDB-3015` (disk usage > 90% read-only protection mode).
- `security_compliance.md` (`category: security`): AES-256 at rest, TLS 1.3 in transit, SOC2 Type II audit export, RBAC least-privilege roles (`reader`, `writer`, `admin`).
- `pricing_sla.md` (`category: pricing`): Free/Scale/Dedicated tiers, 99.99% multi-AZ SLA, 30-day enterprise trial, overage storage USD 0.25/GB.

Plus `data/scenarios.json`: 6 golden Agentic RAG scenarios testing all graph paths:
- `s01` (direct greeting: `"Xin chào, bạn có thể giúp gì cho tôi?"`) → expects route `direct_answer`, 0 retrievals
- `s02` (happy path exact code: `"Lỗi NDB-1042 xử lý thế nào?"`) → expects route `retrieve`, 0 rewrites, grounded `[error_codes#...]` citation
- `s03` (CRAG rewrite recovery: vague/colloquial query `"web báo hết chỗ ghi đọc thôi, ổ đầy quá phải làm sao?"` that omits `NDB-3015` / `read-only` / `90%`) → in `fake` mode, attempt 1 retrieves weak/no relevant chunks → `rewrite_query` reformulates with canonical storage/read-only terms → attempt 2 hits `error_codes.md` (`NDB-3015`) and answers grounded (`expect_rewrite_in_fake: true`; on real `ollama`/`openai` embeddings, `eval-scenarios` records `rewrite_count` and requires a grounded `NDB-3015` answer without penalizing a stronger embedding that succeeds on attempt 1!).
- `s04` (happy path security policy: `"NovaDB mã hóa dữ liệu lúc lưu trữ và truyền tải bằng chuẩn nào?"`) → grounded `[security_compliance#...]`
- `s05` (happy path SLA/pricing: `"Gói Dedicated có cam kết SLA bao nhiêu phần trăm?"`) → grounded `[pricing_sla#...]`
- `s06` (out-of-scope fail-closed refusal: `"NovaDB có hỗ trợ chạy máy chủ dưới đáy đại dương không?"`) → exhausts `max_rewrites`, routes to `refuse`, returns standardized refusal with `refused=True`.

### 5.2 LangGraph State Machine (`src/langgraph_rag/graph.py`)

```text
START
  │
  ▼
route_query ──(direct)──► direct_answer ──► END
  │
  │ (retrieve)
  ▼
retrieve ◄──────────────────────────────────┐
  │                                         │
  ▼                                         │
grade_documents                             │
  ├──(no relevant docs & rewrites < max)──► rewrite_query
  ├──(no relevant docs & rewrites >= max)─► refuse ──► END
  └──(has relevant docs)──► generate ◄───────────────────────┐
                              │                              │
                              ▼                              │
                        check_grounding                      │
                          ├──(supported)──► END              │
                          ├──(unsupported & retries <= max)──┘
                          └──(unsupported & retries > max)──► refuse ──► END
```

#### State Schema (`RAGState(TypedDict)`)
- `question: str` — original user question
- `chat_history: list[dict[str, str]]` — prior `user`/`assistant` turns preserved across `MemorySaver` thread checkpoints
- `route: Literal["retrieve", "direct"]` — output of `route_query`
- `active_query: str` — current retrieval query (starts as `question`, updated by `rewrite_query`)
- `retrieved_chunks: list[dict[str, Any]]` — raw top-`k` hits from latest `retrieve`
- `relevant_chunks: list[dict[str, Any]]` — filtered chunks approved by `grade_documents`
- `rewrite_count: int` — incremented by `rewrite_query`, bounded by `max_rewrites` (default `2`)
- `generation_attempts: int` — incremented by `generate`, bounded by `max_retries` (default `2`)
- `generation: str` — candidate or final answer text
- `citations: list[str]` — verified `[chunk_id]` citations matching `relevant_chunks`
- `grounding_status: Literal["supported", "unsupported", "skipped"]` — output of `check_grounding`
- `grounding_feedback: str` — concrete reason passed back into `generate` when retrying
- `refused: bool` — `True` when `refuse` node executes
- `trace: list[str]` — ordered human-readable execution trace of nodes & decisions (using `operator.add` reducer or per-turn reset list so each new turn starts with a clean trace!)
  - *Design note on `MemorySaver` multi-turn state:* each new turn passes `{"question": q, "active_query": q, "retrieved_chunks": [], "relevant_chunks": [], "rewrite_count": 0, "generation_attempts": 0, "generation": "", "citations": [], "grounding_status": "skipped", "grounding_feedback": "", "refused": False, "trace": []}` while `chat_history` persists via `MemorySaver` and appends `(user, assistant)` at turn completion! That guarantees per-turn counters and traces NEVER bleed across turns in a persistent thread while conversation history DOES persist cleanly!

#### Structured Node Contracts (`src/langgraph_rag/nodes.py`)
1. **`route_query` (Adaptive RAG + Upfront Multi-Turn Condensation):** Uses Pydantic structured schema (`RouteDecision(route: Literal["retrieve", "direct"], standalone_query: str, reason: str)`) via `llm.with_structured_output(...)` on real models (`ollama`/`openai`, with safe JSON/text fallback if a small Ollama model omits tool-call JSON), and deterministic rules in `fake` mode.
   - **Strict routing rule:** Routes **ONLY** conversational greetings and assistant-capability questions to `direct_answer`; **all** factual/knowledge questions (including out-of-scope prompts like `s06`) route to `retrieve` so they go through CRAG grading and fail-closed `refuse`.
   - **Upfront follow-up resolution:** Reads the bounded `chat_history` window (last 6 messages / 3 turns) to condense pronoun/elliptical follow-ups (e.g., *"Chạy lệnh nào để xử lý nó?"* after discussing `NDB-2099`) into a standalone `active_query` right before attempt 1.
2. **`direct_answer`:** Handles greetings/capabilities concisely (receiving bounded `chat_history`) without calling the retriever, and appends the turn to `chat_history`.
3. **`retrieve`:** Calls `HybridRetriever.retrieve(active_query, mode="hybrid", k=top_k, min_vector_score=settings.min_vector_score)`. Optional `min_vector_score` (default `None`) pre-filters dense Chroma candidates **before** RRF fusion while letting exact BM25 hits through in hybrid mode; relevance filtering belongs to `grade_documents`.
4. **`grade_documents` (CRAG):** Evaluates each retrieved chunk with Pydantic schema (`DocumentGrade(relevant: bool, reason: str)`). Keeps only chunks marked `relevant=True`.
5. **`rewrite_query` (CRAG):** Rewrites `active_query` (using original `question`, bounded `chat_history`, and prior `active_query`) into cleaner technical/searchable keywords, increments `rewrite_count` (runs only while `rewrite_count < max_rewrites`). In `fake` mode, performs transparent rule-based query normalization/expansion strictly as a mechanical demo stub (documented honestly in `README.md`).
6. **`generate`:** Generates grounded Vietnamese answer with inline `[chunk_id]` citations using `relevant_chunks`, bounded `chat_history`, and `grounding_feedback` (on repair retries); increments `generation_attempts` (total calls: `1` initial + up to `max_retries` repairs); extracts verified citations (supporting `[a#0]` and multi-citations `[a#0, b#1]`). Optional `simulate_hallucination_once: bool` flag injects one ungrounded draft on attempt 1 so learners can watch `check_grounding` catch and repair it live.
7. **`check_grounding` (Self-RAG):** Verifies both:
   - Deterministic structural check: non-empty verified citations (`citations` must be a non-empty subset of `relevant_chunks` IDs) — zero valid citations immediately marks `grounding_status = "unsupported"`.
   - Semantic grounding check via Pydantic schema (`GroundingGrade(supported: bool, feedback: str)`) on real LLMs (or token overlap check in `fake` mode).
   - Routing: if `supported` → append turn to `chat_history` and route to `END`; else if `generation_attempts <= max_retries` → loop back to `generate` with `grounding_feedback`; else → route to `refuse`.
8. **`refuse`:** Fail-closed node setting `generation = REFUSAL_MESSAGE`, `citations = []`, `refused = True`, appending turn to `chat_history`, and ending cleanly.

### 5.3 Module Layout (`src/langgraph_rag/`)
- `config.py`: `Settings`, `ConfigError`, `REFUSAL_MESSAGE`, `load_settings()` (non-mutating `dotenv_values`, `RAG_ENV_FILE`, `max_rewrites=2`, `max_retries=2`, `top_k=4`, finite `min_vector_score`).
- `providers.py`: `FakeHashEmbeddings`, `FakeAgenticChatModel` (mechanical stub supporting deterministic `route`, `grade_doc`, `rewrite`, `generate`, `grade_grounding`), plus `build_embeddings()` and `build_chat_model()` for `ollama` and `openai`.
- `ingest.py`: Path-safe loader (blocks external traversal + internal symlinks to dotfiles/non-text), collision-free `chunk_id`, `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter`, idempotent Chroma + atomic UTF-8 JSON BM25 persistence.
- `retrieval.py`: `HybridRetriever` (`vector`, `bm25`, `hybrid` RRF), Lucene non-negative IDF + empty-token guard, `ChromaError` dimension-mismatch handling, `IndexNotFoundError`, `similarity_search_with_score` (`1.0 - cosine_distance`).
- `nodes.py`: Pydantic output models (`RouteDecision`, `DocumentGrade`, `GroundingGrade`) + node factories for all 8 graph nodes + multi-citation `extract_citations()`.
- `graph.py`: `RAGState`, `build_rag_graph(retriever, llm, settings, checkpointer=None, simulate_hallucination_once=False)`, `export_mermaid(graph)`, `run_rag_turn(...)`.
- `eval.py`: Scenario runner over `data/scenarios.json` verifying expected route, rewrite activation, refusal flag, and expected source/substring hit across all 6 scenarios.
- `cli.py` + `__main__.py` + `Makefile`:
  - `ingest` — build local Chroma + BM25 index for `data/docs/`
  - `graph` — export and print the live LangGraph Mermaid diagram
  - `ask "<question>" [--trace] [--max-rewrites 2] [--max-retries 2] [--simulate-hallucination]`
  - `chat [--thread demo-1] [--trace]` — interactive multi-turn CLI backed by `MemorySaver`
  - `eval-scenarios` — run all 6 Agentic RAG trajectories and print a pass/fail trajectory table

### 5.4 Testing & Verification Strategy
- Strictly offline `pytest` suite under `tests/` (`RAG_PROVIDER=fake` + mocked `ollama`/`openai` provider wiring):
  - Config validation (`NaN`/`inf`, `max_rewrites < 0`, `max_retries < 0`, `.env` non-mutation, `.env.example` empty `OPENAI_API_KEY` fail-fast)
  - Path-safe ingestion, collision-free `chunk_id`s, Chroma + JSON idempotent reset & deletion verification
  - Hybrid retrieval, empty-token BM25 guard, optional pre-RRF `min_vector_score`, dimension mismatch error
  - Every LangGraph trajectory verified explicitly:
    1. Direct greeting skips `retrieve`
    2. Happy-path grounded RAG reaches `check_grounding -> END` with valid citations
    3. CRAG rewrite loop recovers from vague query within `max_rewrites`
    4. Self-RAG catches hallucinated/uncited draft (`simulate_hallucination_once=True`), loops back to `generate` with feedback, and succeeds on retry (`generation_attempts == 2`)
    5. Self-RAG exhausting `max_retries` (e.g., `max_retries=0` with hallucination, or persistent ungrounded draft) fails closed via `refuse` (never leaks ungrounded draft)
    6. Out-of-scope query exhausts `max_rewrites` cleanly (no infinite loop) and fails closed via `refuse`
    7. Multi-turn `MemorySaver` thread retains `chat_history` across turns, resets per-turn `trace`/`rewrite_count`/`generation_attempts`, AND resolves an actual pronoun follow-up (Turn 1 asks about `NDB-2099` → Turn 2 asks `"Chạy lệnh nào để xử lý nó?"` → condenses upfront to `NDB-2099` and returns `novadb cert rotate`!)
    8. `export_mermaid()` outputs valid Mermaid containing all 8 node names
  - Scenario evaluator (verifying `expect_rewrite_in_fake` under `fake` mode and outcome grounding on real providers) & CLI end-to-end smoke tests (`ingest`, `graph`, `ask --trace`, `ask --simulate-hallucination --trace`, `eval-scenarios`).

---

## 6. Calls Made by Assistant (for User Review)

1. **Local folder & GitHub repo:** Standalone `<workspace>/langgraph-rag-example` (next to `langchain-rag-example`) and public `https://github.com/AJackTi/langgraph-rag-example`.
2. **CRAG recovery mechanism:** Uses bounded **query rewriting + hybrid re-retrieval** (zero extra external Web Search API keys required); `README.md` explains where a web-search node can be plugged in later.
3. **Self-RAG demoability offline:** Includes an explicit `--simulate-hallucination` CLI flag so you can visually watch `check_grounding` reject an ungrounded draft and trigger self-repair even before connecting Ollama/OpenAI.
4. **Dedicated NovaDB sample corpus:** Uses a fresh 4-doc bilingual corpus (`cluster_ops`, `error_codes`, `security_compliance`, `pricing_sla`) + 6 Agentic RAG scenarios so each repo is 100% independent.
5. **Verification mode:** Strictly offline during build (same as Project #1 — no background Ollama daemon startup or multi-GB downloads).

---

## 7. Left to the Builder

- Exact wording of the 4 NovaDB bilingual Markdown documents and `data/scenarios.json`.
- Exact helper implementation inside `FakeAgenticChatModel` for structured-output fallback compatibility with LangGraph/LangChain v1.9+.
- Exact terminal formatting of `--trace` step logs, `chat` REPL loop, and Vietnamese `README.md` tutorial layout.
