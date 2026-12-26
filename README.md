> 🌐 **Language:** **English** | [Tiếng Việt](README.vi.md)

# LangGraph v1.x Agentic RAG Example (`langgraph-rag-example`)

> **Project #2 / 9 in the hands-on RAG Mastery Series (one standalone repo per framework):**
> Upgrade from **Linear Core RAG** (#1 [langchain-rag-example](https://github.com/AJackTi/langchain-rag-example)) to **Cyclic Stateful Agentic RAG** with **LangGraph v1.x** — combining **Adaptive RAG + Corrective RAG (CRAG) + Self-RAG + Multi-Turn `MemorySaver`**, lightweight on a 16 GB laptop (no Docker or external web-search APIs required).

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

*(Export the Mermaid diagram directly from the compiled LangGraph graph anytime with `make graph`.)*

---

## 1. Five Advanced Agentic RAG Patterns You Will Master

| # | Agentic RAG Pattern | Why Linear RAG Fails & How LangGraph Solves It | Where in Code |
|---:|---|---|---|
| 1 | **Adaptive RAG (Query Routing + Follow-up Condensation)** | Linear RAG invokes vector search even on greetings and fails on pronoun follow-ups (*"it"*, *"that error"*). `route_query` routes chitchat to `direct_answer` and rewrites follow-ups into a `standalone_query` using `chat_history`. | `route_query()` in `src/langgraph_rag/nodes.py` |
| 2 | **Corrective RAG — CRAG (Document Grading + Rewrite Loop)** | When first-pass retrieval returns irrelevant chunks or the user uses colloquial wording (*"disk full, read-only"*), `grade_documents` filters noise and `rewrite_query` expands the query before looping back to `retrieve` (bounded by `max_rewrites`). | `grade_documents()`, `rewrite_query()` |
| 3 | **Self-RAG (Hallucination Reflection & Self-Repair)** | Before returning an answer, `check_grounding` verifies two layers: (1) at least one citation, with every cited `[chunk_id]` among the approved chunks, and (2) factual support in retrieved context. If hallucination is detected, the graph loops back to `generate` with `grounding_feedback` (bounded by `max_retries`). | `generate()`, `check_grounding()` |
| 4 | **Fail-Closed Safety & Bounded Cycles** | Every cycle has explicit counters (`max_rewrites >= 0`, `max_retries >= 0`) plus LangGraph's `recursion_limit`. Once retries are exhausted without evidence, the graph routes to `refuse` — a draft that fails the checks is never returned. Unparseable grades count as failures, and the `direct` route only returns a fixed capability message. The semantic layer is still an LLM judgement and can be wrong. | `src/langgraph_rag/graph.py` |
| 5 | **Stateful Multi-Turn Thread (`MemorySaver`)** | Persists conversational history per `thread_id` across `chat` turns while resetting per-turn scratch state (`trace`, `rewrite_count`, `generation_attempts`) so stale data never bleeds between turns. | `run_rag_turn()` in `src/langgraph_rag/graph.py` |

---

## 2. Quick Start (3 Steps)

Requires **Python 3.11+** (verified on Python 3.13 / macOS Apple Silicon).

```bash
# 1. Create an isolated virtual environment and install the package
make setup

# 2. Create local configuration (never commit .env to Git)
cp .env.example .env

# 3. Run all 5 graph-trajectory demos immediately (defaults to RAG_PROVIDER=fake; no API key or Ollama needed)
make demo
```

---

## 3. Switching LLM & Embedding Providers in `.env`

* **`RAG_PROVIDER=fake` *(default — instant demo & offline CI)*:** deterministic stubs so you can inspect every LangGraph branch (`route_query`, `grade_documents`, `rewrite_query`, `check_grounding`, `refuse`, `MemorySaver`) with zero RAM or API keys. Switch to `ollama` or `openai` for live LLM reasoning.
* **`RAG_PROVIDER=ollama` *(free local inference on 16 GB Mac)*:**
  ```bash
  ollama serve
  ollama pull qwen2.5:3b
  ollama pull nomic-embed-text
  ```
  Set `RAG_PROVIDER=ollama` in `.env`, then re-run `make ingest` (always re-ingest after switching embedding models).
* **`RAG_PROVIDER=openai` *(lightest RAM ~250 MB — supports OpenAI)*:**
  Set `RAG_PROVIDER=openai`, place your real key in `OPENAI_API_KEY=...` inside `.env`, then run `make ingest`.
  OpenAI itself is the only hosted API this mode was written against; no live endpoint is exercised by the test suite. Other OpenAI-compatible endpoints (Gemini, OpenRouter, ...) can be set through `OPENAI_BASE_URL` but are **untested**: embeddings are then sent as plain text rather than OpenAI token IDs, and the endpoint must serve both chat and embeddings. For a chat-only endpoint such as Groq, point embeddings elsewhere with `RAG_EMBED_BASE_URL` and `RAG_EMBED_API_KEY` (also untested live; the separate key is required so your chat key is never sent to another host).

> **Extending CRAG with Web Search:** This repo loops `rewrite_query` → internal `retrieve` so you don't need an extra search API key (like Tavily). To add a web-search fallback as in the original CRAG paper, attach a `web_search` node to the `rewrite_count >= max_rewrites` branch of `route_after_grading` in `src/langgraph_rag/graph.py`.

---

## 4. Five Hands-on Labs

### Lab 1: Export the Live Graph Diagram from LangGraph
```bash
make graph
```

### Lab 2: Watch Adaptive Routing Bypass Retrieval on Greetings
```bash
.venv/bin/python -m langgraph_rag ask "Hello, what can you help me with?" --trace
```

### Lab 3: Watch the Corrective RAG (CRAG) Rewrite Loop
```bash
.venv/bin/python -m langgraph_rag ask "web báo hết chỗ ghi đọc thôi, ổ đầy quá phải làm sao?" --trace
```
Inspect the trace: pass 1 is rejected `0/4` by `grade_documents` → `rewrite_query (1/2)` expands toward `NDB-3015 / read-only / volume` → pass 2 hits the exact runbook chunk and answers with citations.

### Lab 4: Watch Self-RAG Catch & Self-Repair Hallucinations (or Fail Closed)
```bash
# Retries enabled (max_retries=2) -> attempt 1 blocked by check_grounding, attempt 2 repairs cleanly
.venv/bin/python -m langgraph_rag ask "How do we resolve NDB-1042?" --simulate-hallucination --trace

# Retries disabled (max_retries=0) -> attempt 1 blocked and routed directly to refuse (fail-closed)
.venv/bin/python -m langgraph_rag ask "How do we resolve NDB-1042?" --simulate-hallucination --max-retries 0 --trace
```

`--simulate-hallucination` injects an *uncited* draft, so it only demonstrates the citation gate. In `fake` mode the semantic layer is a keyword-overlap stub that lets a false but validly cited claim through; catching that needs a real LLM.

### Lab 5: Multi-Turn Chat with `MemorySaver` & 6-Scenario Graph Evaluation
```bash
# Try turn 1: "What is error NDB-2099?" -> turn 2: "Which command fixes it?"
make chat

# Run all 6 automated trajectory evaluation scenarios
make eval
```

---

## 5. Testing & Security Practices

```bash
make test
```

* No secrets in source control (`.env` is gitignored; `.env.example` leaves `OPENAI_API_KEY=` blank).
* Enforces path-traversal and external/internal symlink guards during ingestion; zero `pickle` (BM25 persisted as UTF-8 JSON with atomic writes).
* Retrieved text goes in an untrusted `<context>` block in the human message, not in the system prompt (this reduces prompt-injection risk; it does not remove it).
* Ingest builds the new index beside the old one and then swaps it in, so a failure never loses the old index.
* `make setup` installs from the hash-locked `requirements.lock`; run `make lock` (needs `uv`) after changing dependencies.
* Pure CLI with no listening network sockets.

---

## 6. Official References & Next Project

* **Official LangGraph RAG Notebooks (Adaptive RAG, CRAG, Self-RAG, Agentic RAG):** [langchain-ai/langgraph/tree/main/examples/rag](https://github.com/langchain-ai/langgraph/tree/main/examples/rag)
* **Official LangGraph Docs:** [LangGraph Docs](https://docs.langchain.com/oss/python/langgraph/overview)
* **Next in series (#3/9):** [flowise-rag-example](https://github.com/AJackTi/flowise-rag-example) — visual drag-and-drop RAG workflow & REST/SSE API with Flowise v3.1.4.

## License

[MIT](LICENSE)
