# `langgraph-rag-example` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (Native inline execution selected) or superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and publish Project #2 (`langgraph-rag-example`) as a standalone, lightweight Python CLI demonstrating cyclic stateful Agentic RAG (Adaptive RAG routing + upfront multi-turn condensation, Corrective RAG grading & query rewriting, Self-RAG grounding reflection & fail-closed refusal, `MemorySaver` thread checkpointing, and live Mermaid graph export) using modern **LangGraph v1.3+** at `https://github.com/AJackTi/langgraph-rag-example`.

**Architecture:** Seven clean single-responsibility modules under `src/langgraph_rag/` (`config`, `providers`, `ingest`, `retrieval`, `nodes`, `graph`, `eval`, `cli`) backed by a dedicated 4-document bilingual **NovaDB** corpus, local persistent Chroma (cosine) + atomic UTF-8 JSON BM25 index, and an 8-node `StateGraph` with bounded cycle counters and `MemorySaver` checkpointing. All automated verification runs strictly offline (`RAG_PROVIDER=fake` + mocked `ollama`/`openai` wiring tests).

**Tech Stack:** Python 3.13.5 (`venv`), `langgraph>=1.3.0,<2.0.0`, `langchain-core>=1.9.0,<2.0.0`, `langchain-text-splitters>=1.2.0,<2.0.0`, `langchain-chroma>=1.2.0,<2.0.0`, `chromadb>=1.5.5,<2.0.0`, `langchain-ollama>=1.2.0,<2.0.0`, `langchain-openai>=1.8.0,<2.0.0`, `rank-bm25>=0.2.2,<1.0.0`, `pydantic>=2.7.4,<3.0.0`, `python-dotenv>=1.2.0,<2.0.0`, `pytest>=9.0.0,<10.0.0`, `git`, `gh`.

**Spec:** [docs/superpowers/specs/2026-12-26-langgraph-rag-example-design.md](../specs/2026-12-26-langgraph-rag-example-design.md)

## Global Constraints

- Strictly independent standalone repo (`langgraph-rag-example`) pushed publicly to `https://github.com/AJackTi/langgraph-rag-example`; never touch `ragflow-example` or `langchain-rag-example`.
- Python 3.13.5 isolated `.venv`; CLI-only (zero HTTP server, zero Docker).
- Modern LangGraph v1.3+ (`StateGraph`, `START`, `END`, `add_conditional_edges`, `MemorySaver`, `get_graph().draw_mermaid()`, `.stream()`); zero deprecated legacy chains.
- Symmetric loop bounds: `max_rewrites >= 0` (default `2`, rewrites after initial retrieval; `rewrite_count < max_rewrites`), `max_retries >= 0` (default `2`, repair retries after initial draft; `generation_attempts <= max_retries`), plus LangGraph `recursion_limit`.
- Strict routing: `route_query` routes ONLY conversational greetings/assistant-capability prompts to `direct_answer`, while all factual/knowledge prompts (including out-of-scope prompts) enter `retrieve -> grade_documents -> CRAG -> Self-RAG / fail-closed refuse`; `route_query` also condenses multi-turn follow-ups upfront using bounded `chat_history` (last 6 messages).
- Security hygiene: zero hardcoded secrets, blank `OPENAI_API_KEY=` in `.env.example`, non-mutating `dotenv_values()` loading + `RAG_ENV_FILE`, finite `min_vector_score`, external & internal symlink boundary checks, collision-free `chunk_id`s, atomic UTF-8 JSON BM25 persistence (zero `pickle`), zero local workstation paths in tracked docs.
- Strictly offline verification during build (no Ollama daemon startup or multi-GB model pulls).

## Review Focus

1. **Multi-turn `MemorySaver` state leakage:** Running turn 2 on the same `thread_id` must preserve `chat_history` while cleanly resetting `trace`, `rewrite_count`, `generation_attempts`, `relevant_chunks`, `refused`, and `grounding_feedback`, AND resolving a pronoun follow-up upfront in `route_query` (pinned in Task 4).
2. **Unbounded loops / `max_rewrites=0` / `max_retries=0` / fail-closed refusal:** When `max_rewrites=0` or `max_retries=0` or grounding repeatedly fails, the graph must terminate cleanly via `refuse` with `refused=True` and never leak an ungrounded draft or hit `GraphRecursionError` (pinned in Task 4).
3. **Structured-output resilience on real LLMs & multi-citation verification:** `invoke_structured()` must work cleanly with `FakeAgenticChatModel`, `with_structured_output()` on `ollama`/`openai`, and JSON text fallback; `extract_citations()` must support both `[doc#0]` and `[doc#0, doc#1]` while stripping invented IDs (pinned in Task 3).
4. **Embedding dimension mismatch, missing index, empty/punctuation corpus, invalid config (`NaN`/`inf`, negative `max_rewrites`/`max_retries`):** Must fail fast with `IndexNotFoundError` or `ConfigError`, never raising raw `ChromaError` or `ZeroDivisionError` (pinned in Task 1 & Task 2).
5. **Path traversal / symlink escape & duplicate-stem collision on re-ingest:** Must reject external traversal and skip internal symlinks to dotfiles/non-text files, assign collision-free `chunk_id`s before modifying Chroma, and prove deleted docs vanish from *both* Chroma and `bm25_corpus.json` (pinned in Task 2).

---

## File Structure

```text
langgraph-rag-example/
├── .env.example
├── .gitignore
├── Makefile
├── README.md
├── pyproject.toml
├── docs/superpowers/
│   ├── specs/2026-12-26-langgraph-rag-example-design.md
│   └── plans/2026-12-26-langgraph-rag-example.md
├── data/
│   ├── docs/
│   │   ├── cluster_ops.md
│   │   ├── error_codes.md
│   │   ├── pricing_sla.md
│   │   └── security_compliance.md
│   └── scenarios.json
├── src/langgraph_rag/
│   ├── __init__.py
│   ├── __main__.py
│   ├── config.py
│   ├── providers.py
│   ├── ingest.py
│   ├── retrieval.py
│   ├── nodes.py
│   ├── graph.py
│   ├── eval.py
│   └── cli.py
└── tests/
    ├── test_config_and_providers.py
    ├── test_ingest_and_retrieval.py
    ├── test_nodes.py
    ├── test_graph.py
    └── test_eval_and_cli.py
```

---

### Task 1: Project Scaffold, Configuration & Agentic Providers

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.env.example`, `src/langgraph_rag/__init__.py`, `src/langgraph_rag/config.py`, `src/langgraph_rag/providers.py`
- Test: `tests/test_config_and_providers.py`

**Interfaces:**
- Produces:
  - `ConfigError(ValueError)`, `REFUSAL_MESSAGE: str`, `ProviderName = Literal["fake", "ollama", "openai"]`
  - `Settings` dataclass (`provider`, `chat_model`, `embed_model`, `ollama_base_url`, `openai_api_key`, `openai_base_url`, `docs_dir`, `index_dir`, `chunk_size=500`, `chunk_overlap=80`, `top_k=4`, `max_rewrites=2`, `max_retries=2`, `min_vector_score=None`)
  - `load_settings(env_file: Path | None = None) -> Settings` (non-mutating via `dotenv_values`, supports `RAG_ENV_FILE`)
  - `FakeHashEmbeddings(Embeddings)`, `FakeAgenticChatModel(BaseChatModel)` (deterministic mechanical stub supporting task-tagged routing, doc grading, query rewriting, grounded generation, and grounding grading), `build_embeddings(settings)`, `build_chat_model(settings)`

- [ ] **Step 1:** Create scaffold files + `.venv`, install `-e ".[dev]"`.
- [ ] **Step 2:** Write failing tests in `tests/test_config_and_providers.py` covering defaults, non-mutating `.env`, `.env.example` empty `OPENAI_API_KEY` fail-fast, `NaN`/`inf` `min_vector_score`, negative `max_rewrites`/`max_retries`, `FakeHashEmbeddings`, `FakeAgenticChatModel`, and mocked `ollama`/`openai` wiring.
- [ ] **Step 3:** Run `.venv/bin/pytest tests/test_config_and_providers.py -v` — verify RED.
- [ ] **Step 4:** Implement `config.py` and `providers.py`.
- [ ] **Step 5:** Run `.venv/bin/pytest tests/test_config_and_providers.py -v` — verify GREEN, then commit.

---

### Task 2: NovaDB Bilingual Corpus, Scenarios, Path-Safe Ingestion & Hybrid Retrieval

**Files:**
- Create: `data/docs/{cluster_ops,error_codes,security_compliance,pricing_sla}.md`, `data/scenarios.json`, `src/langgraph_rag/ingest.py`, `src/langgraph_rag/retrieval.py`
- Test: `tests/test_ingest_and_retrieval.py`

**Interfaces:**
- Consumes: `Settings`, `ConfigError` (`config.py`), `build_embeddings` (`providers.py`)
- Produces:
  - `UnsafePathError`, `COLLECTION_NAME = "langgraph_rag_chunks"`, `BM25_CORPUS_FILENAME = "bm25_corpus.json"`, `ChunkRecord`, `IngestStats`, `resolve_safe_path`, `load_documents`, `split_documents_structured`, `save_bm25_corpus`, `load_bm25_corpus`, `ingest_corpus`
  - `IndexNotFoundError`, `RetrievalMode`, `RetrievedChunk`, `tokenize`, `reciprocal_rank_fusion`, `HybridRetriever`

- [ ] **Step 1:** Author 4 NovaDB bilingual Markdown files + `data/scenarios.json` (`s01`..`s06`).
- [ ] **Step 2:** Write failing tests in `tests/test_ingest_and_retrieval.py` covering traversal/external+internal symlink blocking, duplicate-stem subdir `chunk_id` collision safety, Chroma + JSON idempotent reset & deletion verification, Lucene BM25 + empty-token guard, pre-RRF `min_vector_score`, `NaN` score rejection, and dimension-mismatch `IndexNotFoundError`.
- [ ] **Step 3:** Run `.venv/bin/pytest tests/test_ingest_and_retrieval.py -v` — verify RED.
- [ ] **Step 4:** Implement `ingest.py` and `retrieval.py`.
- [ ] **Step 5:** Run `.venv/bin/pytest -v` — verify GREEN, then commit.

---

### Task 3: Structured Agentic Nodes (Adaptive Router, CRAG Grader/Rewriter, Self-RAG Reflection)

**Files:**
- Create: `src/langgraph_rag/nodes.py`
- Test: `tests/test_nodes.py`

**Interfaces:**
- Consumes: `Settings`, `REFUSAL_MESSAGE` (`config.py`), `HybridRetriever`, `RetrievedChunk` (`retrieval.py`), `BaseChatModel` (`langchain_core`)
- Produces:
  - Pydantic schemas: `RouteDecision`, `DocumentGrade`, `GroundingGrade`
  - `extract_citations(text: str, valid_chunk_ids: set[str]) -> list[str]` (supports `[a#0]` and `[a#0, b#1]`)
  - `invoke_structured(llm: BaseChatModel, schema: type[T], messages: list[BaseMessage]) -> T`
  - `format_context(chunks: list[dict[str, Any]]) -> str`
  - `format_history(history: list[dict[str, str]], max_messages: int = 6) -> str`
  - Node builders: `make_nodes(retriever: HybridRetriever, llm: BaseChatModel, settings: Settings, simulate_hallucination_once: bool = False) -> dict[str, Callable]` returning the 8 node callables (`route_query`, `direct_answer`, `retrieve`, `grade_documents`, `rewrite_query`, `generate`, `check_grounding`, `refuse`).

- [ ] **Step 1:** Write failing tests in `tests/test_nodes.py` covering multi-citation extraction `[a#0, b#1]`, `invoke_structured` with `FakeAgenticChatModel` + real-LLM `with_structured_output` + JSON fallback, `route_query` greeting vs factual + upfront follow-up condensation, `grade_documents` filtering noisy chunks, `rewrite_query` counter increment, `generate` with `simulate_hallucination_once`, and `check_grounding` catching uncited drafts.
- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_nodes.py -v` — verify RED.
- [ ] **Step 3:** Implement `src/langgraph_rag/nodes.py`.
- [ ] **Step 4:** Run `.venv/bin/pytest -v` — verify GREEN, then commit.

---

### Task 4: LangGraph `StateGraph`, Conditional Edges, `MemorySaver` & Mermaid Export

**Files:**
- Create: `src/langgraph_rag/graph.py`
- Test: `tests/test_graph.py`

**Interfaces:**
- Consumes: `Settings` (`config.py`), `HybridRetriever` (`retrieval.py`), `make_nodes` (`nodes.py`)
- Produces:
  - `RAGState(TypedDict)`
  - `TurnResult` dataclass (`question`, `route`, `active_query`, `answer`, `citations`, `relevant_chunks`, `rewrite_count`, `generation_attempts`, `grounding_status`, `refused`, `trace`)
  - `build_rag_graph(retriever: HybridRetriever, llm: BaseChatModel, settings: Settings, checkpointer: MemorySaver | None = None, simulate_hallucination_once: bool = False) -> CompiledStateGraph`
  - `export_mermaid(graph: CompiledStateGraph) -> str`
  - `run_rag_turn(graph: CompiledStateGraph, question: str, thread_id: str | None = None, recursion_limit: int = 25) -> TurnResult`

- [ ] **Step 1:** Write failing tests in `tests/test_graph.py` pinning ALL 8 required trajectories:
  1. Direct greeting skips `retrieve` (`route == "direct"`, `rewrite_count == 0`, `refused is False`)
  2. Happy-path grounded RAG (`NDB-1042` → `check_grounding` `supported` → `END` with `[error_codes#...]` citation)
  3. CRAG rewrite recovery (`s03` vague disk-full query → attempt 1 drops noisy docs → `rewrite_query` → attempt 2 hits `NDB-3015`, `rewrite_count >= 1`, `refused is False`)
  4. Self-RAG catches hallucinated draft (`simulate_hallucination_once=True`, `max_retries=2`) → loops to `generate` with feedback → succeeds (`generation_attempts == 2`, `grounding_status == "supported"`)
  5. Self-RAG exhausting `max_retries=0` with `simulate_hallucination_once=True` fails closed via `refuse` (`refused is True`, `answer == REFUSAL_MESSAGE`)
  6. Out-of-scope query (`s06`) exhausts `max_rewrites` cleanly without infinite loop → `refuse` (`refused is True`, `rewrite_count == settings.max_rewrites`)
  7. Multi-turn `MemorySaver` retains `chat_history`, resets per-turn `trace`/`rewrite_count`/`generation_attempts`, AND condenses follow-up (`"Lỗi NDB-2099 xử lý thế nào?"` → `"Chạy lệnh nào để xử lý nó?"` → returns `novadb cert rotate`!)
  8. `export_mermaid()` contains all 8 node names.
- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_graph.py -v` — verify RED.
- [ ] **Step 3:** Implement `src/langgraph_rag/graph.py`.
- [ ] **Step 4:** Run `.venv/bin/pytest -v` — verify GREEN, then commit.

---

### Task 5: Scenario Evaluator, CLI & `Makefile`

**Files:**
- Create: `src/langgraph_rag/eval.py`, `src/langgraph_rag/cli.py`, `src/langgraph_rag/__main__.py`, `Makefile`
- Test: `tests/test_eval_and_cli.py`

**Interfaces:**
- Consumes: `Settings`, `load_settings` (`config.py`), `build_embeddings`, `build_chat_model` (`providers.py`), `ingest_corpus` (`ingest.py`), `HybridRetriever` (`retrieval.py`), `build_rag_graph`, `export_mermaid`, `run_rag_turn` (`graph.py`)
- Produces:
  - `ScenarioCase`, `ScenarioOutcome`, `load_scenarios(path: Path) -> list[ScenarioCase]`, `evaluate_scenarios(...) -> list[ScenarioOutcome]`, `format_scenario_table(outcomes) -> str`
  - `main(argv: list[str] | None = None) -> int` supporting `ingest`, `graph`, `ask`, `chat`, `eval-scenarios`

- [ ] **Step 1:** Write failing tests in `tests/test_eval_and_cli.py` covering `scenarios.json` schema validation, `evaluate_scenarios` (strict `expect_rewrite_in_fake` under `fake` vs outcome-based on real providers), and isolated CLI smoke tests (`ingest`, `graph`, `ask --trace`, `ask --simulate-hallucination --trace`, `eval-scenarios`, plus error on missing index).
- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_eval_and_cli.py -v` — verify RED.
- [ ] **Step 3:** Implement `eval.py`, `cli.py`, `__main__.py`, and `Makefile`.
- [ ] **Step 4:** Run `.venv/bin/pytest -v` — verify GREEN, then commit.

---

### Task 6: Vietnamese Learning Guide (`README.md`), Verification, Independent Review & GitHub Publish

**Files:**
- Create: `README.md`

- [ ] **Step 1:** Write comprehensive Vietnamese `README.md` covering Adaptive RAG, CRAG, Self-RAG, `StateGraph`, `MemorySaver`, Mermaid graph diagram, setup for `fake`/`ollama`/`openai`, 5 step-by-step hands-on labs, security practices, and official links (`langchain-ai/langgraph/tree/main/examples/rag`).
- [ ] **Step 2:** Run full verification (`pytest -v`, `make demo`, security & privacy checks: zero secrets, zero `pickle`, zero `0.0.0.0`, zero `/Users/` paths), commit `README.md`.
- [ ] **Step 3:** Dispatch fresh independent whole-branch Code Reviewer (`code-reviewer.md`), re-grade findings by effect, apply ONE TDD fix pass for any Critical/Important findings, re-verify full test suite, clean up SDD workspace, create public GitHub repo `AJackTi/langgraph-rag-example`, push `main`, and verify `gh repo view`.
