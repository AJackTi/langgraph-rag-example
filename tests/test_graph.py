from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from langgraph_rag.config import REFUSAL_MESSAGE, Settings
from langgraph_rag.graph import build_rag_graph, export_mermaid, run_rag_turn
from langgraph_rag.ingest import ingest_corpus
from langgraph_rag.providers import FakeAgenticChatModel, FakeHashEmbeddings
from langgraph_rag.retrieval import HybridRetriever


def _setup_real_corpus(
    tmp_path: Path,
    max_rewrites: int = 2,
    max_retries: int = 2,
):
    settings = Settings(
        provider="fake",
        chat_model="fake-agentic",
        embed_model="fake-hash-128",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key=None,
        openai_base_url=None,
        docs_dir=Path("data/docs"),
        index_dir=tmp_path / ".chroma",
        max_rewrites=max_rewrites,
        max_retries=max_retries,
    )
    emb = FakeHashEmbeddings()
    ingest_corpus(settings, embeddings=emb)
    retriever = HybridRetriever(settings, embeddings=emb)
    llm = FakeAgenticChatModel()
    return settings, retriever, llm


def test_graph_direct_greeting_skips_retrieval(tmp_path):
    settings, retriever, llm = _setup_real_corpus(tmp_path)
    graph = build_rag_graph(retriever, llm, settings)

    res = run_rag_turn(graph, "Xin chào, bạn có thể giúp gì cho tôi?")
    assert res.route == "direct"
    assert res.refused is False
    assert res.rewrite_count == 0
    assert res.generation_attempts == 0
    assert "NovaDB" in res.answer
    assert any("direct_answer" in step for step in res.trace)
    assert not any(step.startswith("retrieve ") for step in res.trace)


def test_graph_happy_path_grounded_rag(tmp_path):
    settings, retriever, llm = _setup_real_corpus(tmp_path)
    graph = build_rag_graph(retriever, llm, settings)

    res = run_rag_turn(graph, "Lỗi NDB-1042 nguyên nhân là gì và xử lý thế nào?")
    assert res.route == "retrieve"
    assert res.refused is False
    assert res.rewrite_count == 0
    assert res.generation_attempts == 1
    assert res.grounding_status == "supported"
    assert any(cid.startswith("error_codes#") for cid in res.citations)
    assert "NDB-1042" in res.answer


def test_graph_crag_query_rewrite_recovers_vague_disk_query(tmp_path):
    settings, retriever, llm = _setup_real_corpus(tmp_path, max_rewrites=2)
    graph = build_rag_graph(retriever, llm, settings)

    res = run_rag_turn(
        graph, "web báo hết chỗ ghi đọc thôi, ổ đầy quá phải làm sao?"
    )
    assert res.route == "retrieve"
    assert res.refused is False
    assert res.rewrite_count >= 1
    assert res.grounding_status == "supported"
    assert "NDB-3015" in res.answer
    assert any(cid.startswith("error_codes#") for cid in res.citations)
    assert any("rewrite_query" in step for step in res.trace)


def test_graph_self_rag_catches_hallucination_and_repairs_on_retry(tmp_path):
    settings, retriever, llm = _setup_real_corpus(tmp_path, max_retries=2)
    graph = build_rag_graph(
        retriever, llm, settings, simulate_hallucination_once=True
    )

    res = run_rag_turn(graph, "Lỗi NDB-1042 xử lý thế nào?")
    assert res.refused is False
    assert res.generation_attempts == 2
    assert res.grounding_status == "supported"
    assert res.citations
    assert any("unsupported" in step for step in res.trace)
    assert any("supported" in step for step in res.trace)


def test_graph_self_rag_exhausting_max_retries_fails_closed(tmp_path):
    settings, retriever, llm = _setup_real_corpus(tmp_path, max_retries=0)
    graph = build_rag_graph(
        retriever, llm, settings, simulate_hallucination_once=True
    )

    res = run_rag_turn(graph, "Lỗi NDB-1042 xử lý thế nào?")
    assert res.refused is True
    assert res.generation_attempts == 1
    assert res.answer == REFUSAL_MESSAGE
    assert res.citations == []
    assert any("refuse" in step for step in res.trace)


def test_graph_out_of_scope_exhausts_max_rewrites_and_refuses(tmp_path):
    settings, retriever, llm = _setup_real_corpus(tmp_path, max_rewrites=2)
    graph = build_rag_graph(retriever, llm, settings)

    res = run_rag_turn(
        graph, "NovaDB có hỗ trợ chạy máy chủ dưới đáy đại dương không?"
    )
    assert res.route == "retrieve"
    assert res.refused is True
    assert res.rewrite_count == 2
    assert res.answer == REFUSAL_MESSAGE
    assert res.citations == []


def test_graph_memory_saver_persists_history_resets_turn_and_resolves_followup(
    tmp_path,
):
    settings, retriever, llm = _setup_real_corpus(tmp_path)
    checkpointer = MemorySaver()
    graph = build_rag_graph(retriever, llm, settings, checkpointer=checkpointer)

    turn1 = run_rag_turn(graph, "Lỗi NDB-2099 là gì?", thread_id="thread-42")
    assert turn1.refused is False
    assert "NDB-2099" in turn1.answer
    turn1_trace_len = len(turn1.trace)

    # Turn 2 uses pronoun "nó" -> route_query condenses upfront via MemorySaver chat_history
    turn2 = run_rag_turn(
        graph, "Chạy lệnh nào để xử lý nó?", thread_id="thread-42"
    )
    assert turn2.refused is False
    assert "NDB-2099" in turn2.active_query
    assert "novadb cert rotate" in turn2.answer
    assert turn2.rewrite_count == 0
    assert turn2.generation_attempts == 1
    # Per-turn trace must reset (not accumulate Turn 1's trace)
    assert len(turn2.trace) == turn1_trace_len


def test_export_mermaid_lists_all_eight_nodes(tmp_path):
    settings, retriever, llm = _setup_real_corpus(tmp_path)
    graph = build_rag_graph(retriever, llm, settings)
    mermaid = export_mermaid(graph)
    for node_name in [
        "route_query",
        "direct_answer",
        "retrieve",
        "grade_documents",
        "rewrite_query",
        "generate",
        "check_grounding",
        "refuse",
    ]:
        assert node_name in mermaid


def test_graph_refuses_short_and_brand_name_out_of_scope_queries(tmp_path):
    settings, retriever, llm = _setup_real_corpus(tmp_path, max_rewrites=2)
    graph = build_rag_graph(retriever, llm, settings)

    for q in ["Phở?", "NovaDB bitcoin?"]:
        res = run_rag_turn(graph, q)
        assert res.refused is True, f"Expected refusal for {q!r}, got {res.answer!r}"
        assert res.answer == REFUSAL_MESSAGE


def test_graph_explicit_llm_refusal_stops_without_burning_retries(tmp_path):
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class RefusingGenerateModel(FakeAgenticChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            system_text = "\n".join(str(m.content) for m in messages[:-1])
            if self._extract_task(system_text) == "GENERATE":
                return ChatResult(
                    generations=[ChatGeneration(message=AIMessage(content=REFUSAL_MESSAGE))]
                )
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    settings, retriever, _ = _setup_real_corpus(tmp_path, max_retries=2)
    graph = build_rag_graph(retriever, RefusingGenerateModel(), settings)

    res = run_rag_turn(graph, "Lỗi NDB-1042 là gì?")
    assert res.refused is True
    assert res.generation_attempts == 1
    assert res.answer == REFUSAL_MESSAGE
