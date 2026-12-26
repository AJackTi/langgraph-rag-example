from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from langgraph_rag.config import REFUSAL_MESSAGE, Settings
from langgraph_rag.ingest import ingest_corpus
from langgraph_rag.nodes import (
    DocumentGrade,
    GroundingGrade,
    RouteDecision,
    extract_citations,
    invoke_structured,
    make_nodes,
)
from langgraph_rag.providers import FakeAgenticChatModel, FakeHashEmbeddings
from langgraph_rag.retrieval import HybridRetriever


def _build_env(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "error_codes.md").write_text(
        "# Errors\n\n### NDB-2099\nChứng chỉ TLS hết hạn. Chạy `novadb cert rotate`.\n\n"
        "### NDB-3015\nCụm chuyển sang read-only khi dung lượng vượt 90%.\n",
        encoding="utf-8",
    )
    settings = Settings(
        provider="fake",
        chat_model="fake-agentic",
        embed_model="fake-hash-128",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key=None,
        openai_base_url=None,
        docs_dir=docs,
        index_dir=tmp_path / ".chroma",
    )
    emb = FakeHashEmbeddings()
    ingest_corpus(settings, embeddings=emb)
    retriever = HybridRetriever(settings, embeddings=emb)
    return settings, retriever


def test_extract_citations_supports_single_and_multi_citations():
    valid = {"error_codes#0", "error_codes#1", "pricing_sla#0"}
    text = "Xem [error_codes#0, error_codes#1], [fake#9], và [pricing_sla#0] lại [error_codes#0]."
    assert extract_citations(text, valid) == [
        "error_codes#0",
        "error_codes#1",
        "pricing_sla#0",
    ]


def test_invoke_structured_handles_fake_real_and_json_fallback():
    # 1. FakeAgenticChatModel returns JSON parsed cleanly into Pydantic schema
    fake_llm = FakeAgenticChatModel()
    decision = invoke_structured(
        fake_llm,
        RouteDecision,
        [
            SystemMessage(content="TASK:ROUTE_QUERY"),
            HumanMessage(content="History:\n(none)\nQuestion:\nXin chào bạn"),
        ],
    )
    assert isinstance(decision, RouteDecision)
    assert decision.route == "direct"

    # 2. Real LLM path uses with_structured_output when available
    real_llm = MagicMock()
    structured_runnable = MagicMock()
    structured_runnable.invoke.return_value = DocumentGrade(relevant=True, reason="ok")
    real_llm.with_structured_output.return_value = structured_runnable
    grade = invoke_structured(real_llm, DocumentGrade, [HumanMessage(content="test")])
    assert grade.relevant is True
    real_llm.with_structured_output.assert_called_once_with(DocumentGrade)

    # 3. Fallback parses JSON text if with_structured_output raises (e.g. tiny Ollama model)
    fallback_llm = MagicMock()
    fallback_llm.with_structured_output.side_effect = NotImplementedError("no tools")
    fallback_llm.invoke.return_value = AIMessage(
        content='```json\n{"supported": false, "feedback": "no citation"}\n```'
    )
    g2 = invoke_structured(fallback_llm, GroundingGrade, [HumanMessage(content="test")])
    assert g2.supported is False
    assert "citation" in g2.feedback


def test_invoke_structured_falls_back_on_http_400_and_parses_prose_with_braces_and_list_blocks():
    class FakeBadRequestError(Exception):
        status_code = 400

    llm = MagicMock()
    llm.with_structured_output.side_effect = FakeBadRequestError("json_schema unsupported")
    llm.invoke.return_value = AIMessage(
        content=[
            {
                "type": "text",
                "text": (
                    'Lưu ý {không phải json} trước.\n'
                    '{"supported": true, "feedback": "verified"}\n'
                    'Ghi chú {khác} sau.'
                ),
            }
        ]
    )
    grade = invoke_structured(llm, GroundingGrade, [HumanMessage(content="check")])
    assert grade.supported is True
    assert grade.feedback == "verified"


def test_nodes_route_condense_grade_rewrite_generate_and_check_grounding(tmp_path):
    settings, retriever = _build_env(tmp_path)
    llm = FakeAgenticChatModel()
    nodes = make_nodes(retriever, llm, settings, simulate_hallucination_once=True)

    # Upfront multi-turn follow-up condensation in route_query
    routed = nodes["route_query"](
        {
            "question": "Chạy lệnh nào để xử lý nó?",
            "chat_history": [
                {"role": "user", "content": "Lỗi NDB-2099 là gì?"},
                {"role": "assistant", "content": "Lỗi NDB-2099 do TLS hết hạn."},
            ],
            "trace": [],
        }
    )
    assert routed["route"] == "retrieve"
    assert "NDB-2099" in routed["active_query"]

    # Retrieve + grade_documents drops unrelated chunks
    ret_out = nodes["retrieve"]({"active_query": routed["active_query"], "trace": []})
    assert ret_out["retrieved_chunks"]
    graded = nodes["grade_documents"](
        {
            "active_query": routed["active_query"],
            "retrieved_chunks": ret_out["retrieved_chunks"],
            "trace": [],
        }
    )
    assert graded["relevant_chunks"]
    assert all("NDB-2099" in c["content"] for c in graded["relevant_chunks"])

    # simulate_hallucination_once injects uncited draft on attempt 1 -> check_grounding rejects it
    gen1 = nodes["generate"](
        {
            "question": "Chạy lệnh nào để xử lý NDB-2099?",
            "active_query": routed["active_query"],
            "relevant_chunks": graded["relevant_chunks"],
            "chat_history": [],
            "generation_attempts": 0,
            "grounding_feedback": "",
            "trace": [],
        }
    )
    assert gen1["generation_attempts"] == 1
    assert gen1["citations"] == []

    chk1 = nodes["check_grounding"](
        {
            "question": "Chạy lệnh nào để xử lý NDB-2099?",
            "relevant_chunks": graded["relevant_chunks"],
            "generation": gen1["generation"],
            "citations": gen1["citations"],
            "chat_history": [],
            "trace": [],
        }
    )
    assert chk1["grounding_status"] == "unsupported"

    # Attempt 2 generates properly cited grounded answer -> check_grounding accepts it
    gen2 = nodes["generate"](
        {
            "question": "Chạy lệnh nào để xử lý NDB-2099?",
            "active_query": routed["active_query"],
            "relevant_chunks": graded["relevant_chunks"],
            "chat_history": [],
            "generation_attempts": gen1["generation_attempts"],
            "grounding_feedback": chk1["grounding_feedback"],
            "trace": [],
        }
    )
    assert gen2["generation_attempts"] == 2
    assert gen2["citations"]

    chk2 = nodes["check_grounding"](
        {
            "question": "Chạy lệnh nào để xử lý NDB-2099?",
            "relevant_chunks": graded["relevant_chunks"],
            "generation": gen2["generation"],
            "citations": gen2["citations"],
            "chat_history": [],
            "trace": [],
        }
    )
    assert chk2["grounding_status"] == "supported"
    assert len(chk2["chat_history"]) == 2

    # Refuse node fails closed and appends history
    refused = nodes["refuse"]({"question": "Mars?", "chat_history": [], "trace": []})
    assert refused["refused"] is True
    assert refused["generation"] == REFUSAL_MESSAGE
    assert len(refused["chat_history"]) == 2
