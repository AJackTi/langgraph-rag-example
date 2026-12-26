from pathlib import Path
from unittest.mock import patch

import pytest

from langgraph_rag.cli import main
from langgraph_rag.config import Settings
from langgraph_rag.eval import (
    evaluate_scenarios,
    format_scenario_table,
    load_scenarios,
)
from langgraph_rag.graph import TurnResult
from langgraph_rag.providers import FakeAgenticChatModel


def test_load_scenarios_validates_schema_and_malformed_json(tmp_path):
    scenarios = load_scenarios(Path("data/scenarios.json"))
    assert len(scenarios) == 6
    assert any(s.expected_route == "direct" for s in scenarios)
    assert any(s.expected_refused for s in scenarios)
    assert any(s.expect_rewrite_in_fake for s in scenarios)

    bad = tmp_path / "bad.json"
    bad.write_text('[{"wrong": 1}]', encoding="utf-8")
    with pytest.raises(ValueError, match="scenario"):
        load_scenarios(bad)


def test_evaluate_scenarios_allows_zero_rewrites_on_real_provider_when_grounded(tmp_path):
    scenarios = load_scenarios(Path("data/scenarios.json"))
    s03 = [s for s in scenarios if s.id == "s03"]

    fake_settings = Settings(
        provider="fake",
        chat_model="fake-agentic",
        embed_model="fake-hash-128",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key=None,
        openai_base_url=None,
        docs_dir=tmp_path,
        index_dir=tmp_path / ".chroma",
    )
    ollama_settings = Settings(
        provider="ollama",
        chat_model="qwen2.5:3b",
        embed_model="nomic-embed-text",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key=None,
        openai_base_url=None,
        docs_dir=tmp_path,
        index_dir=tmp_path / ".chroma",
    )

    grounded_zero_rewrite = TurnResult(
        question=s03[0].question,
        route="retrieve",
        active_query=s03[0].question,
        answer="NDB-3015 read-only [error_codes#3]",
        citations=["error_codes#3"],
        relevant_chunks=[
            {"chunk_id": "error_codes#3", "metadata": {"source": "error_codes.md"}}
        ],
        rewrite_count=0,
        generation_attempts=1,
        grounding_status="supported",
        refused=False,
        trace=[],
    )

    with patch("langgraph_rag.eval.run_rag_turn", return_value=grounded_zero_rewrite):
        fake_outcomes = evaluate_scenarios(s03, graph=object(), settings=fake_settings)
        real_outcomes = evaluate_scenarios(s03, graph=object(), settings=ollama_settings)

    # Under fake mode, s03 MUST exercise rewrite_query; on real embeddings, 0 rewrites still passes if grounded
    assert fake_outcomes[0].passed is False
    assert real_outcomes[0].passed is True
    table = format_scenario_table(real_outcomes)
    assert "s03" in table and "PASS" in table


def test_cli_end_to_end_smoke_isolated_from_local_dotenv(monkeypatch, tmp_path, capsys):
    for key in [
        "RAG_CHAT_MODEL",
        "RAG_EMBED_MODEL",
        "RAG_DOCS_DIR",
        "RAG_CHUNK_SIZE",
        "RAG_CHUNK_OVERLAP",
        "RAG_TOP_K",
        "RAG_MAX_REWRITES",
        "RAG_MAX_RETRIES",
        "RAG_MIN_VECTOR_SCORE",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RAG_ENV_FILE", str(tmp_path / ".env.missing"))
    monkeypatch.setenv("RAG_PROVIDER", "fake")
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / ".chroma"))

    # 1. ask with blank query or before ingest fails cleanly
    assert main(["ask", "   "]) != 0
    assert "empty" in capsys.readouterr().err.lower()

    assert main(["ask", "Lỗi NDB-1042?"]) != 0
    assert "ingest" in capsys.readouterr().err.lower()

    # 2. ingest -> graph -> ask --trace -> ask --simulate-hallucination -> eval-scenarios
    assert main(["ingest"]) == 0
    assert "chunks" in capsys.readouterr().out.lower()

    assert main(["graph"]) == 0
    mermaid_out = capsys.readouterr().out
    assert "route_query" in mermaid_out and "check_grounding" in mermaid_out

    assert main(["ask", "Lỗi NDB-1042 là gì?", "--trace"]) == 0
    ask_out = capsys.readouterr().out
    assert "NDB-1042" in ask_out and "check_grounding" in ask_out

    assert main(["ask", "Lỗi NDB-1042 là gì?", "--simulate-hallucination", "--trace"]) == 0
    sim_out = capsys.readouterr().out
    assert "check_grounding -> unsupported" in sim_out
    assert "check_grounding -> supported" in sim_out

    assert main(["eval-scenarios"]) == 0
    eval_out = capsys.readouterr().out
    assert "6/6" in eval_out
    assert "s03" in eval_out and "s06" in eval_out


def test_chat_survives_a_failed_turn_and_keeps_history(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RAG_ENV_FILE", str(tmp_path / ".env.missing"))
    monkeypatch.setenv("RAG_PROVIDER", "fake")
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / ".chroma"))
    monkeypatch.delenv("RAG_DOCS_DIR", raising=False)
    assert main(["ingest"]) == 0

    class FlakyModel(FakeAgenticChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if "BOOM" in str(messages[-1].content).rsplit("Question:", 1)[-1]:
                raise ConnectionError("provider offline")
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    monkeypatch.setattr("langgraph_rag.cli.build_chat_model", lambda settings: FlakyModel())
    turns = iter(["Lỗi NDB-2099 là gì?", "BOOM", "Chạy lệnh nào để xử lý nó?", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(turns))
    capsys.readouterr()

    assert main(["chat", "--trace"]) == 0
    captured = capsys.readouterr()
    assert "ConnectionError: provider offline" in captured.err
    assert "condensed_followup_with_NDB-2099" in captured.out
