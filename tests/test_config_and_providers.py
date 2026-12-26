import os
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from langgraph_rag.config import ConfigError, Settings, load_settings
from langgraph_rag.providers import (
    FakeAgenticChatModel,
    FakeHashEmbeddings,
    build_chat_model,
    build_embeddings,
)


def test_load_settings_defaults_and_non_mutating_dotenv(monkeypatch, tmp_path):
    for key in [
        "RAG_ENV_FILE",
        "RAG_PROVIDER",
        "RAG_CHAT_MODEL",
        "RAG_EMBED_MODEL",
        "RAG_TOP_K",
        "RAG_MAX_REWRITES",
        "RAG_MAX_RETRIES",
        "RAG_MIN_VECTOR_SCORE",
        "RAG_CHUNK_SIZE",
        "RAG_CHUNK_OVERLAP",
        "OPENAI_API_KEY",
    ]:
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("RAG_PROVIDER=fake\nRAG_MAX_REWRITES=3\n", encoding="utf-8")
    settings = load_settings(env_file=env_file)
    assert settings.provider == "fake"
    assert settings.max_rewrites == 3
    assert settings.max_retries == 2
    assert settings.top_k == 4
    assert settings.min_vector_score is None
    assert "RAG_MAX_REWRITES" not in os.environ


def test_load_settings_example_openai_fails_fast(monkeypatch):
    monkeypatch.setenv("RAG_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        load_settings(env_file=Path(".env.example"))


@pytest.mark.parametrize(
    ("env_key", "bad_value", "match"),
    [
        ("RAG_PROVIDER", "bogus", "RAG_PROVIDER"),
        ("RAG_MAX_REWRITES", "-1", "max_rewrites"),
        ("RAG_MAX_RETRIES", "-1", "max_retries"),
        ("RAG_TOP_K", "0", "top_k"),
        ("RAG_MIN_VECTOR_SCORE", "nan", "RAG_MIN_VECTOR_SCORE"),
        ("RAG_MIN_VECTOR_SCORE", "inf", "RAG_MIN_VECTOR_SCORE"),
    ],
)
def test_load_settings_validation_rejects_bad_values(
    monkeypatch, tmp_path, env_key, bad_value, match
):
    monkeypatch.setenv("RAG_PROVIDER", "fake")
    monkeypatch.setenv(env_key, bad_value)
    with pytest.raises(ConfigError, match=match):
        load_settings(env_file=tmp_path / ".env.missing")


def test_fake_embeddings_are_deterministic_and_unit_length():
    emb = FakeHashEmbeddings(dim=64)
    v1 = emb.embed_query("NDB-1042 PgBouncer pool")
    v2 = emb.embed_query("NDB-1042 PgBouncer pool")
    assert v1 == v2
    assert len(v1) == 64
    norm = sum(x * x for x in v1) ** 0.5
    assert abs(norm - 1.0) < 1e-6


def test_fake_agentic_chat_model_handles_task_tags():
    llm = FakeAgenticChatModel()
    direct = llm.invoke(
        [
            SystemMessage(content="TASK:DIRECT_ANSWER"),
            HumanMessage(content="Xin chào!"),
        ]
    )
    assert "NovaDB" in direct.content

    rewritten = llm.invoke(
        [
            SystemMessage(content="TASK:REWRITE_QUERY"),
            HumanMessage(content="web báo hết chỗ ghi đọc thôi, ổ đầy quá phải làm sao?"),
        ]
    )
    assert "NDB-3015" in rewritten.content or "read-only" in rewritten.content.lower()


def test_build_providers_wires_ollama_and_openai(tmp_path):
    ollama_cfg = Settings(
        provider="ollama",
        chat_model="qwen2.5:3b",
        embed_model="nomic-embed-text",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key=None,
        openai_base_url=None,
        docs_dir=tmp_path,
        index_dir=tmp_path / ".chroma",
    )
    with patch("langgraph_rag.providers.ChatOllama") as m_chat, patch(
        "langgraph_rag.providers.OllamaEmbeddings"
    ) as m_emb:
        build_chat_model(ollama_cfg)
        build_embeddings(ollama_cfg)
        m_chat.assert_called_once_with(
            model="qwen2.5:3b", base_url="http://127.0.0.1:11434", temperature=0
        )
        m_emb.assert_called_once_with(
            model="nomic-embed-text", base_url="http://127.0.0.1:11434"
        )

    openai_cfg = Settings(
        provider="openai",
        chat_model="gpt-4o-mini",
        embed_model="text-embedding-3-small",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key="sk-test-placeholder",
        openai_base_url="https://api.example.com/v1",
        docs_dir=tmp_path,
        index_dir=tmp_path / ".chroma",
    )
    with patch("langgraph_rag.providers.ChatOpenAI") as m_chat, patch(
        "langgraph_rag.providers.OpenAIEmbeddings"
    ) as m_emb:
        build_chat_model(openai_cfg)
        build_embeddings(openai_cfg)
        m_chat.assert_called_once_with(
            model="gpt-4o-mini",
            api_key="sk-test-placeholder",
            base_url="https://api.example.com/v1",
            temperature=0,
        )
        m_emb.assert_called_once_with(
            model="text-embedding-3-small",
            api_key="sk-test-placeholder",
            base_url="https://api.example.com/v1",
        )
