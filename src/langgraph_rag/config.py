"""Configuration loading and validation for langgraph-rag-example."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values

ProviderName = Literal["fake", "ollama", "openai"]

REFUSAL_MESSAGE = (
    "Tôi không tìm thấy đủ bằng chứng đáng tin cậy trong tài liệu NovaDB "
    "để trả lời câu hỏi này."
)

CAPABILITY_MESSAGE = (
    "Xin chào! Mình là trợ lý Agentic RAG (LangGraph) cho tài liệu NovaDB. "
    "Bạn có thể hỏi về mã lỗi (NDB-1042, NDB-2099, NDB-3015), vận hành cụm, "
    "bảo mật mã hóa, hoặc bảng giá & cam kết SLA."
)

_DEFAULT_MODELS: dict[ProviderName, tuple[str, str]] = {
    "fake": ("fake-agentic", "fake-hash-128"),
    "ollama": ("qwen2.5:3b", "nomic-embed-text"),
    "openai": ("gpt-4o-mini", "text-embedding-3-small"),
}

_VALID_PROVIDERS: set[str] = set(_DEFAULT_MODELS.keys())


class ConfigError(ValueError):
    """Raised when environment or runtime configuration is invalid."""


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings for the LangGraph Agentic RAG pipeline."""

    provider: ProviderName
    chat_model: str
    embed_model: str
    ollama_base_url: str
    openai_api_key: str | None
    openai_base_url: str | None
    docs_dir: Path
    index_dir: Path
    chunk_size: int = 500
    chunk_overlap: int = 80
    top_k: int = 4
    max_rewrites: int = 2
    max_retries: int = 2
    min_vector_score: float | None = None
    openai_embed_base_url: str | None = None
    openai_embed_api_key: str | None = None

    def __post_init__(self) -> None:
        if self.provider not in _VALID_PROVIDERS:
            raise ConfigError(
                f"Invalid RAG_PROVIDER={self.provider!r}. "
                f"Expected one of: {', '.join(sorted(_VALID_PROVIDERS))}."
            )
        if self.chunk_size <= 0:
            raise ConfigError(
                f"Invalid RAG_CHUNK_SIZE={self.chunk_size}. Must be > 0."
            )
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ConfigError(
                f"Invalid chunk overlap ({self.chunk_overlap}): "
                f"must satisfy 0 <= overlap < chunk_size ({self.chunk_size})."
            )
        if self.top_k <= 0:
            raise ConfigError(f"Invalid top_k={self.top_k}. Must be > 0.")
        if self.max_rewrites < 0:
            raise ConfigError(
                f"Invalid max_rewrites={self.max_rewrites}. Must be >= 0."
            )
        if self.max_retries < 0:
            raise ConfigError(
                f"Invalid max_retries={self.max_retries}. Must be >= 0."
            )
        if self.min_vector_score is not None and not math.isfinite(
            self.min_vector_score
        ):
            raise ConfigError(
                f"Invalid RAG_MIN_VECTOR_SCORE={self.min_vector_score!r}. "
                "Must be a finite float."
            )
        if self.provider == "openai" and not (
            self.openai_api_key and self.openai_api_key.strip()
        ):
            raise ConfigError(
                "OPENAI_API_KEY is required when RAG_PROVIDER=openai. "
                "Set it in your environment or .env file."
            )
        if self.openai_embed_base_url and not self.openai_embed_api_key:
            # Never send the chat provider's key to a different embedding host.
            raise ConfigError(
                "RAG_EMBED_API_KEY is required when RAG_EMBED_BASE_URL is set."
            )


def _get_env(env_map: dict[str, str], name: str, default: str = "") -> str:
    return env_map.get(name, default).strip()


def _parse_int(env_map: dict[str, str], name: str, default: int) -> int:
    raw = _get_env(env_map, name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"Invalid integer for {name}={raw!r}.") from exc


def _parse_optional_float(env_map: dict[str, str], name: str) -> float | None:
    raw = _get_env(env_map, name)
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError as exc:
        raise ConfigError(f"Invalid float for {name}={raw!r}.") from exc
    if not math.isfinite(val):
        raise ConfigError(f"Invalid float for {name}={raw!r}. Must be finite.")
    return val


def load_settings(env_file: Path | None = None) -> Settings:
    """Load settings from optional `.env` and process env without mutating `os.environ`."""
    if env_file is not None:
        target_env = env_file
    else:
        env_override = os.getenv("RAG_ENV_FILE", "").strip()
        target_env = Path(env_override) if env_override else Path(".env")

    merged: dict[str, str] = {}
    if target_env.is_file():
        for k, v in dotenv_values(target_env).items():
            if v is not None:
                merged[k] = v
    merged.update(os.environ)

    raw_provider = _get_env(merged, "RAG_PROVIDER", "fake").lower() or "fake"
    if raw_provider not in _VALID_PROVIDERS:
        raise ConfigError(
            f"Invalid RAG_PROVIDER={raw_provider!r}. "
            f"Expected one of: {', '.join(sorted(_VALID_PROVIDERS))}."
        )
    provider: ProviderName = raw_provider  # type: ignore[assignment]

    default_chat, default_embed = _DEFAULT_MODELS[provider]
    return Settings(
        provider=provider,
        chat_model=_get_env(merged, "RAG_CHAT_MODEL") or default_chat,
        embed_model=_get_env(merged, "RAG_EMBED_MODEL") or default_embed,
        ollama_base_url=_get_env(merged, "OLLAMA_BASE_URL")
        or "http://127.0.0.1:11434",
        openai_api_key=_get_env(merged, "OPENAI_API_KEY") or None,
        openai_base_url=_get_env(merged, "OPENAI_BASE_URL") or None,
        docs_dir=Path(_get_env(merged, "RAG_DOCS_DIR") or "data/docs"),
        index_dir=Path(_get_env(merged, "RAG_INDEX_DIR") or ".chroma"),
        chunk_size=_parse_int(merged, "RAG_CHUNK_SIZE", 500),
        chunk_overlap=_parse_int(merged, "RAG_CHUNK_OVERLAP", 80),
        top_k=_parse_int(merged, "RAG_TOP_K", 4),
        max_rewrites=_parse_int(merged, "RAG_MAX_REWRITES", 2),
        max_retries=_parse_int(merged, "RAG_MAX_RETRIES", 2),
        min_vector_score=_parse_optional_float(merged, "RAG_MIN_VECTOR_SCORE"),
        openai_embed_base_url=_get_env(merged, "RAG_EMBED_BASE_URL") or None,
        openai_embed_api_key=_get_env(merged, "RAG_EMBED_API_KEY") or None,
    )
