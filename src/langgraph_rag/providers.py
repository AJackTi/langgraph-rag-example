"""LLM and Embedding providers for LangGraph Agentic RAG (fake, Ollama, OpenAI)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langgraph_rag.config import REFUSAL_MESSAGE, Settings

TOKEN_PATTERN = re.compile(r"[\w]+(?:[.-][\w]+)*", re.UNICODE)
CODE_PATTERN = re.compile(
    r"^[a-z]{2,10}(?:[-.][a-z0-9]+)*[-.]\d[\w.-]*$", re.IGNORECASE
)
CHUNK_HEADER_PATTERN = re.compile(r"^\[([^\[\]\s]+#[^\[\]\s]+)\]\s*(.*)$")
CITATION_BRACKET_PATTERN = re.compile(r"\[([^\[\]]+)\]")

_STOPWORDS = frozenset(
    {
        "là", "gì", "của", "và", "các", "cho", "trong", "khi", "có", "không",
        "được", "với", "từ", "đến", "về", "như", "thế", "nào", "bao", "nhiêu",
        "mấy", "ở", "đâu", "thì", "một", "những", "này", "đó", "để", "hay",
        "hoặc", "tại", "sao", "ra", "bị", "do", "sau", "trước", "vào", "tôi",
        "bạn", "thể", "cần", "làm", "phải", "xử", "lý",
        "la", "gi", "cua", "va", "cac", "co", "khong", "duoc", "voi", "nhu",
        "the", "nao", "bao", "nhieu", "may", "o", "dau", "thi", "mot", "nay",
        "de", "tai", "hom", "can", "lam", "phai", "xu", "ly",
        "is", "are", "was", "were", "what", "how", "when", "where", "why",
        "who", "which", "and", "for", "with", "from", "that", "this", "to",
        "of", "in", "on", "at", "by", "an", "a", "do", "does", "did", "can",
    }
)

_GREETING_PATTERN = re.compile(
    r"\b(?:xin chào|chào bạn|(?:hello|hi|hey)(?: there)?|bạn là ai|bạn có thể giúp gì"
    r"|giúp gì cho tôi|what can you (?:do|help)(?: me)?(?: with)?)\b",
    re.IGNORECASE | re.UNICODE,
)

_FOLLOWUP_PATTERN = re.compile(
    r"(?:^|\W)(?:nó|lỗi đó|cái đó|gói đó|dịch vụ đó|it|that)(?:$|\W)",
    re.IGNORECASE | re.UNICODE,
)


def tokenize_text(text: str) -> list[str]:
    """Unicode-aware tokenizer preserving technical codes like `ndb-1042`."""
    return [tok.lower() for tok in TOKEN_PATTERN.findall(unicodedata.normalize("NFC", text))]


def meaningful_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in tokenize_text(text)
        if len(tok) >= 2 and tok not in _STOPWORDS
    }


def extract_codes(text: str) -> list[str]:
    return [tok for tok in TOKEN_PATTERN.findall(text) if CODE_PATTERN.match(tok)]


class FakeHashEmbeddings(Embeddings):
    """Deterministic local token-hashing embeddings for offline dry-runs & CI."""

    def __init__(self, dim: int = 128) -> None:
        if dim <= 0:
            raise ValueError("dim must be > 0")
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize_text(text)
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class FakeAgenticChatModel(BaseChatModel):
    """Deterministic offline chat stub for exercising all LangGraph RAG paths.

    Dispatches on explicit `TASK:<NAME>` tags placed at the top of system prompts:
    - `TASK:ROUTE_QUERY`     -> JSON `{"route", "standalone_query", "reason"}`
    - `TASK:GRADE_DOCUMENT`  -> JSON `{"relevant", "reason"}`
    - `TASK:REWRITE_QUERY`   -> rewritten retrieval query text
    - `TASK:GENERATE`        -> grounded answer with inline `[chunk_id]` citations
    - `TASK:CHECK_GROUNDING` -> JSON `{"supported", "feedback"}`
    """

    @property
    def _llm_type(self) -> str:
        return "fake-agentic"

    @staticmethod
    def _extract_task(system_text: str) -> str:
        for line in system_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("TASK:"):
                return stripped.split(":", 1)[1].strip().upper()
        return "GENERATE"

    @staticmethod
    def _parse_context_blocks(text: str) -> list[tuple[str, str]]:
        blocks: list[tuple[str, list[str]]] = []
        current_id: str | None = None
        current_lines: list[str] = []

        for raw_line in text.splitlines():
            line = raw_line.strip()
            match = CHUNK_HEADER_PATTERN.match(line)
            if match:
                if current_id is not None:
                    blocks.append((current_id, current_lines))
                current_id = match.group(1).strip()
                remainder = match.group(2).strip()
                if remainder and not (
                    remainder.startswith("(source=") and remainder.endswith(")")
                ):
                    current_lines = [remainder]
                else:
                    current_lines = []
            elif current_id is not None and line:
                current_lines.append(line)

        if current_id is not None:
            blocks.append((current_id, current_lines))
        return [(cid, " ".join(lines).strip()) for cid, lines in blocks if lines]

    @staticmethod
    def _extract_labeled_section(text: str, label: str, next_labels: tuple[str, ...]) -> str:
        marker = f"{label}:"
        start = text.find(marker)
        if start == -1:
            return ""
        body_start = start + len(marker)
        end = len(text)
        for nxt in next_labels:
            idx = text.find(f"\n{nxt}:", body_start)
            if idx != -1 and idx < end:
                end = idx
        return re.sub(r"</?context>", "", text[body_start:end]).strip()

    def _handle_route_query(self, human_text: str) -> str:
        history = self._extract_labeled_section(human_text, "History", ("Question",))
        question = self._extract_labeled_section(human_text, "Question", ()) or human_text.strip()
        has_codes = bool(extract_codes(question))

        is_greeting = (
            not has_codes
            and bool(_GREETING_PATTERN.search(question))
            # A greeting followed by a real question must still go through retrieval.
            and not meaningful_tokens(_GREETING_PATTERN.sub(" ", question))
        )
        if is_greeting:
            return json.dumps(
                {
                    "route": "direct",
                    "standalone_query": question,
                    "reason": "greeting_or_assistant_capability",
                },
                ensure_ascii=False,
            )

        standalone = question
        reason = "knowledge_query"
        if history and not has_codes and _FOLLOWUP_PATTERN.search(question):
            user_lines = "\n".join(
                line for line in history.splitlines() if line.lower().startswith("user:")
            )
            prev_codes = extract_codes(user_lines) or extract_codes(history)
            if prev_codes:
                topic = prev_codes[-1]
                standalone = f"{question} ({topic})"
                reason = f"condensed_followup_with_{topic}"
            else:
                prev_tokens = sorted(meaningful_tokens(user_lines or history))
                if prev_tokens:
                    standalone = f"{question} ({' '.join(prev_tokens[:3])})"
                    reason = "condensed_followup_from_history"

        return json.dumps(
            {
                "route": "retrieve",
                "standalone_query": standalone,
                "reason": reason,
            },
            ensure_ascii=False,
        )

    def _handle_grade_document(self, human_text: str) -> str:
        query = self._extract_labeled_section(human_text, "Query", ("Document",))
        doc = self._extract_labeled_section(human_text, "Document", ())
        q_tokens = meaningful_tokens(query)
        d_tokens = meaningful_tokens(doc)
        q_codes = {c.lower() for c in extract_codes(query)}
        d_codes = {c.lower() for c in extract_codes(doc)}

        overlap = q_tokens & d_tokens
        specific_q = q_tokens - {"novadb"}
        specific_overlap = specific_q & d_tokens
        code_hit = bool(q_codes & d_codes)
        ratio = len(overlap) / max(len(q_tokens), 1)
        relevant = bool(specific_q) and (
            code_hit
            or (len(specific_overlap) >= 2 and ratio >= 0.45)
            or (len(q_tokens) <= 2 and specific_overlap == specific_q)
        )
        reason = (
            f"code_match({sorted(q_codes & d_codes)})"
            if code_hit
            else f"overlap={len(overlap)}/{len(q_tokens)} ({ratio:.2f})"
        )
        return json.dumps({"relevant": relevant, "reason": reason}, ensure_ascii=False)

    def _handle_rewrite_query(self, human_text: str) -> str:
        orig = (
            self._extract_labeled_section(
                human_text, "OriginalQuestion", ("PreviousQuery", "History")
            )
            or human_text.strip()
        )
        lowered = orig.lower()

        # Transparent rule-based expansion strictly for the offline `fake` demo stub.
        if any(k in lowered for k in ("ổ đầy", "hết chỗ", "đọc thôi", "full disk", "chỉ đọc")):
            return "NDB-3015 read-only dung lượng lưu trữ vượt 90% mở rộng volume"
        if any(k in lowered for k in ("chứng chỉ", "tls hết hạn", "cert")):
            return "NDB-2099 chứng chỉ TLS hết hạn novadb cert rotate"
        if any(k in lowered for k in ("kết nối đầy", "quá tải kết nối", "pgbouncer")):
            return "NDB-1042 PgBouncer max_client_conn pool_mode transaction"

        # Generic fallback: compact to distinct meaningful tokens without injecting corpus brand words.
        tokens = sorted(meaningful_tokens(orig))
        return " ".join(tokens) if tokens else orig

    def _handle_generate(self, human_text: str) -> str:
        question = (
            self._extract_labeled_section(human_text, "Question", ("Feedback", "History", "Context"))
            or human_text.strip()
        )
        context = human_text.partition("<context>")[2].partition("</context>")[0]
        blocks = self._parse_context_blocks(context)
        if not blocks:
            return REFUSAL_MESSAGE

        q_tokens = meaningful_tokens(question)
        q_codes = {c.lower() for c in extract_codes(question)}
        scored: list[tuple[float, str, str]] = []
        for cid, text in blocks:
            b_tokens = meaningful_tokens(text)
            b_codes = {c.lower() for c in extract_codes(text)}
            overlap = q_tokens & b_tokens
            code_hit = bool(q_codes & b_codes)
            score = len(overlap) + (5.0 if code_hit else 0.0)
            scored.append((score, cid, text))

        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen = scored[:2]
        lines = ["Dựa trên các đoạn tài liệu NovaDB đã được duyệt (chế độ fake stub):"]
        for _, cid, text in chosen:
            snippet = text[:450].rstrip()
            if len(text) > 450:
                snippet += "..."
            lines.append(f"- {snippet} [{cid}]")
        return "\n".join(lines)

    def _handle_check_grounding(self, human_text: str) -> str:
        context = self._extract_labeled_section(human_text, "Context", ("Answer",))
        answer = self._extract_labeled_section(human_text, "Answer", ())
        blocks = dict(self._parse_context_blocks(context))

        cited_ids: list[str] = []
        for match in CITATION_BRACKET_PATTERN.finditer(answer):
            for part in match.group(1).split(","):
                cid = part.strip()
                if cid in blocks and cid not in cited_ids:
                    cited_ids.append(cid)

        if not cited_ids:
            return json.dumps(
                {
                    "supported": False,
                    "feedback": "Thiếu trích dẫn [chunk_id] hợp lệ từ tài liệu đã duyệt.",
                },
                ensure_ascii=False,
            )

        cited_text = " ".join(blocks[cid] for cid in cited_ids)
        ans_tokens = meaningful_tokens(answer)
        ctx_tokens = meaningful_tokens(cited_text)
        overlap = ans_tokens & ctx_tokens
        if not overlap:
            return json.dumps(
                {
                    "supported": False,
                    "feedback": "Nội dung trả lời không khớp với các chunk được trích dẫn.",
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "supported": True,
                "feedback": f"Grounded by {len(cited_ids)} verified citation(s).",
            },
            ensure_ascii=False,
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system_text = "\n".join(
            str(m.content) for m in messages if isinstance(m, SystemMessage)
        )
        human_parts = [
            str(m.content) for m in messages if isinstance(m, HumanMessage)
        ]
        human_text = human_parts[-1] if human_parts else ""
        task = self._extract_task(system_text)

        if task == "ROUTE_QUERY":
            content = self._handle_route_query(human_text)
        elif task == "GRADE_DOCUMENT":
            content = self._handle_grade_document(human_text)
        elif task == "REWRITE_QUERY":
            content = self._handle_rewrite_query(human_text)
        elif task == "CHECK_GROUNDING":
            content = self._handle_check_grounding(human_text)
        else:
            content = self._handle_generate(human_text)

        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=content))]
        )


def build_embeddings(settings: Settings) -> Embeddings:
    """Create Embeddings instance for fake, Ollama, or OpenAI-compatible provider."""
    if settings.provider == "fake":
        return FakeHashEmbeddings()
    if settings.provider == "ollama":
        return OllamaEmbeddings(
            model=settings.embed_model,
            base_url=settings.ollama_base_url,
        )
    if settings.provider == "openai":
        base_url = settings.openai_embed_base_url or settings.openai_base_url
        return OpenAIEmbeddings(
            model=settings.embed_model,
            api_key=settings.openai_embed_api_key or settings.openai_api_key,
            base_url=base_url,
            # By default LangChain posts token-ID arrays, an OpenAI-specific input format.
            # Custom endpoints get plain text instead.
            check_embedding_ctx_length=base_url is None,
        )
    raise ValueError(f"Unsupported provider: {settings.provider}")


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Create BaseChatModel instance for fake, Ollama, or OpenAI-compatible provider."""
    if settings.provider == "fake":
        return FakeAgenticChatModel()
    if settings.provider == "ollama":
        return ChatOllama(
            model=settings.chat_model,
            base_url=settings.ollama_base_url,
            temperature=0,
        )
    if settings.provider == "openai":
        return ChatOpenAI(
            model=settings.chat_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            temperature=0,
        )
    raise ValueError(f"Unsupported provider: {settings.provider}")
