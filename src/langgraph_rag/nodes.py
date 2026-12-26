"""Structured LangGraph nodes for Adaptive RAG, CRAG, and Self-RAG."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Literal, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from langgraph_rag.config import REFUSAL_MESSAGE, Settings
from langgraph_rag.providers import CITATION_BRACKET_PATTERN, FakeAgenticChatModel
from langgraph_rag.retrieval import HybridRetriever

T = TypeVar("T", bound=BaseModel)

_JSON_BLOCK_PATTERN = re.compile(r"\{.*\}", re.DOTALL)
_MAX_HISTORY_MESSAGES = 20


class RouteDecision(BaseModel):
    """Structured output for upfront query routing & multi-turn condensation."""

    route: Literal["retrieve", "direct"]
    standalone_query: str
    reason: str = ""


class DocumentGrade(BaseModel):
    """Structured output for CRAG per-chunk relevance grading."""

    relevant: bool
    reason: str = ""


class GroundingGrade(BaseModel):
    """Structured output for Self-RAG hallucination & grounding reflection."""

    supported: bool
    feedback: str = ""


def extract_citations(text: str, valid_chunk_ids: set[str]) -> list[str]:
    """Extract unique valid `[chunk_id]` citations (supports `[a#0]` and `[a#0, b#1]`)."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in CITATION_BRACKET_PATTERN.finditer(text):
        for raw_part in match.group(1).split(","):
            cid = raw_part.strip()
            if cid in valid_chunk_ids and cid not in seen:
                seen.add(cid)
                ordered.append(cid)
    return ordered


def format_context(chunks: list[dict[str, Any]]) -> str:
    """Format chunk dicts into labeled `[chunk_id]` evidence blocks."""
    blocks: list[str] = []
    for chunk in chunks:
        meta = chunk.get("metadata") or {}
        source = meta.get("source", "unknown")
        section = meta.get("section_path", "")
        header = f"[{chunk['chunk_id']}] (source={source}"
        if section:
            header += f" | section={section}"
        header += ")"
        blocks.append(f"{header}\n{str(chunk['content']).strip()}")
    return "\n\n".join(blocks)


def format_history(
    history: list[dict[str, str]],
    max_messages: int = 6,
) -> str:
    """Format the most recent `max_messages` turns for prompt injection."""
    if not history:
        return "(none)"
    recent = history[-max_messages:]
    return "\n".join(f"{item['role']}: {item['content']}" for item in recent)


def _append_turn(
    history: list[dict[str, str]],
    question: str,
    answer: str,
) -> list[dict[str, str]]:
    updated = [
        *history,
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    return updated[-_MAX_HISTORY_MESSAGES:]


def _parse_json_fallback(raw_text: str, schema: type[T]) -> T:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = _JSON_BLOCK_PATTERN.search(cleaned)
    payload = match.group(0) if match else cleaned
    return schema.model_validate_json(payload)


def invoke_structured(
    llm: BaseChatModel,
    schema: type[T],
    messages: list[BaseMessage],
) -> T:
    """Invoke `llm` for structured Pydantic output with resilient JSON text fallback."""
    if isinstance(llm, FakeAgenticChatModel):
        response = llm.invoke(messages)
        return _parse_json_fallback(str(response.content), schema)

    try:
        structured = llm.with_structured_output(schema)
        result = structured.invoke(messages)
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):
            return schema.model_validate(result)
    except (NotImplementedError, AttributeError, ValueError, TypeError, ValidationError):
        pass

    fallback_messages = [
        *messages,
        HumanMessage(
            content=(
                "Hãy trả về DUY NHẤT một đối tượng JSON hợp lệ khớp schema: "
                f"{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
            )
        ),
    ]
    response = llm.invoke(fallback_messages)
    return _parse_json_fallback(str(response.content), schema)


def make_nodes(
    retriever: HybridRetriever,
    llm: BaseChatModel,
    settings: Settings,
    simulate_hallucination_once: bool = False,
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Create the 8 LangGraph node callables bound to retriever, llm, and settings."""

    def route_query(state: dict[str, Any]) -> dict[str, Any]:
        question = str(state["question"]).strip()
        history = list(state.get("chat_history") or [])
        trace = list(state.get("trace") or [])

        messages = [
            SystemMessage(
                content=(
                    "TASK:ROUTE_QUERY\n"
                    "Bạn là bộ định tuyến truy vấn cho hệ thống Agentic RAG tài liệu NovaDB.\n"
                    "Quy tắc bắt buộc:\n"
                    "1. Chỉ chọn route='direct' cho lời chào hỏi hoặc câu hỏi giới thiệu khả năng trợ lý.\n"
                    "2. Mọi câu hỏi kiến thức/sự thật (kể cả câu hỏi có thể nằm ngoài tài liệu) PHẢI chọn route='retrieve'.\n"
                    "3. Nếu câu hỏi dùng đại từ nối tiếp (ví dụ 'nó', 'lỗi đó') và có History, hãy viết lại thành "
                    "standalone_query tự đầy đủ ngữ cảnh."
                )
            ),
            HumanMessage(
                content=f"History:\n{format_history(history)}\nQuestion:\n{question}"
            ),
        ]
        decision = invoke_structured(llm, RouteDecision, messages)
        standalone = decision.standalone_query.strip() or question
        trace.append(
            f"route_query -> route={decision.route}, query={standalone!r} ({decision.reason})"
        )
        return {
            "route": decision.route,
            "active_query": standalone,
            "trace": trace,
        }

    def direct_answer(state: dict[str, Any]) -> dict[str, Any]:
        question = str(state["question"]).strip()
        history = list(state.get("chat_history") or [])
        trace = list(state.get("trace") or [])

        messages = [
            SystemMessage(
                content=(
                    "TASK:DIRECT_ANSWER\n"
                    "Bạn là trợ lý Agentic RAG của NovaDB. Hãy chào hỏi thân thiện, ngắn gọn bằng tiếng Việt "
                    "và nêu các chủ đề bạn hỗ trợ (mã lỗi NovaDB, vận hành cụm, bảo mật, bảng giá/SLA)."
                )
            ),
            HumanMessage(
                content=f"History:\n{format_history(history)}\nQuestion:\n{question}"
            ),
        ]
        answer = str(llm.invoke(messages).content).strip()
        trace.append("direct_answer -> skipped retrieval")
        return {
            "generation": answer,
            "citations": [],
            "grounding_status": "skipped",
            "refused": False,
            "chat_history": _append_turn(history, question, answer),
            "trace": trace,
        }

    def retrieve(state: dict[str, Any]) -> dict[str, Any]:
        active_query = str(state.get("active_query") or state["question"]).strip()
        trace = list(state.get("trace") or [])

        hits = retriever.retrieve(
            query=active_query,
            mode="hybrid",
            k=settings.top_k,
            min_vector_score=settings.min_vector_score,
        )
        serialized = [h.to_dict() for h in hits]
        ids_str = ", ".join(c["chunk_id"] for c in serialized) or "(none)"
        trace.append(f"retrieve -> {len(serialized)} chunks [{ids_str}]")
        return {
            "retrieved_chunks": serialized,
            "trace": trace,
        }

    def grade_documents(state: dict[str, Any]) -> dict[str, Any]:
        active_query = str(state.get("active_query") or state["question"]).strip()
        candidates = list(state.get("retrieved_chunks") or [])
        trace = list(state.get("trace") or [])

        kept: list[dict[str, Any]] = []
        for chunk in candidates:
            messages = [
                SystemMessage(
                    content=(
                        "TASK:GRADE_DOCUMENT\n"
                        "Bạn là bộ chấm điểm độ liên quan CRAG. Đánh giá xem Document có chứa thông tin "
                        "liên quan trực tiếp giúp trả lời Query hay không (relevant=true/false)."
                    )
                ),
                HumanMessage(
                    content=f"Query:\n{active_query}\nDocument:\n{chunk['content']}"
                ),
            ]
            grade = invoke_structured(llm, DocumentGrade, messages)
            if grade.relevant:
                kept.append(chunk)

        kept_ids = ", ".join(c["chunk_id"] for c in kept) or "(none)"
        trace.append(
            f"grade_documents -> kept {len(kept)}/{len(candidates)} [{kept_ids}]"
        )
        return {
            "relevant_chunks": kept,
            "trace": trace,
        }

    def rewrite_query(state: dict[str, Any]) -> dict[str, Any]:
        question = str(state["question"]).strip()
        prev_query = str(state.get("active_query") or question).strip()
        history = list(state.get("chat_history") or [])
        rewrite_count = int(state.get("rewrite_count", 0)) + 1
        trace = list(state.get("trace") or [])

        messages = [
            SystemMessage(
                content=(
                    "TASK:REWRITE_QUERY\n"
                    "Truy vấn trước chưa tìm được tài liệu phù hợp. Hãy viết lại thành một câu truy vấn "
                    "ngắn gọn, giàu từ khóa kỹ thuật hơn để tăng độ chính xác tìm kiếm Hybrid (Vector + BM25). "
                    "Chỉ trả về câu truy vấn mới."
                )
            ),
            HumanMessage(
                content=(
                    f"OriginalQuestion:\n{question}\n"
                    f"PreviousQuery:\n{prev_query}\n"
                    f"History:\n{format_history(history)}"
                )
            ),
        ]
        new_query = str(llm.invoke(messages).content).strip() or prev_query
        trace.append(
            f"rewrite_query ({rewrite_count}/{settings.max_rewrites}) -> {new_query!r}"
        )
        return {
            "active_query": new_query,
            "rewrite_count": rewrite_count,
            "trace": trace,
        }

    def generate(state: dict[str, Any]) -> dict[str, Any]:
        question = str(state["question"]).strip()
        active_query = str(state.get("active_query") or question).strip()
        relevant = list(state.get("relevant_chunks") or [])
        history = list(state.get("chat_history") or [])
        feedback = str(state.get("grounding_feedback") or "").strip()
        attempt = int(state.get("generation_attempts", 0)) + 1
        trace = list(state.get("trace") or [])

        if simulate_hallucination_once and attempt == 1:
            draft = (
                "NovaDB hỗ trợ mở rộng tự động vô hạn và bảo hành miễn phí 10 năm "
                "cho mọi tài khoản mà không cần cấu hình."
            )
            trace.append(
                f"generate (attempt {attempt}) -> [simulated uncited hallucination]"
            )
            return {
                "generation": draft,
                "citations": [],
                "generation_attempts": attempt,
                "trace": trace,
            }

        context_str = format_context(relevant)
        system_prompt = (
            "TASK:GENERATE\n"
            "Bạn là trợ lý kỹ thuật NovaDB. Chỉ trả lời dựa trên Context đã được duyệt bên dưới.\n"
            "Quy tắc bắt buộc:\n"
            "1. Mọi khẳng định phải kèm trích dẫn nguồn đúng định dạng [chunk_id].\n"
            "2. Tuyệt đối không bịa thêm số liệu, mã lỗi hoặc lệnh không có trong Context.\n"
            f"3. Nếu Context không đủ bằng chứng, trả lời nguyên văn: \"{REFUSAL_MESSAGE}\"\n\n"
            f"History:\n{format_history(history)}\n\n"
            f"Context:\n{context_str}"
        )
        human_content = f"Question:\n{active_query}"
        if feedback:
            human_content += f"\nFeedback:\n{feedback}"

        raw_answer = str(
            llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=human_content),
                ]
            ).content
        ).strip()

        valid_ids = {str(c["chunk_id"]) for c in relevant}
        citations = extract_citations(raw_answer, valid_ids)
        trace.append(
            f"generate (attempt {attempt}) -> citations={citations or 'none'}"
        )
        return {
            "generation": raw_answer,
            "citations": citations,
            "generation_attempts": attempt,
            "trace": trace,
        }

    def check_grounding(state: dict[str, Any]) -> dict[str, Any]:
        question = str(state["question"]).strip()
        relevant = list(state.get("relevant_chunks") or [])
        answer = str(state.get("generation") or "").strip()
        citations = list(state.get("citations") or [])
        history = list(state.get("chat_history") or [])
        trace = list(state.get("trace") or [])

        # Step 1: Deterministic citation gate
        if not citations:
            feedback = "Thiếu trích dẫn [chunk_id] hợp lệ từ các đoạn tài liệu đã duyệt."
            trace.append(f"check_grounding -> unsupported ({feedback})")
            return {
                "grounding_status": "unsupported",
                "grounding_feedback": feedback,
                "trace": trace,
            }

        # Step 2: Semantic grounding check against filtered context
        context_str = format_context(relevant)
        messages = [
            SystemMessage(
                content=(
                    "TASK:CHECK_GROUNDING\n"
                    "Bạn là bộ kiểm tra chống ảo giác Self-RAG. Kiểm tra xem Answer có được hậu thuẫn "
                    "hoàn toàn bởi Context và có trích dẫn [chunk_id] hợp lệ hay không."
                )
            ),
            HumanMessage(content=f"Context:\n{context_str}\nAnswer:\n{answer}"),
        ]
        grade = invoke_structured(llm, GroundingGrade, messages)
        if grade.supported:
            trace.append(f"check_grounding -> supported ({grade.feedback})")
            return {
                "grounding_status": "supported",
                "grounding_feedback": grade.feedback,
                "refused": False,
                "chat_history": _append_turn(history, question, answer),
                "trace": trace,
            }

        feedback = grade.feedback or "Câu trả lời chưa được hậu thuẫn đầy đủ bởi tài liệu."
        trace.append(f"check_grounding -> unsupported ({feedback})")
        return {
            "grounding_status": "unsupported",
            "grounding_feedback": feedback,
            "trace": trace,
        }

    def refuse(state: dict[str, Any]) -> dict[str, Any]:
        question = str(state["question"]).strip()
        history = list(state.get("chat_history") or [])
        trace = list(state.get("trace") or [])
        trace.append("refuse -> fail-closed refusal (no verified grounding)")
        return {
            "generation": REFUSAL_MESSAGE,
            "citations": [],
            "refused": True,
            "chat_history": _append_turn(history, question, REFUSAL_MESSAGE),
            "trace": trace,
        }

    return {
        "route_query": route_query,
        "direct_answer": direct_answer,
        "retrieve": retrieve,
        "grade_documents": grade_documents,
        "rewrite_query": rewrite_query,
        "generate": generate,
        "check_grounding": check_grounding,
        "refuse": refuse,
    }
