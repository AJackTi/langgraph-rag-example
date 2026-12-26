"""LangGraph v1.x cyclic StateGraph for Adaptive RAG, CRAG, and Self-RAG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from langgraph_rag.config import Settings
from langgraph_rag.nodes import make_nodes
from langgraph_rag.retrieval import HybridRetriever


class RAGState(TypedDict, total=False):
    """Typed graph state shared across all 8 LangGraph nodes."""

    question: str
    chat_history: list[dict[str, str]]
    route: Literal["retrieve", "direct"]
    active_query: str
    retrieved_chunks: list[dict[str, Any]]
    relevant_chunks: list[dict[str, Any]]
    rewrite_count: int
    generation_attempts: int
    generation: str
    citations: list[str]
    grounding_status: Literal["supported", "unsupported", "skipped", "refused"]
    grounding_feedback: str
    refused: bool
    trace: list[str]


@dataclass(frozen=True)
class TurnResult:
    """Clean immutable result returned after executing one graph turn."""

    question: str
    route: str
    active_query: str
    answer: str
    citations: list[str]
    relevant_chunks: list[dict[str, Any]]
    rewrite_count: int
    generation_attempts: int
    grounding_status: str
    refused: bool
    trace: list[str]


def build_rag_graph(
    retriever: HybridRetriever,
    llm: BaseChatModel,
    settings: Settings,
    checkpointer: MemorySaver | None = None,
    simulate_hallucination_once: bool = False,
) -> CompiledStateGraph:
    """Compile the 8-node Adaptive + CRAG + Self-RAG LangGraph state machine."""
    nodes = make_nodes(
        retriever=retriever,
        llm=llm,
        settings=settings,
        simulate_hallucination_once=simulate_hallucination_once,
    )

    def route_after_router(state: RAGState) -> Literal["direct_answer", "retrieve"]:
        if state.get("route") == "direct":
            return "direct_answer"
        return "retrieve"

    def route_after_grading(
        state: RAGState,
    ) -> Literal["generate", "rewrite_query", "refuse"]:
        if state.get("relevant_chunks"):
            return "generate"
        if int(state.get("rewrite_count", 0)) < settings.max_rewrites:
            return "rewrite_query"
        return "refuse"

    def route_after_grounding(
        state: RAGState,
    ) -> Literal["end", "generate", "refuse"]:
        status = state.get("grounding_status")
        if status == "supported":
            return "end"
        if status == "refused":
            return "refuse"
        if int(state.get("generation_attempts", 0)) <= settings.max_retries:
            return "generate"
        return "refuse"

    workflow = StateGraph(RAGState)
    for name, fn in nodes.items():
        workflow.add_node(name, fn)

    workflow.add_edge(START, "route_query")
    workflow.add_conditional_edges(
        "route_query",
        route_after_router,
        {"direct_answer": "direct_answer", "retrieve": "retrieve"},
    )
    workflow.add_edge("direct_answer", END)
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "refuse": "refuse",
        },
    )
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("generate", "check_grounding")
    workflow.add_conditional_edges(
        "check_grounding",
        route_after_grounding,
        {
            "end": END,
            "generate": "generate",
            "refuse": "refuse",
        },
    )
    workflow.add_edge("refuse", END)

    return workflow.compile(checkpointer=checkpointer)


def export_mermaid(graph: CompiledStateGraph) -> str:
    """Export the live Mermaid state diagram directly from the compiled LangGraph."""
    return str(graph.get_graph().draw_mermaid())


def run_rag_turn(
    graph: CompiledStateGraph,
    question: str,
    thread_id: str | None = None,
    recursion_limit: int = 30,
    on_trace_step: Callable[[str], None] | None = None,
) -> TurnResult:
    """Execute one graph turn, resetting per-turn state while preserving thread history."""
    # Intentionally omit `chat_history` so MemorySaver retains prior turns on the same thread.
    turn_input: RAGState = {
        "question": question,
        "active_query": question,
        "route": "retrieve",
        "retrieved_chunks": [],
        "relevant_chunks": [],
        "rewrite_count": 0,
        "generation_attempts": 0,
        "generation": "",
        "citations": [],
        "grounding_status": "skipped",
        "grounding_feedback": "",
        "refused": False,
        "trace": [],
    }
    config: dict[str, Any] = {"recursion_limit": recursion_limit}
    if thread_id is not None:
        config["configurable"] = {"thread_id": thread_id}

    final_state: dict[str, Any] = {}
    seen_trace = 0
    for snapshot in graph.stream(turn_input, config=config, stream_mode="values"):
        final_state = snapshot
        if on_trace_step is not None:
            current_trace = snapshot.get("trace") or []
            while seen_trace < len(current_trace):
                on_trace_step(current_trace[seen_trace])
                seen_trace += 1

    return TurnResult(
        question=question,
        route=str(final_state.get("route", "retrieve")),
        active_query=str(final_state.get("active_query", question)),
        answer=str(final_state.get("generation", "")),
        citations=list(final_state.get("citations") or []),
        relevant_chunks=list(final_state.get("relevant_chunks") or []),
        rewrite_count=int(final_state.get("rewrite_count", 0)),
        generation_attempts=int(final_state.get("generation_attempts", 0)),
        grounding_status=str(final_state.get("grounding_status", "skipped")),
        refused=bool(final_state.get("refused", False)),
        trace=list(final_state.get("trace") or []),
    )
