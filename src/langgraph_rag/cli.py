"""Command-line interface for langgraph-rag-example."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from langgraph_rag.config import ConfigError, Settings, load_settings
from langgraph_rag.eval import (
    evaluate_scenarios,
    format_scenario_table,
    load_scenarios,
)
from langgraph_rag.graph import build_rag_graph, export_mermaid, run_rag_turn
from langgraph_rag.ingest import UnsafePathError, ingest_corpus
from langgraph_rag.providers import (
    FakeAgenticChatModel,
    build_chat_model,
    build_embeddings,
)
from langgraph_rag.retrieval import HybridRetriever, IndexNotFoundError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="langgraph-rag",
        description="Cyclic Agentic RAG CLI (Adaptive + CRAG + Self-RAG) powered by LangGraph v1.x.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser(
        "ingest", help="Load, chunk, and index NovaDB docs into Chroma + BM25 JSON."
    )
    p_ingest.add_argument("--docs-dir", type=Path, default=None)
    p_ingest.add_argument("--chunk-size", type=int, default=None)
    p_ingest.add_argument("--chunk-overlap", type=int, default=None)

    sub.add_parser(
        "graph", help="Export and print the live LangGraph Mermaid state diagram."
    )

    p_ask = sub.add_parser(
        "ask", help="Run a single Agentic RAG turn through the LangGraph state machine."
    )
    p_ask.add_argument("question", type=str)
    p_ask.add_argument("--trace", action="store_true", help="Print step-by-step node trace.")
    p_ask.add_argument("--max-rewrites", type=int, default=None)
    p_ask.add_argument("--max-retries", type=int, default=None)
    p_ask.add_argument("--top-k", type=int, default=None)
    p_ask.add_argument("--min-vector-score", type=float, default=None)
    p_ask.add_argument(
        "--simulate-hallucination",
        action="store_true",
        help="Inject an uncited draft on attempt 1 to watch Self-RAG catch & repair it.",
    )

    p_chat = sub.add_parser(
        "chat", help="Interactive multi-turn CLI backed by LangGraph MemorySaver."
    )
    p_chat.add_argument("--thread", type=str, default="demo-1")
    p_chat.add_argument("--trace", action="store_true")
    p_chat.add_argument("--max-rewrites", type=int, default=None)
    p_chat.add_argument("--max-retries", type=int, default=None)

    p_eval = sub.add_parser(
        "eval-scenarios", help="Run all 6 Agentic RAG trajectory scenarios."
    )
    p_eval.add_argument("--file", type=Path, default=Path("data/scenarios.json"))
    p_eval.add_argument("--max-rewrites", type=int, default=None)
    p_eval.add_argument("--max-retries", type=int, default=None)

    return parser


def _with_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    return replace(
        settings,
        max_rewrites=(
            args.max_rewrites
            if getattr(args, "max_rewrites", None) is not None
            else settings.max_rewrites
        ),
        max_retries=(
            args.max_retries
            if getattr(args, "max_retries", None) is not None
            else settings.max_retries
        ),
        top_k=(
            args.top_k
            if getattr(args, "top_k", None) is not None
            else settings.top_k
        ),
        min_vector_score=(
            args.min_vector_score
            if getattr(args, "min_vector_score", None) is not None
            else settings.min_vector_score
        ),
    )


def _recursion_limit(settings: Settings) -> int:
    return max(30, 10 + 4 * settings.max_rewrites + 3 * settings.max_retries)


def _cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    effective = replace(
        settings,
        docs_dir=args.docs_dir if args.docs_dir is not None else settings.docs_dir,
        chunk_size=(
            args.chunk_size if args.chunk_size is not None else settings.chunk_size
        ),
        chunk_overlap=(
            args.chunk_overlap
            if args.chunk_overlap is not None
            else settings.chunk_overlap
        ),
    )
    stats = ingest_corpus(effective)
    print(f"Provider       : {effective.provider} (embed={effective.embed_model})")
    print(f"Documents      : {stats.documents_loaded}")
    print(f"Chunks indexed : {stats.chunks_indexed}")
    print(f"Chroma dir     : {stats.index_dir}")
    print(f"BM25 JSON      : {stats.bm25_corpus_path}")
    return 0


def _cmd_graph(settings: Settings) -> int:
    # Compiling topology does not invoke the retriever, so `graph` works even before `ingest`.
    compiled = build_rag_graph(
        retriever=None,  # type: ignore[arg-type]
        llm=FakeAgenticChatModel(),
        settings=settings,
    )
    print(export_mermaid(compiled))
    return 0


def _cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    if not args.question or not args.question.strip():
        raise ValueError("Question must not be empty.")
    effective = _with_overrides(settings, args)
    embeddings = build_embeddings(effective)
    llm = build_chat_model(effective)
    retriever = HybridRetriever(effective, embeddings=embeddings)
    graph = build_rag_graph(
        retriever=retriever,
        llm=llm,
        settings=effective,
        simulate_hallucination_once=bool(args.simulate_hallucination),
    )

    def _print_step(step: str) -> None:
        print(f"  [trace] {step}")

    if args.trace:
        print("=== LangGraph Execution Trace ===")
    res = run_rag_turn(
        graph,
        args.question,
        recursion_limit=_recursion_limit(effective),
        on_trace_step=_print_step if args.trace else None,
    )

    print(
        f"\nProvider : {effective.provider} (chat={effective.chat_model}, embed={effective.embed_model})"
    )
    print(
        f"Summary  : route={res.route} | rewrites={res.rewrite_count} | "
        f"gen_attempts={res.generation_attempts} | grounding={res.grounding_status} | refused={res.refused}"
    )
    print("\n=== Answer ===")
    print(res.answer)
    print("\n=== Verified Citations ===")
    print(
        ", ".join(f"[{cid}]" for cid in res.citations) if res.citations else "(none)"
    )
    return 0


def _cmd_chat(args: argparse.Namespace, settings: Settings) -> int:
    effective = _with_overrides(settings, args)
    embeddings = build_embeddings(effective)
    llm = build_chat_model(effective)
    retriever = HybridRetriever(effective, embeddings=embeddings)
    checkpointer = MemorySaver()
    graph = build_rag_graph(
        retriever=retriever,
        llm=llm,
        settings=effective,
        checkpointer=checkpointer,
    )

    print(
        f"LangGraph Agentic RAG Chat (thread={args.thread}, provider={effective.provider}). "
        "Type /quit or Ctrl-D to exit."
    )
    while True:
        try:
            question = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0
        if not question:
            continue
        if question.lower() in {"/quit", "/exit", "quit", "exit"}:
            print("Bye!")
            return 0
        try:
            res = run_rag_turn(
                graph,
                question,
                thread_id=args.thread,
                recursion_limit=_recursion_limit(effective),
                on_trace_step=(lambda s: print(f"  [trace] {s}")) if args.trace else None,
            )
        except Exception as exc:  # keep the session and its in-memory history alive
            print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        print(f"\nAssistant> {res.answer}")
        if res.citations:
            print("Citations:", ", ".join(f"[{c}]" for c in res.citations))


def _cmd_eval_scenarios(args: argparse.Namespace, settings: Settings) -> int:
    effective = _with_overrides(settings, args)
    scenarios = load_scenarios(args.file)
    embeddings = build_embeddings(effective)
    llm = build_chat_model(effective)
    retriever = HybridRetriever(effective, embeddings=embeddings)
    graph = build_rag_graph(retriever=retriever, llm=llm, settings=effective)

    outcomes = evaluate_scenarios(scenarios, graph=graph, settings=effective)
    print(
        f"Provider  : {effective.provider} (chat={effective.chat_model}, embed={effective.embed_model})"
    )
    print(f"Scenarios : {args.file} ({len(scenarios)} trajectories)\n")
    print(format_scenario_table(outcomes))
    if effective.provider == "fake":
        print(
            "\nNote: RAG_PROVIDER=fake uses deterministic offline stubs to verify all graph trajectories. "
            "Switch to RAG_PROVIDER=ollama or RAG_PROVIDER=openai in .env to evaluate live LLM reasoning."
        )
    return 0 if all(o.passed for o in outcomes) else 1


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
        if args.command == "ingest":
            return _cmd_ingest(args, settings)
        if args.command == "graph":
            return _cmd_graph(settings)
        if args.command == "ask":
            return _cmd_ask(args, settings)
        if args.command == "chat":
            return _cmd_chat(args, settings)
        if args.command == "eval-scenarios":
            return _cmd_eval_scenarios(args, settings)
        parser.error(f"Unknown command: {args.command}")
    except (
        ConfigError,
        UnsafePathError,
        IndexNotFoundError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
