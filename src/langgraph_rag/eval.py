"""Scenario-based trajectory evaluator for Adaptive RAG, CRAG, and Self-RAG."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph_rag.config import Settings
from langgraph_rag.graph import TurnResult, run_rag_turn


@dataclass(frozen=True)
class ScenarioCase:
    """One end-to-end Agentic RAG trajectory scenario."""

    id: str
    name: str
    question: str
    expected_route: str
    expected_refused: bool
    expect_rewrite_in_fake: bool
    expected_source: str
    expected_substring: str


@dataclass(frozen=True)
class ScenarioOutcome:
    """Evaluated outcome for a single scenario."""

    case: ScenarioCase
    result: TurnResult
    passed: bool
    failure_reasons: list[str]


def load_scenarios(path: Path) -> list[ScenarioCase]:
    """Load and validate trajectory scenarios from UTF-8 JSON."""
    if not path.is_file():
        raise FileNotFoundError(f"Scenarios file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed scenario JSON in {path}: {exc}") from exc

    if not isinstance(raw, list):
        raise ValueError(f"Invalid scenario file (expected JSON list): {path}")

    cases: list[ScenarioCase] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid scenario entry at index {idx}: expected object.")
        for required in ("id", "question", "expected_route"):
            if required not in item:
                raise ValueError(
                    f"Invalid scenario entry at index {idx}: missing key '{required}'."
                )
        cases.append(
            ScenarioCase(
                id=str(item["id"]),
                name=str(item.get("name") or item["id"]),
                question=str(item["question"]),
                expected_route=str(item["expected_route"]),
                expected_refused=bool(item.get("expected_refused", False)),
                expect_rewrite_in_fake=bool(item.get("expect_rewrite_in_fake", False)),
                expected_source=str(item.get("expected_source", "")),
                expected_substring=str(item.get("expected_substring", "")),
            )
        )
    return cases


def evaluate_scenarios(
    scenarios: list[ScenarioCase],
    graph: Any,
    settings: Settings,
) -> list[ScenarioOutcome]:
    """Run each scenario cleanly against the compiled graph and evaluate trajectory checks."""
    recursion_limit = max(30, 10 + 4 * settings.max_rewrites + 3 * settings.max_retries)
    outcomes: list[ScenarioOutcome] = []

    for case in scenarios:
        res = run_rag_turn(
            graph,
            case.question,
            recursion_limit=recursion_limit,
        )
        failures: list[str] = []

        if res.route != case.expected_route:
            failures.append(
                f"route={res.route!r} (expected {case.expected_route!r})"
            )
        if res.refused != case.expected_refused:
            failures.append(
                f"refused={res.refused} (expected {case.expected_refused})"
            )
        if (
            case.expect_rewrite_in_fake
            and settings.provider == "fake"
            and res.rewrite_count < 1
        ):
            failures.append("expected rewrite_count >= 1 in fake mode, got 0")

        if case.expected_route == "retrieve" and not case.expected_refused:
            if res.grounding_status != "supported" or not res.citations:
                failures.append(
                    f"not grounded (status={res.grounding_status}, citations={res.citations})"
                )

        if case.expected_source:
            sources = {
                str((c.get("metadata") or {}).get("source", ""))
                for c in res.relevant_chunks
            }
            if case.expected_source not in sources:
                failures.append(
                    f"missing source {case.expected_source!r} in {sorted(sources)}"
                )

        if case.expected_substring and (
            case.expected_substring.lower() not in res.answer.lower()
        ):
            failures.append(
                f"missing substring {case.expected_substring!r} in answer"
            )

        outcomes.append(
            ScenarioOutcome(
                case=case,
                result=res,
                passed=not failures,
                failure_reasons=failures,
            )
        )

    return outcomes


def format_scenario_table(outcomes: list[ScenarioOutcome]) -> str:
    """Format scenario outcomes as a crisp Markdown summary table."""
    lines = [
        "| ID  | Scenario                        | Route    | Rewrites | Gen | Refused | Status |",
        "|-----|---------------------------------|----------|---------:|----:|---------|--------|",
    ]
    passed_count = 0
    for o in outcomes:
        if o.passed:
            passed_count += 1
        status = "PASS" if o.passed else f"FAIL ({'; '.join(o.failure_reasons)})"
        lines.append(
            f"| {o.case.id:<3} | {o.case.name[:31]:<31} | {o.result.route:<8} | "
            f"{o.result.rewrite_count:>8} | {o.result.generation_attempts:>3} | "
            f"{str(o.result.refused):<7} | {status} |"
        )
    lines.append(f"\nPassed: {passed_count}/{len(outcomes)}")
    return "\n".join(lines)
