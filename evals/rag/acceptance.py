"""Deterministic acceptance metrics for the RAG AgentResult seam."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.result import AgentResult

AnswerOutcome = Literal["complete", "partial", "insufficient"]


@dataclass(frozen=True)
class RagAcceptanceCase:
    """Expected evidence and answer semantics for one reviewed RAG case."""

    case_id: str
    expected_outcome: AnswerOutcome
    expected_source_ids: tuple[str, ...] = ()
    expected_evidence_ids: tuple[str, ...] = ()
    expected_abstained: bool = False
    expected_grounding_status: str | None = None
    query: str = ""
    space_id: str = "eval-space"
    context: dict[str, Any] | None = None
    configurable: dict[str, Any] | None = None


@dataclass(frozen=True)
class RagAcceptanceResult:
    """Scored result for one RAG case."""

    case_id: str
    passed: bool
    outcome_correct: bool
    abstention_correct: bool
    grounding_correct: bool
    citation_precision: float
    citation_recall: float
    unsupported_citation_count: int
    error: str | None = None


@dataclass(frozen=True)
class RagAcceptanceSummary:
    """Aggregate acceptance metrics suitable for a baseline or ablation report."""

    total_cases: int
    passed_cases: int
    outcome_accuracy: float
    abstention_accuracy: float
    citation_precision: float
    citation_recall: float
    unsupported_citation_rate: float


def load_acceptance_cases(path: Path) -> list[RagAcceptanceCase]:
    """Load reviewed acceptance cases from a versioned JSON fixture."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    records = raw.get("cases", []) if isinstance(raw, dict) else raw
    if not isinstance(records, list):
        raise ValueError("RAG acceptance fixture must contain a JSON list or a 'cases' list")
    cases: list[RagAcceptanceCase] = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("RAG acceptance case must be an object")
        cases.append(
            RagAcceptanceCase(
                case_id=str(record["case_id"]),
                expected_outcome=record["expected_outcome"],
                expected_source_ids=tuple(str(item) for item in record.get("expected_source_ids", [])),
                expected_evidence_ids=tuple(
                    str(item) for item in record.get("expected_evidence_ids", [])
                ),
                expected_abstained=bool(record.get("expected_abstained", False)),
                expected_grounding_status=(
                    str(record["expected_grounding_status"])
                    if record.get("expected_grounding_status") is not None
                    else None
                ),
                query=str(record.get("query") or ""),
                space_id=str(record.get("space_id") or "eval-space"),
                context=(
                    dict(record["context"])
                    if isinstance(record.get("context"), dict)
                    else None
                ),
                configurable=(
                    dict(record["configurable"])
                    if isinstance(record.get("configurable"), dict)
                    else None
                ),
            )
        )
    return cases


def _artifact_text(result: AgentResult, key: str) -> str:
    value = result.artifacts.get(key)
    return value.strip() if isinstance(value, str) else ""


def score_rag_result(case: RagAcceptanceCase, result: AgentResult) -> RagAcceptanceResult:
    """Score a result without judging prose or recomputing model reasoning."""
    actual_outcome = _artifact_text(result, "answer_outcome")
    outcome_correct = actual_outcome == case.expected_outcome
    actual_abstained = bool(result.artifacts.get("abstained", False))
    abstention_correct = actual_abstained == case.expected_abstained
    actual_grounding = _artifact_text(result, "grounding_status")
    grounding_correct = (
        case.expected_grounding_status is None
        or actual_grounding == case.expected_grounding_status
    )

    expected_keys = set(case.expected_evidence_ids or case.expected_source_ids)
    actual_keys = {
        citation.evidence_id if case.expected_evidence_ids else citation.source_id
        for citation in result.citations
    }
    supported_keys = actual_keys & expected_keys
    citation_precision = len(supported_keys) / len(actual_keys) if actual_keys else 1.0
    citation_recall = len(supported_keys) / len(expected_keys) if expected_keys else 1.0
    unsupported_count = len(actual_keys - expected_keys)
    passed = (
        outcome_correct
        and abstention_correct
        and grounding_correct
        and unsupported_count == 0
        and citation_recall == 1.0
    )
    return RagAcceptanceResult(
        case_id=case.case_id,
        passed=passed,
        outcome_correct=outcome_correct,
        abstention_correct=abstention_correct,
        grounding_correct=grounding_correct,
        citation_precision=round(citation_precision, 4),
        citation_recall=round(citation_recall, 4),
        unsupported_citation_count=unsupported_count,
    )


def summarize_rag_acceptance(results: list[RagAcceptanceResult]) -> RagAcceptanceSummary:
    """Aggregate deterministic answer, abstention and citation acceptance metrics."""
    if not results:
        return RagAcceptanceSummary(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
    total = len(results)
    unsupported = sum(item.unsupported_citation_count for item in results)
    return RagAcceptanceSummary(
        total_cases=total,
        passed_cases=sum(1 for item in results if item.passed),
        outcome_accuracy=round(sum(item.outcome_correct for item in results) / total, 4),
        abstention_accuracy=round(sum(item.abstention_correct for item in results) / total, 4),
        citation_precision=round(sum(item.citation_precision for item in results) / total, 4),
        citation_recall=round(sum(item.citation_recall for item in results) / total, 4),
        unsupported_citation_rate=round(unsupported / total, 4),
    )


async def run_rag_acceptance_suite(
    agent: AgentDefinition,
    cases: list[RagAcceptanceCase],
    *,
    timeout_seconds: float | None = None,
) -> tuple[list[RagAcceptanceResult], RagAcceptanceSummary]:
    """Execute reviewed cases through a real registered agent handler and score them.

    The runner deliberately invokes the same `AgentDefinition.handler` seam used by
    orchestration. It therefore supports the compiled RAG graph without introducing a
    second test-only execution path.
    """
    results: list[RagAcceptanceResult] = []
    for case in cases:
        query = case.query.strip() or case.case_id
        context = {"space_id": case.space_id, **(case.context or {})}
        configurable = {"space_id": case.space_id, **(case.configurable or {})}
        state: dict[str, Any] = {
            "messages": [HumanMessage(content=query)],
            "context": context,
        }
        config = RunnableConfig(configurable=configurable)
        try:
            raw = agent.handler(state, config)
            value = await asyncio.wait_for(
                raw,
                timeout=timeout_seconds or agent.timeout_seconds,
            )
            result = value if isinstance(value, AgentResult) else AgentResult.model_validate(value)
            results.append(score_rag_result(case, result))
        except (OSError, RuntimeError, TimeoutError, TypeError, ValueError, KeyError) as exc:
            results.append(
                RagAcceptanceResult(
                    case_id=case.case_id,
                    passed=False,
                    outcome_correct=False,
                    abstention_correct=False,
                    grounding_correct=False,
                    citation_precision=0.0,
                    citation_recall=0.0,
                    unsupported_citation_count=0,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
    return results, summarize_rag_acceptance(results)


__all__ = [
    "RagAcceptanceCase",
    "RagAcceptanceResult",
    "RagAcceptanceSummary",
    "load_acceptance_cases",
    "score_rag_result",
    "summarize_rag_acceptance",
    "run_rag_acceptance_suite",
]
