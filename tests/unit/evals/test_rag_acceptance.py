"""Acceptance metrics for scientific RAG result contracts."""

from pathlib import Path

from evals.rag.acceptance import (
    RagAcceptanceCase,
    load_acceptance_cases,
    run_rag_acceptance_suite,
    score_rag_result,
    summarize_rag_acceptance,
)

from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.citation import CitationItem


def test_reviewed_acceptance_fixture_loads_expected_scientific_cases() -> None:
    cases = load_acceptance_cases(
        Path("evals/rag/fixtures/scientific_acceptance.json")
    )

    assert [case.case_id for case in cases] == [
        "table-complete",
        "comparison-partial",
        "missing-fact-insufficient",
        "stale-snapshot-insufficient",
        "unsupported-citation-insufficient",
    ]


def test_grounded_result_scores_outcome_and_citation_coverage() -> None:
    case = RagAcceptanceCase(
        case_id="table-qa",
        expected_outcome="complete",
        expected_source_ids=("paper-a",),
        expected_evidence_ids=("paper-a@rev-1:4",),
        expected_abstained=False,
    )
    result = AgentResult(
        agent="rag_agent",
        content="The ratio was 0.125.",
        citations=(
            CitationItem(
                source_id="paper-a",
                evidence_id="paper-a@rev-1:4",
                source_revision="rev-1",
            ),
        ),
        artifacts={
            "answer_outcome": "complete",
            "grounding_status": "grounded",
            "abstained": False,
        },
    )

    scored = score_rag_result(case, result)

    assert scored.passed is True
    assert scored.citation_precision == 1.0
    assert scored.citation_recall == 1.0
    assert scored.unsupported_citation_count == 0


def test_unanswerable_result_requires_conservative_abstention() -> None:
    case = RagAcceptanceCase(
        case_id="missing-fact",
        expected_outcome="insufficient",
        expected_source_ids=(),
        expected_evidence_ids=(),
        expected_abstained=True,
    )
    result = AgentResult(
        agent="rag_agent",
        content="I cannot determine this from the workspace.",
        artifacts={
            "answer_outcome": "insufficient",
            "grounding_status": "unsupported",
            "abstained": True,
        },
    )

    scored = score_rag_result(case, result)

    assert scored.passed is True
    assert scored.abstention_correct is True


def test_summary_aggregates_partial_and_invalid_citation_cases() -> None:
    complete = RagAcceptanceCase(
        case_id="complete",
        expected_outcome="complete",
        expected_source_ids=("a",),
        expected_evidence_ids=("a@v:1",),
        expected_abstained=False,
    )
    partial = RagAcceptanceCase(
        case_id="partial",
        expected_outcome="partial",
        expected_source_ids=("a", "b"),
        expected_evidence_ids=("a@v:1", "b@v:2"),
        expected_abstained=False,
    )
    scored = [
        score_rag_result(
            complete,
            AgentResult(
                agent="rag_agent",
                artifacts={"answer_outcome": "complete", "abstained": False},
                citations=(CitationItem(source_id="a", evidence_id="a@v:1"),),
            ),
        ),
        score_rag_result(
            partial,
            AgentResult(
                agent="rag_agent",
                artifacts={"answer_outcome": "partial", "abstained": False},
                citations=(CitationItem(source_id="a", evidence_id="a@v:1"),),
            ),
        ),
    ]

    summary = summarize_rag_acceptance(scored)

    assert summary.total_cases == 2
    assert summary.passed_cases == 1
    assert summary.outcome_accuracy == 1.0
    assert summary.citation_recall == 0.75


def test_acceptance_runner_invokes_registered_agent_handler() -> None:
    seen: list[tuple[str, str]] = []

    async def handler(state: dict, config: dict) -> AgentResult:
        seen.append((state["messages"][0].content, config["configurable"]["space_id"]))
        return AgentResult(
            agent="rag_agent",
            content="grounded",
            artifacts={
                "answer_outcome": "complete",
                "grounding_status": "grounded",
                "abstained": False,
            },
            citations=(CitationItem(source_id="paper-a", evidence_id="e-1"),),
        )

    agent = AgentDefinition(
        name="rag_agent",
        description="test RAG handler",
        handler=handler,
    )
    case = RagAcceptanceCase(
        case_id="real-handler",
        query="What does the source say?",
        space_id="space-1",
        expected_outcome="complete",
        expected_source_ids=("paper-a",),
        expected_evidence_ids=("e-1",),
    )

    results, summary = __import__("asyncio").run(run_rag_acceptance_suite(agent, [case]))

    assert results[0].passed is True
    assert summary.passed_cases == 1
    assert seen == [("What does the source say?", "space-1")]
