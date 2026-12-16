import pytest
from pydantic import ValidationError

from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.research import (
    Evidence,
    EvidenceSet,
    Finding,
    ResearchRequest,
    ResearchTask,
    SourceProposal,
)


def test_research_contracts_form_one_typed_handoff() -> None:
    request = ResearchRequest(
        request_id="req-1",
        question="Which method is supported by the project sources?",
        space_id="space-1",
        project_id="project-1",
    )
    task = ResearchTask(
        task_id="task-1",
        request_id=request.request_id,
        agent="rag",
        objective=request.question,
        write_scope=("evidence",),
    )
    evidence = Evidence(
        evidence_id="ev-1",
        source_id="doc-1",
        source_kind="library",
        excerpt="The method is evaluated on three datasets.",
        supports=("finding-1",),
    )
    evidence_set = EvidenceSet(task_id=task.task_id, status="sufficient", items=(evidence,))
    finding = Finding(
        finding_id="finding-1",
        request_id=request.request_id,
        statement="The method is evaluated on three datasets.",
        evidence_ids=(evidence.evidence_id,),
        confidence=0.9,
    )
    proposal = SourceProposal(
        proposal_id="proposal-1",
        request_id=request.request_id,
        url="https://example.org/paper",
        source_kind="scholar",
        evidence_ids=(evidence_set.items[0].evidence_id,),
        reason="Source contains the evaluation details.",
    )

    assert finding.evidence_ids == (evidence_set.items[0].evidence_id,)
    assert proposal.request_id == request.request_id


def test_finding_rejects_invalid_confidence() -> None:
    with pytest.raises(ValidationError):
        Finding(
            finding_id="finding-1",
            request_id="req-1",
            statement="Unsupported confidence.",
            confidence=1.1,
        )


def test_agent_result_can_carry_typed_research_output() -> None:
    evidence = Evidence(
        evidence_id="ev-1",
        source_id="doc-1",
        source_kind="library",
        excerpt="Observed result.",
    )
    result = AgentResult(
        agent="rag_agent",
        task_id="task-1",
        content="Observed result.",
        evidence_set=EvidenceSet(task_id="task-1", status="sufficient", items=(evidence,)),
    )

    assert result.evidence_set is not None
    assert result.evidence_set.items[0].source_id == "doc-1"
