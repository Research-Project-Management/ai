"""Behavior tests for the RAG grounding contract seam."""

import asyncio
import json

from langchain_core.messages import AIMessage

from ai.agents.rag.workflow.nodes.assess_support import build_assess_support_node
from ai.agents.rag.workflow.nodes.build_citations import build_citations_node
from ai.agents.rag.workflow.nodes.extract_claims import build_extract_claims_node
from ai.orchestrator.governance.grounding_policy import (
    is_citeable,
    is_supported,
    normalize_support_link,
    resolve_answer_outcome,
    resolve_grounding_status,
    resolve_release_decision,
)
from ai.shared.contracts.knowledge_ports import RankedPassage
from ai.shared.grounding.citation import to_citation
from ai.shared.grounding.claim import Claim
from ai.shared.grounding.evidence import Evidence, SourceLocator, from_passage
from ai.shared.grounding.support import SupportLink


def test_supported_without_valid_evidence_is_downgraded_to_insufficient() -> None:
    link = normalize_support_link(
        claim_id="claim-1",
        raw_status="supported",
        raw_evidence_ids=["unknown"],
        allowed_evidence_ids={"ev-1"},
    )

    assert link.status == "insufficient"
    assert link.evidence_ids == ()


def test_supported_claim_projects_evidence_to_shared_citation() -> None:
    evidence = Evidence(
        evidence_id="ev-1",
        locator=SourceLocator(source_id="paper-1", source_version="v2", page=7, locator="table:2"),
        content="The model achieved 92% accuracy.",
        evidence_type="table",
        title="Paper A",
    )
    link = SupportLink(claim_id="claim-1", evidence_ids=(evidence.evidence_id,), status="supported")

    assert is_supported(link)
    citation = to_citation(evidence, index=1)
    assert citation.source_id == "paper-1"
    assert citation.evidence_id == "ev-1"
    assert citation.source_version == "v2"
    assert citation.locator == "table:2"
    assert citation.page == 7
    assert citation.index == 1


def test_insufficient_claim_is_not_supported() -> None:
    claim = Claim(claim_id="claim-1", text="The method is consistently superior.")
    link = SupportLink(claim_id=claim.claim_id, status="insufficient")

    assert not is_supported(link)


def test_partial_claim_is_citeable_but_not_fully_supported() -> None:
    link = SupportLink(claim_id="claim-1", evidence_ids=("ev-1",), status="partial")

    assert not is_supported(link)
    assert is_citeable(link)


def test_grounding_status_policy_is_deterministic() -> None:
    assert resolve_grounding_status([]) == "not_assessed"
    assert (
        resolve_grounding_status(
            [SupportLink(claim_id="claim-1", evidence_ids=("ev-1",), status="partial")]
        )
        == "grounded"
    )
    assert (
        resolve_grounding_status(
            [
                SupportLink(claim_id="claim-1", evidence_ids=("ev-1",), status="supported"),
                SupportLink(claim_id="claim-2", status="insufficient"),
            ]
        )
        == "partial"
    )


def test_answer_outcome_distinguishes_complete_partial_and_insufficient() -> None:
    assert (
        resolve_answer_outcome(
            abstained=False,
            evidence_verdict="correct",
            grounding_status="grounded",
            verified=True,
        )
        == "complete"
    )


def test_release_decision_is_the_single_final_policy() -> None:
    assert (
        resolve_release_decision(answer_outcome="complete", abstained=False, verified=True)
        == "release_complete"
    )
    assert (
        resolve_release_decision(answer_outcome="partial", abstained=False, verified=True)
        == "release_partial"
    )
    assert (
        resolve_release_decision(answer_outcome="complete", abstained=False, verified=False)
        == "abstain"
    )
    assert (
        resolve_release_decision(
            answer_outcome="insufficient", abstained=True, verified=True, provider_failed=True
        )
        == "operational_error"
    )
    assert (
        resolve_answer_outcome(
            abstained=False,
            evidence_verdict="ambiguous",
            grounding_status="partial",
            verified=True,
        )
        == "partial"
    )
    assert (
        resolve_answer_outcome(
            abstained=False,
            evidence_verdict="correct",
            grounding_status="not_assessed",
            verified=True,
        )
        == "insufficient"
    )
    assert (
        resolve_answer_outcome(
            abstained=True,
            evidence_verdict="incorrect",
            grounding_status="unsupported",
            verified=True,
        )
        == "insufficient"
    )


def test_retrieved_passage_becomes_located_evidence_before_citation() -> None:
    passage = RankedPassage(
        source_id="paper-1",
        source_type="pdf",
        title="Paper A",
        content="Result",
        chunk_index=2,
        page=4,
        rerank_score=0.9,
        retrieval_score=0.8,
    )

    evidence = from_passage(passage)

    assert evidence.evidence_id == "paper-1@current:2"
    assert evidence.locator.page == 4
    assert to_citation(evidence).source_id == "paper-1"


def test_passage_metadata_preserves_source_version_and_evidence_type() -> None:
    passage = RankedPassage(
        source_id="paper-1",
        source_type="pdf",
        content="Table result",
        chunk_index=1,
        page=2,
        rerank_score=0.9,
        retrieval_score=0.8,
        metadata={"source_version": "sha256:abc", "evidence_type": "table"},
    )

    evidence = from_passage(passage)

    assert evidence.locator.source_version == "sha256:abc"
    assert evidence.evidence_type == "table"


def test_passage_metadata_preserves_snapshot_and_extraction_provenance() -> None:
    passage = RankedPassage(
        source_id="paper-1",
        source_type="pdf",
        content="Result",
        rerank_score=0.9,
        retrieval_score=0.8,
        metadata={
            "source_revision": "rev-3",
            "content_hash": "sha256:abc",
            "ingestion_version": "ing-7",
            "extraction_quality": 0.85,
        },
    )

    evidence = from_passage(passage)
    citation = to_citation(evidence)

    assert evidence.locator.source_revision == "rev-3"
    assert evidence.locator.content_hash == "sha256:abc"
    assert evidence.locator.ingestion_version == "ing-7"
    assert evidence.extraction_quality == 0.85
    assert citation.source_revision == "rev-3"
    assert citation.content_hash == "sha256:abc"
    assert citation.ingestion_version == "ing-7"
    assert citation.extraction_quality == 0.85


def test_claim_extraction_reads_final_answer_and_citation_indices() -> None:
    node = build_extract_claims_node()

    state = asyncio.run(
        node(
            {
                "final_answer": "Accuracy is 92%. [[cite:1]]\nLatency is lower. [[cite:2]]",
                "ranked_desc": [1, 2],
            },
            {},
        )
    )

    assert [claim.text for claim in state["claims"]] == ["Accuracy is 92%.", "Latency is lower."]
    assert state["claims"][0].citation_indices == (1,)


def test_unverified_answer_does_not_overstate_claim_support() -> None:
    node = build_assess_support_node(llm=lambda *_args, **_kwargs: None)
    state = asyncio.run(
        node(
            {
                "verified": False,
                "faithfulness_issues": ["claim not supported"],
                "support_links": [
                    SupportLink(claim_id="claim-1", evidence_ids=("ev-1",), status="pending"),
                    SupportLink(claim_id="claim-2", status="pending"),
                ],
            },
            {},
        )
    )

    assert [link.status for link in state["support_links"]] == ["insufficient", "insufficient"]


def test_verified_answer_without_claim_assessment_stays_not_assessed() -> None:
    node = build_assess_support_node(llm=lambda *_args, **_kwargs: None)
    state = asyncio.run(
        node(
            {
                "verified": True,
                "support_links": [
                    SupportLink(claim_id="claim-1", evidence_ids=("ev-1",), status="pending")
                ],
            },
            {},
        )
    )

    assert state["support_links"][0].status == "pending"


def test_support_assessor_returns_claim_scoped_status_and_filters_unknown_evidence() -> None:
    class FakeLlm:
        async def ainvoke(self, _messages, *, config):
            del config
            return AIMessage(
                content=json.dumps(
                    {
                        "claims": [
                            {
                                "claim_id": "claim-1",
                                "status": "supported",
                                "evidence_ids": ["ev-1", "ev-unknown"],
                                "confidence": 0.9,
                                "rationale": "The table reports the stated result.",
                            }
                        ]
                    }
                )
            )

    node = build_assess_support_node(llm=FakeLlm())
    state = asyncio.run(
        node(
            {
                "claims": [Claim(claim_id="claim-1", text="Accuracy is 92%.")],
                "evidence": [
                    Evidence(
                        evidence_id="ev-1",
                        locator=SourceLocator(source_id="paper-1", page=2),
                        content="Accuracy is 92%.",
                        evidence_type="table",
                    )
                ],
                "support_links": [
                    SupportLink(claim_id="claim-1", evidence_ids=("ev-1",), status="pending")
                ],
            },
            {},
        )
    )

    assert state["support_links"][0].status == "supported"
    assert state["support_links"][0].evidence_ids == ("ev-1",)


def test_support_assessor_retries_invalid_structured_output() -> None:
    class FlakyLlm:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, _messages, *, config):
            del config
            self.calls += 1
            if self.calls == 1:
                return AIMessage(content="not-json")
            return AIMessage(
                content=json.dumps(
                    {
                        "claims": [
                            {
                                "claim_id": "claim-1",
                                "status": "supported",
                                "evidence_ids": ["ev-1"],
                            }
                        ]
                    }
                )
            )

    llm = FlakyLlm()
    node = build_assess_support_node(llm=llm)
    state = asyncio.run(
        node(
            {
                "claims": [Claim(claim_id="claim-1", text="Accuracy is 92%.")],
                "evidence": [
                    Evidence(
                        evidence_id="ev-1",
                        locator=SourceLocator(source_id="paper-1"),
                        content="Accuracy is 92%.",
                    )
                ],
                "support_links": [
                    SupportLink(claim_id="claim-1", evidence_ids=("ev-1",), status="pending")
                ],
            },
            {},
        )
    )

    assert llm.calls == 2
    assert state["support_links"][0].status == "supported"


def test_support_assessor_does_not_retry_unknown_runtime_error() -> None:
    class BrokenLlm:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, _messages, *, config):
            del config
            self.calls += 1
            raise RuntimeError("unexpected adapter bug")

    llm = BrokenLlm()
    node = build_assess_support_node(llm=llm)
    state = asyncio.run(
        node(
            {
                "verified": True,
                "claims": [Claim(claim_id="claim-1", text="Accuracy is 92%.")],
                "evidence": [
                    Evidence(
                        evidence_id="ev-1",
                        locator=SourceLocator(source_id="paper-1"),
                        content="Accuracy is 92%.",
                    )
                ],
                "support_links": [
                    SupportLink(claim_id="claim-1", evidence_ids=("ev-1",), status="pending")
                ],
            },
            {},
        )
    )

    assert llm.calls == 1
    assert state["support_links"][0].status == "pending"


def test_citation_builder_reports_grounding_status() -> None:
    node = build_citations_node()
    result = asyncio.run(
        node(
            {
                "final_answer": "Accuracy is 92%. [[cite:1]]",
                "evidence": [
                    Evidence(
                        evidence_id="ev-1",
                        locator=SourceLocator(source_id="paper-1", page=2),
                        content="Accuracy is 92%.",
                    )
                ],
                "support_links": [
                    SupportLink(claim_id="claim-1", evidence_ids=("ev-1",), status="supported")
                ],
            },
            {},
        )
    )

    assert result["grounding_status"] == "grounded"
    assert [citation.evidence_id for citation in result["citations"]] == ["ev-1"]


def test_citation_builder_repairs_missing_marker_from_supported_claim() -> None:
    node = build_citations_node()
    result = asyncio.run(
        node(
            {
                "final_answer": "Accuracy is 92%.",
                "claims": [Claim(claim_id="claim-1", text="Accuracy is 92%.")],
                "evidence": [
                    Evidence(
                        evidence_id="ev-1",
                        locator=SourceLocator(source_id="paper-1", page=2),
                        content="Accuracy is 92%.",
                    )
                ],
                "support_links": [
                    SupportLink(claim_id="claim-1", evidence_ids=("ev-1",), status="supported")
                ],
            },
            {},
        )
    )

    assert result["citations"][0].evidence_id == "ev-1"
    assert "[[cite:1]]" in result["final_answer"]


def test_citation_builder_covers_explicit_comparison_sources_from_retrieved_evidence() -> None:
    node = build_citations_node()
    result = asyncio.run(
        node(
            {
                "standalone_query": "Tại sao note không được ghi đè evaluation report?",
                "final_answer": "Note không được ghi đè evaluation report. [[cite:1]]",
                "evidence": [
                    Evidence(
                        evidence_id="note-1",
                        locator=SourceLocator(source_id="note-conflict"),
                        title="Conflicting Experimental Note",
                        content="The note is preliminary.",
                    ),
                    Evidence(
                        evidence_id="report-1",
                        locator=SourceLocator(source_id="report-evaluation"),
                        title="Evaluation Protocol",
                        content="The versioned report is authoritative.",
                    ),
                ],
                "support_links": [
                    SupportLink(claim_id="claim-1", evidence_ids=("note-1",), status="supported")
                ],
            },
            {},
        )
    )

    assert {citation.evidence_id for citation in result["citations"]} == {"note-1", "report-1"}
    assert "[[cite:2]]" in result["final_answer"]


def test_citation_builder_does_not_promote_unassessed_sources() -> None:
    node = build_citations_node()
    result = asyncio.run(
        node(
            {
                "final_answer": "Accuracy is 92%. [[cite:1]]",
                "evidence": [
                    Evidence(
                        evidence_id="ev-1",
                        locator=SourceLocator(source_id="paper-1", page=2),
                        content="Accuracy is 92%.",
                    )
                ],
                "support_links": [
                    SupportLink(claim_id="claim-1", evidence_ids=("ev-1",), status="pending")
                ],
            },
            {},
        )
    )

    assert result["grounding_status"] == "not_assessed"
    assert result["citations"] == []


def test_citation_builder_removes_dangling_markers_for_unassessed_support() -> None:
    node = build_citations_node()
    result = asyncio.run(
        node(
            {
                "final_answer": "Accuracy is 92%. [[cite:1]]",
                "evidence": [
                    Evidence(
                        evidence_id="ev-1",
                        locator=SourceLocator(source_id="paper-1", page=2),
                        content="Accuracy is 92%.",
                    )
                ],
                "support_links": [
                    SupportLink(claim_id="claim-1", evidence_ids=("ev-1",), status="pending")
                ],
            },
            {},
        )
    )

    assert result["citations"] == []
    assert "[[cite:" not in result["final_answer"]
    assert result["citation_markers_requested"] == 1
    assert result["citation_markers_emitted"] == 0
    assert result["citation_markers_removed"] == 1
