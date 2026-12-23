"""Business-contract tests for Web Search claim grounding and release."""

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from ai.agents.web_search.capabilities.ranking.contracts import RankedWebEvidence
from ai.agents.web_search.workflow.grounding import (
    WebGrounding,
    claims_from_answer,
    evidence_from_web,
    links_from_citations,
)
from ai.shared.grounding.support import SupportLink


def _evidence() -> list:
    return evidence_from_web(
        [
            RankedWebEvidence(
                source_id="https://example.org/one",
                title="One",
                url="https://example.org/one",
                content="The measured value is 42.",
            ),
            RankedWebEvidence(
                source_id="https://example.org/two",
                title="Two",
                url="https://example.org/two",
                content="The method is reproducible.",
            ),
        ]
    )


def test_claim_and_evidence_seams_preserve_explicit_citation_mapping() -> None:
    claims = claims_from_answer(
        "Value is 42 [[cite:1]]. Method is reproducible [[cite:2]].", max_index=2
    )
    links = links_from_citations(claims, _evidence())

    assert [claim.citation_indices for claim in claims] == [(1,), (2,)]
    assert [link.evidence_ids for link in links] == [
        ("web:https://example.org/one",),
        ("web:https://example.org/two",),
    ]


def test_release_emits_only_supported_claim_citations() -> None:
    evidence = _evidence()
    claims = claims_from_answer(
        "Value is 42 [[cite:1]]. Method is unknown [[cite:2]].", max_index=2
    )
    links = [
        SupportLink(
            claim_id="claim-1",
            evidence_ids=(evidence[0].evidence_id,),
            status="supported",
        ),
        SupportLink(
            claim_id="claim-2",
            evidence_ids=(evidence[1].evidence_id,),
            status="insufficient",
        ),
    ]

    result = WebGrounding(RunnableLambda(lambda _: AIMessage(content="unused"))).release(
        answer="Value is 42 [[cite:1]]. Method is unknown [[cite:2]].",
        claims=claims,
        evidence=evidence,
        links=links,
        abstained=False,
    )

    assert result["answer_outcome"] == "partial"
    assert result["release_decision"] == "release_partial"
    assert len(result["citations"]) == 1
    assert "[[cite:2]]" not in result["final_answer"]


@pytest.mark.asyncio
async def test_invalid_assessor_output_fails_closed() -> None:
    async def invalid_assessor(_: object, config: RunnableConfig) -> AIMessage:
        del config
        return AIMessage(content="not json")

    evidence = _evidence()
    claims = claims_from_answer("Value is 42 [[cite:1]].", max_index=2)
    links = links_from_citations(claims, evidence)
    assessed, _ = await WebGrounding(RunnableLambda(invalid_assessor)).assess(
        claims=claims,
        evidence=evidence,
        links=links,
        config={},
    )
    assert assessed[0].status == "insufficient"
