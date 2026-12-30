from __future__ import annotations

from ai.orchestrator.governance.route_eligibility import enforce_route_eligibility
from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.registry import AgentName, AgentRegistry
from ai.shared.contracts.classification import ClassificationResult
from ai.shared.contracts.routing.decision import RouteDecision


def _registry(*names: AgentName) -> AgentRegistry:
    from ai.shared.contracts.agents.definition import AgentDefinition

    async def _handler(state: object, config: object) -> dict[str, object]:
        del state, config
        return {}

    return AgentRegistry(
        AgentDefinition(name=name.value, description=name.value, handler=_handler) for name in names
    )


def _decision() -> RouteDecision:
    return RouteDecision(
        mode="agent",
        disposition="workflow",
        targets=(AgentTaskAssignment(agent=AgentName.RAG, instruction="answer"),),
    )


def test_rag_requires_ready_corpus() -> None:
    result = enforce_route_eligibility(
        _decision(),
        request_context={"corpus_ready": False},
        classification=None,
        registry=_registry(AgentName.RAG),
    )
    assert result.mode == "answer"
    assert not result.targets
    assert "corpus unavailable" in result.reasoning


def test_evidence_request_without_space_corpus_uses_web_search() -> None:
    classification = ClassificationResult.from_flat(
        intent="research",
        disposition="workflow",
        requires_evidence=True,
    )
    result = enforce_route_eligibility(
        _decision(),
        request_context={"corpus_ready": False},
        classification=classification,
        registry=_registry(AgentName.RAG, AgentName.WEB_SEARCH),
    )
    assert result.targets[0].agent == AgentName.WEB_SEARCH


def test_attached_evidence_never_falls_back_to_web_search() -> None:
    classification = ClassificationResult.from_flat(
        intent="research",
        disposition="workflow",
        requires_evidence=True,
    )
    result = enforce_route_eligibility(
        _decision(),
        request_context={"corpus_ready": False, "attached_sources": [{"id": "doc-1"}]},
        classification=classification,
        registry=_registry(AgentName.RAG, AgentName.WEB_SEARCH),
    )
    assert result.mode == "answer"
    assert result.disposition == "clarify"
    assert not result.targets


def test_space_grounding_without_corpus_requires_attachment() -> None:
    result = enforce_route_eligibility(
        _decision(),
        request_context={"corpus_ready": False, "evidence_scope": "space"},
        classification=None,
        registry=_registry(AgentName.RAG, AgentName.WEB_SEARCH),
    )
    assert result.mode == "answer"
    assert result.disposition == "clarify"


def test_unknown_readiness_blocks_existing_rag_route() -> None:
    result = enforce_route_eligibility(
        _decision(),
        request_context={"corpus_ready": None},
        classification=None,
        registry=_registry(AgentName.RAG),
    )
    assert result.mode == "answer"
    assert not result.targets
