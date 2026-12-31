"""Assemble the canonical transport-neutral response envelope."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, cast

from ai.shared.contracts.output import (
    AIResponse,
    AnswerBlock,
    ResponseError,
)
from ai.shared.output.projector import project_answer, resolve_groundedness


def resolve_response_outcome(*, status: str, artifacts: Mapping[str, Any]) -> str:
    """Resolve one public outcome for every transport adapter.

    Execution artifacts are the source of truth for semantic terminal states;
    transport adapters must not each maintain their own outcome mapping.
    """
    if status == "interrupted":
        return "interrupted"
    raw = str(artifacts.get("answer_outcome") or "").strip().lower()
    if raw == "operational_error" or artifacts.get("timeout") is True:
        return "operational_error"
    if artifacts.get("abstained") is True or raw in {"insufficient", "abstain", "abstained"}:
        return "abstained"
    if raw in {"needs_clarification", "clarify"}:
        return "needs_clarification"
    if raw in {"policy_blocked", "blocked"}:
        return "policy_blocked"
    return "completed"


def _semantic_artifacts(*, outcome: str, artifacts: Mapping[str, Any]) -> dict[str, Any]:
    """Make the outcome available to the projector without duplicating state."""
    normalized = outcome.strip().lower()
    if artifacts.get("answer_outcome") or normalized == "completed":
        return dict(artifacts)
    mapped = {
        "abstained": "insufficient",
        "insufficient": "insufficient",
        "needs_clarification": "needs_clarification",
        "policy_blocked": "policy_blocked",
        "refused": "refused",
        "operational_error": "operational_error",
        "interrupted": "interrupted",
    }.get(normalized)
    return {**artifacts, **({"answer_outcome": mapped} if mapped else {})}


def resolve_response_kind(
    *,
    status: str,
    outcome: str,
    stance: str | None,
    citations: list[dict[str, Any]],
    route: str,
) -> str:
    """Derive the user-facing kind from one semantic outcome.

    The model supplies content only. Routing and execution state own the semantic
    outcome, so transport adapters cannot accidentally label every result as a
    conversation answer.
    """
    normalized = outcome.strip().lower()
    if status == "error" or normalized in {"operational_error", "tool_timeout", "tool_failed"}:
        return "error"
    if stance == "needs_clarification" or normalized in {"clarify", "needs_clarification"}:
        return "clarification"
    if stance == "refused" or normalized in {"refused", "policy_blocked", "blocked"}:
        return "refusal"
    if stance == "insufficient_evidence" or normalized in {
        "abstained",
        "insufficient",
        "insufficient_evidence",
    }:
        return "uncertainty"
    if citations or route in {"rag_agent", "web_search_agent", "research"}:
        return "research_answer"
    return "conversation_answer"


def _dump(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    return model_dump(mode="json") if callable(model_dump) else value


def compile_response(
    *,
    content: str,
    status: Literal["completed", "interrupted", "error"],
    route: str = "direct",
    outcome: str = "completed",
    citations: list[dict[str, Any]] | None = None,
    artifacts: Mapping[str, Any] | None = None,
    trace_id: str = "",
    usage: Any = None,
    interrupts: list[Any] | None = None,
    stateless: bool = False,
) -> AIResponse:
    """Compile every execution terminal state through one response seam."""
    semantic_artifacts = _semantic_artifacts(outcome=outcome, artifacts=artifacts or {})
    semantic = project_answer(
        content=content,
        status=status,
        citations=citations or [],
        artifacts=semantic_artifacts,
    )
    return compose_canonical_response(
        status=status,
        content=content,
        response=semantic,
        citations=citations or [],
        route=route,
        outcome=outcome,
        artifacts=semantic_artifacts,
        trace_id=trace_id,
        usage=usage,
        interrupts=interrupts,
        stateless=stateless,
    )


def compose_canonical_response(
    *,
    status: Literal["completed", "interrupted", "error"],
    content: str = "",
    response: AIResponse | None,
    citations: list[dict[str, Any]],
    route: str,
    artifacts: Mapping[str, Any],
    trace_id: str,
    outcome: str = "completed",
    usage: Any = None,
    interrupts: list[Any] | None = None,
    stateless: bool = False,
) -> AIResponse:
    """Compile the execution result into the single source-of-truth contract."""
    blocks = list(response.blocks) if response is not None else []
    if not blocks and content.strip():
        blocks = [AnswerBlock(id="block_1", type="paragraph", content=content.strip())]
    kind = resolve_response_kind(
        status=status,
        outcome=outcome,
        stance=response.stance if response is not None else None,
        citations=citations,
        route=route,
    )
    provenance = response.provenance if response is not None else None
    if provenance is not None and trace_id:
        provenance = provenance.model_copy(update={"trace_id": trace_id})
    quality = response.quality if response is not None else None
    fallback_stance = response.stance if response is not None else None
    return AIResponse(
        kind=cast(Any, kind),
        status=status,
        route=route,
        outcome=outcome,
        stance=response.stance if response is not None else None,
        summary=response.summary if response is not None else content.strip(),
        blocks=blocks,
        claims=list(response.claims) if response is not None else [],
        citations=citations,
        validation=cast(Any, {"schema_valid": True, "constraints_passed": True}),
        quality=cast(
            Any,
            quality
            or {
                "schema_valid": True,
                "grounded": resolve_groundedness(
                    citations=citations,
                    stance=str(fallback_stance or ""),
                    artifacts=artifacts,
                ),
            },
        ),
        provenance=cast(
            Any,
            provenance
            or {
                "agents": [],
                "models": [],
                "sources": [str(item.get("id")) for item in citations if item.get("id")],
                "trace_id": trace_id,
            },
        ),
        error=response.error if response is not None else None,
        uncertainty=response.uncertainty if response is not None else None,
        follow_up=response.follow_up if response is not None else None,
        artifacts=dict(artifacts),
        interrupts=list(interrupts or []),
        usage=_dump(usage) if usage is not None else {},
        stateless=stateless,
    )


def assemble_error_response(
    *,
    code: str,
    message: str,
    trace_id: str,
    retryable: bool = False,
    action: Literal["retry", "clarify", "provide_source", "reauthenticate", "none"] = "none",
    route: str = "error",
    outcome: Literal[
        "completed", "clarified", "abstained", "operational_error"
    ] = "operational_error",
) -> AIResponse:
    """Build one canonical safe error envelope for HTTP and SSE adapters."""
    return AIResponse(
        status="error",
        kind="error",
        summary=message,
        route=route,
        outcome=outcome,
        error=ResponseError(
            code=code,
            message=message,
            retryable=retryable,
            action=action,
        ),
        provenance=cast(Any, {"trace_id": trace_id}),
    )


__all__ = [
    "assemble_error_response",
    "compile_response",
    "resolve_response_kind",
    "resolve_response_outcome",
]
