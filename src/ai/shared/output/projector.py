"""Project validated runtime output into the provider-neutral answer contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

from ai.shared.contracts.output import (
    AIResponse,
    AnswerBlock,
    AnswerClaim,
    AnswerFollowUp,
    AnswerProvenance,
    AnswerQuality,
    AnswerUncertainty,
)


def _summary(content: str, limit: int = 240) -> str:
    first = content.strip().splitlines()[0] if content.strip() else ""
    if len(first) <= limit:
        return first
    return first[: limit - 1].rstrip() + "…"


def _stance(*, status: str, artifacts: Mapping[str, Any]) -> str:
    outcome = str(artifacts.get("answer_outcome") or "").lower()
    if outcome in {"clarify", "needs_clarification"}:
        return "needs_clarification"
    if outcome in {"insufficient", "abstain", "abstained"}:
        return "insufficient_evidence"
    if outcome in {"refused", "policy_blocked", "blocked"}:
        return "refused"
    if status != "completed" or artifacts.get("timeout") is True:
        return "insufficient_evidence"
    if artifacts.get("low_evidence") is True:
        return "mixed"
    return "supported"


def _citations(raw: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for index, item in enumerate(raw, start=1):
        citation = dict(item)
        citation.setdefault("id", f"cite_{index}")
        result.append(citation)
    return result


def _claims(
    artifacts: Mapping[str, Any], citations: Sequence[Mapping[str, Any]]
) -> list[AnswerClaim]:
    raw_claims = artifacts.get("claims")
    if not isinstance(raw_claims, list):
        return []
    citation_ids = [str(item.get("id")) for item in citations if item.get("id")]
    claims: list[AnswerClaim] = []
    for index, raw in enumerate(raw_claims, start=1):
        if not isinstance(raw, Mapping) or not str(raw.get("text") or "").strip():
            continue
        raw_ids = raw.get("citation_ids")
        linked_ids = [str(value) for value in raw_ids] if isinstance(raw_ids, list) else []
        claims.append(
            AnswerClaim(
                id=str(raw.get("id") or f"claim_{index}"),
                text=str(raw["text"]).strip(),
                support=cast(Any, str(raw.get("support") or "supported")),
                citation_ids=[value for value in linked_ids if value in citation_ids],
            )
        )
    return claims


def _uncertainty(*, stance: str, artifacts: Mapping[str, Any]) -> AnswerUncertainty | None:
    raw = artifacts.get("uncertainty")
    if isinstance(raw, Mapping):
        return AnswerUncertainty(
            level=cast(Any, str(raw.get("level") or "medium")),
            reason=cast(Any, str(raw.get("reason") or "model_limit")),
            user_action=cast(Any, str(raw.get("user_action") or "none")),
        )
    if stance == "needs_clarification":
        return AnswerUncertainty(level="medium", reason="ambiguous_intent", user_action="clarify")
    if stance == "insufficient_evidence":
        return AnswerUncertainty(
            level="high", reason="missing_evidence", user_action="provide_source"
        )
    if stance == "mixed":
        return AnswerUncertainty(
            level="medium", reason="model_limit", user_action="verify_externally"
        )
    return None


def _follow_up(artifacts: Mapping[str, Any]) -> AnswerFollowUp | None:
    raw = artifacts.get("follow_up")
    if not isinstance(raw, Mapping):
        return None
    kind = str(raw.get("kind") or "none")
    if kind == "none":
        return None
    options = raw.get("options")
    return AnswerFollowUp(
        kind=cast(Any, kind),
        question=str(raw.get("question") or "").strip() or None,
        options=[str(value).strip() for value in options if str(value).strip()]
        if isinstance(options, list)
        else [],
    )


def resolve_groundedness(
    *,
    citations: Sequence[Mapping[str, Any]],
    stance: str,
    artifacts: Mapping[str, Any],
) -> bool:
    """Resolve groundedness from the verifier, with a pre-verifier fallback.

    The output verifier is authoritative once it has emitted a boolean verdict.
    The fallback keeps the projector usable for callers that intentionally build
    an answer before the verifier runs.
    """
    verification = artifacts.get("verification")
    if isinstance(verification, Mapping) and isinstance(verification.get("grounded"), bool):
        return bool(verification["grounded"])
    return bool(citations) and stance == "supported"


def project_answer(
    *,
    content: str,
    status: str,
    citations: Sequence[Mapping[str, Any]] = (),
    artifacts: Mapping[str, Any] | None = None,
) -> AIResponse:
    """Build a stable answer envelope without inventing claims or evidence."""
    safe_artifacts = artifacts or {}
    normalized_citations = _citations(citations)
    claims = _claims(safe_artifacts, normalized_citations)
    stance = _stance(status=status, artifacts=safe_artifacts)
    grounded = resolve_groundedness(
        citations=normalized_citations,
        stance=stance,
        artifacts=safe_artifacts,
    )
    block_type = "callout" if stance == "insufficient_evidence" else "paragraph"
    return AIResponse(
        status="error" if status != "completed" else "completed",
        kind=(
            "clarification"
            if stance == "needs_clarification"
            else "refusal"
            if stance == "refused"
            else "research_answer"
            if normalized_citations
            else "conversation_answer"
        ),
        stance=cast(Any, stance),
        summary=_summary(content),
        blocks=[AnswerBlock(id="block_1", type=block_type, content=content.strip())]
        if content.strip()
        else [],
        claims=claims,
        citations=normalized_citations,
        uncertainty=_uncertainty(stance=stance, artifacts=safe_artifacts),
        follow_up=_follow_up(safe_artifacts),
        provenance=AnswerProvenance(
            agents=[str(safe_artifacts["agent"])]
            if str(safe_artifacts.get("agent") or "").strip()
            else [],
            models=[str(safe_artifacts["model"])]
            if str(safe_artifacts.get("model") or "").strip()
            else [],
            sources=[str(item["id"]) for item in normalized_citations if item.get("id")],
            trace_id=str(safe_artifacts.get("trace_id") or ""),
        ),
        quality=AnswerQuality(
            schema_valid=True,
            grounded=grounded,
            confidence=0.9 if grounded else 0.45,
        ),
    )


__all__ = ["project_answer", "resolve_groundedness"]
