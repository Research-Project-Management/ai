"""Grounding decisions used by RAG verification and citation projection."""

from collections.abc import Sequence
from typing import Literal

from .support import SupportLink

GroundingStatus = Literal["grounded", "partial", "unsupported", "not_assessed"]
AnswerOutcome = Literal["complete", "partial", "insufficient"]
ReleaseDecision = Literal[
    "release_complete",
    "release_partial",
    "abstain",
    "operational_error",
]


def is_supported(link: SupportLink) -> bool:
    """Return whether the evidence fully supports a claim."""
    return link.status == "supported" and bool(link.evidence_ids)


def is_citeable(link: SupportLink) -> bool:
    """Return whether a claim may emit citations in the final answer."""
    return link.status in {"supported", "partial"} and bool(link.evidence_ids)


def resolve_grounding_status(links: Sequence[SupportLink]) -> GroundingStatus:
    """Classify a claim assessment set once for every downstream caller."""
    if not links:
        return "not_assessed"
    statuses = {link.status for link in links}
    if "pending" in statuses:
        return "not_assessed"
    if statuses <= {"supported", "partial"}:
        return "grounded"
    if statuses & {"supported", "partial"}:
        return "partial"
    return "unsupported"


def resolve_answer_outcome(
    *,
    abstained: bool,
    evidence_verdict: str,
    grounding_status: GroundingStatus,
    verified: bool,
) -> AnswerOutcome:
    """Map bounded RAG evidence decisions to a caller-visible answer outcome."""
    if abstained or evidence_verdict in {"incorrect", "insufficient"}:
        return "insufficient"
    if not verified or grounding_status in {"unsupported", "not_assessed"}:
        return "insufficient"
    if grounding_status == "partial" or evidence_verdict == "ambiguous":
        return "partial"
    return "complete"


def resolve_release_decision(
    *,
    answer_outcome: AnswerOutcome,
    abstained: bool,
    verified: bool,
    provider_failed: bool = False,
) -> ReleaseDecision:
    """Resolve one caller-facing release decision from the verified policy state."""
    if provider_failed:
        return "operational_error"
    if abstained or not verified or answer_outcome == "insufficient":
        return "abstain"
    if answer_outcome == "partial":
        return "release_partial"
    return "release_complete"


__all__ = [
    "AnswerOutcome",
    "GroundingStatus",
    "ReleaseDecision",
    "is_citeable",
    "is_supported",
    "resolve_answer_outcome",
    "resolve_grounding_status",
    "resolve_release_decision",
]
