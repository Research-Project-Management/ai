"""Grounding and answer-release policy shared by specialist agents."""

from collections.abc import Sequence
from typing import Literal

from ai.shared.grounding.support import SupportLink, SupportStatus

GroundingStatus = Literal["grounded", "partial", "unsupported", "not_assessed"]
AnswerOutcome = Literal["complete", "partial", "insufficient"]
ReleaseDecision = Literal["release_complete", "release_partial", "abstain", "operational_error"]
_SUPPORT_STATUS_MAP: dict[str, SupportStatus] = {
    "supported": "supported",
    "partial": "partial",
    "contradicted": "contradicted",
    "insufficient": "insufficient",
}


def normalize_support_link(
    *,
    claim_id: str,
    raw_status: str,
    raw_evidence_ids: object,
    allowed_evidence_ids: set[str],
    rationale: str = "",
) -> SupportLink:
    """Normalize assessor output and fail closed when support lacks evidence."""
    status: SupportStatus = _SUPPORT_STATUS_MAP.get(raw_status, "insufficient")
    evidence_ids = (
        tuple(item for item in raw_evidence_ids if item in allowed_evidence_ids)
        if isinstance(raw_evidence_ids, list)
        else ()
    )
    if status in {"supported", "partial"} and not evidence_ids:
        status = "insufficient"
    return SupportLink(
        claim_id=claim_id, evidence_ids=evidence_ids, status=status, rationale=rationale
    )


def is_supported(link: SupportLink) -> bool:
    return link.status == "supported" and bool(link.evidence_ids)


def is_citeable(link: SupportLink) -> bool:
    return link.status in {"supported", "partial"} and bool(link.evidence_ids)


def summarize_support_links(links: Sequence[SupportLink]) -> dict[str, int]:
    counts = {
        status: 0 for status in ("supported", "partial", "insufficient", "contradicted", "pending")
    }
    for link in links:
        counts[link.status] += 1
    return counts


def resolve_grounding_status(links: Sequence[SupportLink]) -> GroundingStatus:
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
    *, abstained: bool, evidence_verdict: str, grounding_status: GroundingStatus, verified: bool
) -> AnswerOutcome:
    if abstained or evidence_verdict in {"incorrect", "insufficient"}:
        return "insufficient"
    if not verified or grounding_status in {"unsupported", "not_assessed"}:
        return "insufficient"
    if grounding_status == "partial" or evidence_verdict == "ambiguous":
        return "partial"
    return "complete"


def resolve_release_decision(
    *, answer_outcome: AnswerOutcome, abstained: bool, verified: bool, provider_failed: bool = False
) -> ReleaseDecision:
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
    "normalize_support_link",
    "resolve_answer_outcome",
    "resolve_grounding_status",
    "resolve_release_decision",
    "summarize_support_links",
]
