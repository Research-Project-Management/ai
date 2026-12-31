"""Claim-level grounding seam for externally retrieved web evidence."""

import re
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ai.agents.web_search.capabilities.ranking.contracts import RankedWebEvidence
from ai.orchestrator.governance.grounding_policy import (
    is_citeable,
    normalize_support_link,
    resolve_answer_outcome,
    resolve_grounding_status,
    resolve_release_decision,
    summarize_support_links,
)
from ai.shared.citations.markers import extract_cited_indices, sanitize_citation_markers
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.run_control import RunUsage
from ai.shared.grounding.claim import Claim
from ai.shared.grounding.evidence import Evidence, SourceLocator
from ai.shared.grounding.support import SupportLink
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, parse_json_object, with_nostream
from ai.shared.prompting.composer import build_prompt_message

_CITATION_RE = re.compile(r"\[\[?cite:\s*[^\]]+\]\]", re.IGNORECASE)
_SENTENCE_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+")


def evidence_from_web(items: Sequence[RankedWebEvidence]) -> list[Evidence]:
    """Convert ranked external records into the shared grounding contract."""
    return [
        Evidence(
            evidence_id=f"web:{item.source_id}",
            locator=SourceLocator(source_id=item.source_id, locator=item.url),
            content=item.content or item.snippet,
            title=item.title,
            url=item.url,
        )
        for item in items
        if (item.content or item.snippet).strip()
    ]


def claims_from_answer(answer: str, *, max_index: int) -> list[Claim]:
    """Split the draft into independently assessable claims."""
    claims: list[Claim] = []
    for raw in _SENTENCE_RE.split(answer.strip()):
        clean = _CITATION_RE.sub("", raw).strip(" -•\t")
        if clean:
            claims.append(
                Claim(
                    claim_id=f"claim-{len(claims) + 1}",
                    text=clean,
                    citation_indices=tuple(extract_cited_indices(raw, max_index=max_index)),
                )
            )
    return claims


def links_from_citations(
    claims: Sequence[Claim], evidence: Sequence[Evidence]
) -> list[SupportLink]:
    """Create conservative claim/evidence candidates from explicit citation markers."""
    by_index = {index: item.evidence_id for index, item in enumerate(evidence, start=1)}
    return [
        SupportLink(
            claim_id=claim.claim_id,
            evidence_ids=tuple(
                by_index[index] for index in claim.citation_indices if index in by_index
            ),
            status="pending",
        )
        for claim in claims
    ]


class WebGrounding:
    """Deep module owning claim assessment and release projection for web answers."""

    def __init__(self, llm: ChatRunnable) -> None:
        self._llm = llm

    async def assess(
        self,
        *,
        claims: Sequence[Claim],
        evidence: Sequence[Evidence],
        links: Sequence[SupportLink],
        config: RunnableConfig,
    ) -> tuple[list[SupportLink], RunUsage]:
        """Assess only cited evidence; missing/invalid assessor output fails closed."""
        if not claims or not evidence or not links or not any(link.evidence_ids for link in links):
            return [
                link.model_copy(update={"status": "insufficient"}) for link in links
            ], RunUsage()
        claim_text = "\n".join(f"{c.claim_id}: {c.text}" for c in claims)
        evidence_text = "\n\n".join(
            f"{item.evidence_id} | {item.title} | {item.url}\n{item.content}" for item in evidence
        )
        prompt = build_prompt_message(
            "You assess claim support from untrusted web evidence. Return strict JSON only. "
            'Schema: {"claims":[{"claim_id":"...","status":"supported|partial|contradicted|insufficient",'
            '"evidence_ids":["..."],"rationale":"..."}]}. '
            "Use only evidence explicitly linked to each claim. Never infer missing evidence."
        )
        response = None
        payload: dict[str, Any] | None = None
        messages = [
            prompt,
            HumanMessage(content=f"Claims:\n{claim_text}\n\nEvidence:\n{evidence_text}"),
        ]
        call_config = with_nostream(config)
        for _ in range(2):
            try:
                candidate = await self._llm.ainvoke(messages, config=call_config)
                parsed = parse_json_object(extract_text(candidate.content))
            except (RuntimeError, ValueError, TypeError, TimeoutError, OSError):
                # Try the next bounded grounding attempt; the final result is handled below.
                continue
            if not isinstance(parsed.get("claims") if parsed else None, list):
                continue
            response, payload = candidate, parsed
            break
        if response is None or payload is None:
            return [
                link.model_copy(update={"status": "insufficient"}) for link in links
            ], RunUsage()
        allowed = {link.claim_id: set(link.evidence_ids) for link in links}
        assessed: dict[str, SupportLink] = {}
        for item in payload["claims"]:
            if not isinstance(item, dict) or str(item.get("claim_id") or "") not in allowed:
                continue
            claim_id = str(item["claim_id"])
            assessed[claim_id] = normalize_support_link(
                claim_id=claim_id,
                raw_status=str(item.get("status") or "insufficient"),
                raw_evidence_ids=item.get("evidence_ids"),
                allowed_evidence_ids=allowed[claim_id],
                rationale=str(item.get("rationale") or ""),
            )
        result = [
            assessed.get(link.claim_id, link.model_copy(update={"status": "insufficient"}))
            for link in links
        ]
        return result, RunUsage.from_message(response)

    def release(
        self,
        *,
        answer: str,
        claims: Sequence[Claim],
        evidence: Sequence[Evidence],
        links: Sequence[SupportLink],
        abstained: bool,
    ) -> dict[str, Any]:
        """Emit only citations backed by assessed support links and resolve release policy."""
        evidence_index = {item.evidence_id: index for index, item in enumerate(evidence, start=1)}
        supported_ids = {
            evidence_id for link in links if is_citeable(link) for evidence_id in link.evidence_ids
        }
        repaired = answer
        for claim, link in zip(claims, links, strict=False):
            indices = [evidence_index[eid] for eid in link.evidence_ids if eid in supported_ids]
            if (
                indices
                and claim.text in repaired
                and not extract_cited_indices(claim.text, max_index=len(evidence))
            ):
                repaired = repaired.replace(claim.text, f"{claim.text} [[cite:{indices[0]}]]", 1)
        requested = extract_cited_indices(repaired, max_index=len(evidence))
        citations = [
            CitationItem(
                index=index,
                source_id=evidence[index - 1].locator.source_id,
                evidence_id=evidence[index - 1].evidence_id,
                title=evidence[index - 1].title,
                url=evidence[index - 1].url,
                locator=evidence[index - 1].locator.locator,
                snippet=evidence[index - 1].content[:280],
            )
            for index in requested
            if evidence[index - 1].evidence_id in supported_ids
        ]
        valid = {item.index for item in citations if item.index is not None}
        cleaned, _, removed = sanitize_citation_markers(repaired, valid_indices=frozenset(valid))
        # Removing a citation for an unsupported claim is an intentional policy
        # action, not a malformed-marker failure. Marker validity was checked
        # during synthesis; grounding completeness is decided by the links.
        verified = bool(links) and all(link.status != "pending" for link in links)
        status = resolve_grounding_status(links)
        outcome = resolve_answer_outcome(
            abstained=abstained,
            evidence_verdict="sufficient" if evidence else "insufficient",
            grounding_status=status,
            verified=verified,
        )
        return {
            "final_answer": cleaned,
            "citations": citations,
            "verified": verified,
            "grounding_status": status,
            "grounding_counts": summarize_support_links(links),
            "answer_outcome": outcome,
            "release_decision": resolve_release_decision(
                answer_outcome=outcome, abstained=abstained, verified=verified
            ),
            "citation_markers_requested": len(requested),
            "citation_markers_emitted": len(citations),
            "citation_markers_removed": removed,
        }
