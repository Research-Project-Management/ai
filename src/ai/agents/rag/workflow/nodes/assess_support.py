"""Assess each answer claim against its linked evidence."""

from typing import Any

import httpx
import openai
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ai.agents.rag.workflow.prompts import build_support_prompt
from ai.agents.rag.workflow.state import RagState
from ai.orchestrator.governance.grounding_policy import normalize_support_link
from ai.shared.contracts.run_control import RunUsage
from ai.shared.grounding.support import SupportLink
from ai.shared.llm.errors import classify_upstream_failure
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, parse_json_object, with_nostream
from ai.shared.prompting.composer import build_prompt_message


def build_assess_support_node(*, llm: ChatRunnable):
    """Build the claim-scoped support assessment node."""

    def fallback_links(state: RagState) -> list[SupportLink]:
        rationale = "; ".join(state.get("faithfulness_issues") or ())
        return [
            link.model_copy(
                update={
                    # A verified answer is not the same as claim-level evidence support.
                    # Keep the link explicitly pending so the output can expose that
                    # citations were not claim-assessed, instead of calling them grounded.
                    "status": "insufficient" if not state.get("verified", False) else "pending",
                    "rationale": rationale or "claim_support_assessment_unavailable",
                }
            )
            for link in (state.get("support_links") or [])
        ]

    async def assess_support(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        claims = state.get("claims") or []
        evidence = state.get("evidence") or []
        links = state.get("support_links") or []
        if (
            state.get("abstain", False)
            or not claims
            or not evidence
            or not links
            or not any(link.evidence_ids for link in links)
        ):
            return {"support_links": fallback_links(state)}

        claim_lines = "\n".join(f"{claim.claim_id}: {claim.text}" for claim in claims)
        evidence_lines = "\n\n".join(
            f"{item.evidence_id} | source={item.locator.source_id} | page={item.locator.page}\n{item.content}"
            for item in evidence
        )
        messages = [
            build_prompt_message(build_support_prompt()),
            HumanMessage(content=f"Claims:\n{claim_lines}\n\nEvidence:\n{evidence_lines}"),
        ]
        response = None
        payload: dict[str, Any] | None = None
        for _attempt in range(2):
            try:
                candidate = await llm.ainvoke(messages, config=with_nostream(config))
                candidate_payload = parse_json_object(extract_text(candidate.content))
                candidate_claims = candidate_payload.get("claims") if candidate_payload else None
                if not isinstance(candidate_claims, list):
                    raise TypeError("support assessor returned no claims list")
                response = candidate
                payload = candidate_payload
                break
            except (ValueError, TypeError):
                # Retry once for transient provider/structured-output failures; final failure
                # remains conservative and leaves links pending rather than inventing support.
                continue
            except (httpx.HTTPError, openai.APIError, OSError, RuntimeError, TimeoutError) as exc:
                if classify_upstream_failure(exc).retryable:
                    continue
                break
        if response is None or payload is None:
            # Assessment is best-effort; preserve the verified pipeline with conservative links.
            return {"support_links": fallback_links(state)}

        raw_claims = payload.get("claims")
        if not isinstance(raw_claims, list):
            return {"support_links": fallback_links(state)}

        allowed = {link.claim_id: set(link.evidence_ids) for link in links}
        assessed: dict[str, SupportLink] = {}
        for item in raw_claims:
            if not isinstance(item, dict):
                continue
            claim_id = str(item.get("claim_id") or "")
            if claim_id not in allowed:
                continue
            assessed[claim_id] = normalize_support_link(
                claim_id=claim_id,
                raw_status=str(item.get("status") or "insufficient"),
                raw_evidence_ids=item.get("evidence_ids"),
                allowed_evidence_ids=allowed[claim_id],
                rationale=str(item.get("rationale") or ""),
            )

        final_links = [
            assessed.get(link.claim_id, link.model_copy(update={"status": "insufficient"}))
            for link in links
        ]
        return {
            "support_links": final_links,
            "usage": (state.get("usage") or RunUsage()).merge(RunUsage.from_message(response)),
        }

    return assess_support
