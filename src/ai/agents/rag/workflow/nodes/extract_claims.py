"""Extract independently reviewable claims from a drafted answer."""

import re
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agents.rag.grounding.claim import Claim
from ai.agents.rag.workflow.state import RagState
from ai.shared.citations.markers import extract_cited_indices

_CITATION_RE = re.compile(r"\[\[?cite:\s*[^\]]+\]\]", re.IGNORECASE)
_SENTENCE_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+")


def _claims_from_text(text: str, *, max_index: int) -> list[Claim]:
    claims: list[Claim] = []
    normalized = text.strip()
    for punctuation in ".!?。！？":
        for marker in ("[[cite:", "[cite:"):
            normalized = normalized.replace(f"{punctuation} {marker}", f"{punctuation}{marker}")
    for raw in _SENTENCE_RE.split(normalized):
        clean = _CITATION_RE.sub("", raw).strip(" -•\t")
        if not clean:
            continue
        claims.append(
            Claim(
                claim_id=f"claim-{len(claims) + 1}",
                text=clean,
                citation_indices=tuple(
                    extract_cited_indices(raw, max_index=max_index)
                ),
            )
        )
    return claims


def build_extract_claims_node():
    """Build the deterministic claim-segmentation node."""

    async def extract_claims(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        del config
        answer = str(state.get("final_answer") or state.get("draft_answer") or "")
        claims = _claims_from_text(answer, max_index=len(state.get("ranked_desc") or []))
        return {"claims": claims}

    return extract_claims
