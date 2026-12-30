"""Citation provenance guard."""

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.harness.verification.provenance import apply_citation_provenance_gate
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.output import DraftOutput


class CitationIntegrityGuard:
    """Deduplicate citations and remove phantom citation markers."""

    supports_live_streaming: bool = True

    async def validate(
        self,
        draft: DraftOutput,
        state: Any,
        config: RunnableConfig,
    ) -> DraftOutput:
        del state
        profile = HarnessProfile.from_config(config)
        sanitized, _ = apply_citation_provenance_gate(draft, enabled=profile.provenance_gate)
        return sanitized


__all__ = ["CitationIntegrityGuard"]
