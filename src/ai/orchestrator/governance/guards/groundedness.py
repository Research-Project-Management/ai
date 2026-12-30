"""Groundedness and completion guard."""

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.harness.verification.contract import evaluate_groundedness_signals
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.output import DraftOutput


class GroundednessIntegrityGuard:
    """Record groundedness and incomplete-todo verification signals."""

    supports_live_streaming: bool = True

    async def validate(
        self,
        draft: DraftOutput,
        state: Any,
        config: RunnableConfig,
    ) -> DraftOutput:
        profile = HarnessProfile.from_config(config)
        if not profile.completion_verifier:
            return draft
        grounded, low_evidence, incomplete_todos = evaluate_groundedness_signals(draft, state)
        verification = {
            "grounded": grounded,
            "low_evidence": low_evidence,
            "incomplete_todos": incomplete_todos,
        }
        return draft.model_copy(
            update={"artifacts": {**draft.artifacts, "verification": verification}}
        )


__all__ = ["GroundednessIntegrityGuard"]
