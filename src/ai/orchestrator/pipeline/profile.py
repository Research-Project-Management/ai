"""Harness profile resolution for graph transition adapters."""

from langchain_core.runnables import RunnableConfig

from ai.harness.engine import MultiAgentHarness
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.workflow.state import WorkflowState


def resolve_active_profile(
    harness: MultiAgentHarness,
    state: WorkflowState,
    config: RunnableConfig | None = None,
) -> HarnessProfile:
    """Resolve the effective harness profile from runtime config or persisted state."""
    if config is not None:
        return harness.resolve_profile(config)
    stored = state.get("harness_profile")
    if isinstance(stored, HarnessProfile):
        return stored
    if isinstance(stored, dict):
        return HarnessProfile.model_validate(stored)
    return harness.default_profile


__all__ = ["resolve_active_profile"]
