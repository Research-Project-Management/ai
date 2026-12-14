"""In-process registry for active prompt definitions."""

from __future__ import annotations

from collections.abc import Iterable

from ai.shared.prompting.contracts import PromptDefinition


class PromptRegistry:
    """Resolve active prompt definitions by stable prompt id and optional version."""

    def __init__(self, definitions: Iterable[PromptDefinition] = ()) -> None:
        self._definitions: dict[tuple[str, str], PromptDefinition] = {}
        for definition in definitions:
            self.register(definition)

    def register(self, definition: PromptDefinition) -> None:
        self._definitions[(definition.prompt_id, definition.version)] = definition

    def get(self, prompt_id: str, *, version: str | None = None) -> PromptDefinition:
        matches = [
            definition
            for (candidate_id, _), definition in self._definitions.items()
            if candidate_id == prompt_id and (version is None or definition.version == version)
        ]
        active = [definition for definition in matches if definition.status == "active"]
        if not active:
            raise KeyError(f"No active prompt definition registered for {prompt_id!r}")
        return sorted(active, key=lambda item: item.version)[-1]

    def list(self) -> tuple[PromptDefinition, ...]:
        return tuple(self._definitions.values())


DEFAULT_PROMPT_REGISTRY = PromptRegistry(
    (
        PromptDefinition(
            prompt_id="orchestrator.classifier",
            version="1",
            owner="orchestrator",
            purpose="classify user intent and execution shape",
            use_case="classifier",
            model_profile="control",
            input_contract="ClassificationContext",
            output_schema="ClassificationResult",
            eval_suite="classification",
            risk_level="high",
        ),
        PromptDefinition(
            prompt_id="orchestrator.context_compaction",
            version="1",
            use_case="context",
            model_profile="control",
            output_schema="SessionSummary",
        ),
        PromptDefinition(
            prompt_id="orchestrator.context_planner",
            version="1",
            owner="orchestrator",
            purpose="select and budget context",
            use_case="context",
            model_profile="control",
            input_contract="ContextPlanningInput",
            output_schema="ContextPlan",
            eval_suite="context_planning",
        ),
        PromptDefinition(
            prompt_id="orchestrator.supervisor",
            version="1",
            owner="orchestrator",
            purpose="select the next execution mode and agents",
            use_case="supervisor",
            model_profile="control",
            input_contract="SupervisorContext",
            output_schema="RouteDecision",
            eval_suite="supervisor_routing",
            risk_level="critical",
        ),
        PromptDefinition(
            prompt_id="orchestrator.direct",
            version="1",
            owner="orchestrator",
            purpose="answer the current user turn within the runtime scope",
            use_case="response",
            model_profile="response",
            input_contract="DirectRuntimeSnapshot",
            output_schema="text",
            eval_suite="direct_identity_scope_and_grounding",
            risk_level="high",
        ),
        PromptDefinition(
            prompt_id="orchestrator.synthesis",
            version="1",
            use_case="response",
            model_profile="response",
            output_schema="text",
        ),
        PromptDefinition(
            prompt_id="agent.editor.planner",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="ToolAction",
        ),
        PromptDefinition(
            prompt_id="agent.editor.synthesis",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="text",
        ),
        PromptDefinition(
            prompt_id="agent.experiment.planner",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="ToolAction",
        ),
        PromptDefinition(
            prompt_id="agent.experiment.synthesis",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="text",
        ),
        PromptDefinition(
            prompt_id="agent.library.planner",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="ToolAction",
        ),
        PromptDefinition(
            prompt_id="agent.library.synthesis",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="text",
        ),
        PromptDefinition(
            prompt_id="agent.project.planner",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="ToolAction",
        ),
        PromptDefinition(
            prompt_id="agent.project.synthesis",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="text",
        ),
        PromptDefinition(
            prompt_id="agent.rag.query_preparation",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="QueryPlan",
        ),
        PromptDefinition(
            prompt_id="agent.rag.grade",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="EvidenceGrade",
        ),
        PromptDefinition(
            prompt_id="agent.rag.verify",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="Verification",
        ),
        PromptDefinition(
            prompt_id="agent.rag.support",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="ClaimSupport",
        ),
        PromptDefinition(
            prompt_id="agent.rag.grounded_answer",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="text",
        ),
        PromptDefinition(
            prompt_id="agent.web_search.planner",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="SearchPlan",
        ),
        PromptDefinition(
            prompt_id="agent.web_search.coverage",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="Coverage",
        ),
        PromptDefinition(
            prompt_id="agent.web_search.synthesis",
            version="1",
            use_case="specialist",
            model_profile="specialist",
            output_schema="text",
        ),
    )
)


__all__ = ["DEFAULT_PROMPT_REGISTRY", "PromptRegistry"]
