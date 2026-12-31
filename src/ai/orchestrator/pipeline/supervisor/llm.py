"""LLM adapter for Supervisor planning."""

from __future__ import annotations

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphBubbleUp

from ai.orchestrator.context.budget import (
    SlidingWindowContextPolicy,
    resolve_turn_budget,
)
from ai.orchestrator.context.history.compact import is_context_overflow_error
from ai.orchestrator.context.resolve import latest_user_query
from ai.orchestrator.pipeline.supervisor.delegation import intake_handoff_requests
from ai.orchestrator.pipeline.supervisor.parse import parse_routing_decision
from ai.orchestrator.prompting.supervisor import build_supervisor_prompt
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.context_policy import ContextWindowPolicy
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.extensions.skills import SkillRegistry
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import (
    extract_text,
    is_unexpected_tool_call_error,
    with_nostream,
)
from ai.shared.prompting.composer import build_prompt_message


class LLMSupervisorPlanner:
    """Invoke the Supervisor model and return a validated route decision."""

    def __init__(
        self,
        orchestrator_llm: ChatRunnable,
        *,
        context_policy: ContextWindowPolicy | None = None,
        max_rounds: int = 4,
        skill_registry: SkillRegistry | None = None,
    ) -> None:
        self._orchestrator_llm = orchestrator_llm
        self._context_policy: ContextWindowPolicy = context_policy or SlidingWindowContextPolicy(
            max_messages=6, max_chars=12_000
        )
        self._max_rounds = max_rounds
        self._skill_registry = skill_registry or SkillRegistry()

    async def plan(
        self,
        state: WorkflowState,
        registry: AgentRegistry,
        config: RunnableConfig,
    ) -> tuple[RouteDecision, RunUsage]:
        messages = state.get("messages", [])
        prior_outputs = state.get("agent_outputs", [])
        if not latest_user_query(messages):
            return RouteDecision(
                mode="agent" if prior_outputs else "answer",
                status="blocked" if prior_outputs else "ready",
                reasoning="empty query",
            ), RunUsage()
        recent = self._context_policy.select_messages(
            messages,
            summary=state.get("session_summary"),
            budget=resolve_turn_budget(state),
        )
        profile = HarnessProfile.from_config(config)
        handoff_requests = intake_handoff_requests(
            state.get("blackboard") or (),
            registry=registry,
        )
        skill_catalog, _ = self._skill_registry.render_catalog_if_changed(None)
        system_prompt = build_supervisor_prompt(
            registry.format_catalog(),
            round_count=state.get("round_count", 1),
            max_rounds=self._max_rounds,
            plan_summary=state.get("plan_summary", ""),
            remaining_stages=state.get("remaining_stages") or (),
            prior_outputs=prior_outputs,
            request_context=state.get("context"),
            skill_catalog=skill_catalog,
            blackboard=state.get("blackboard") or (),
            entity_ledger=state.get("entity_ledger") or (),
            verification_feedback=str(state.get("verification_feedback") or ""),
            blackboard_enabled=profile.handoff_blackboard,
            classification_result=state.get("classification_result"),
            classification_context=state.get("classification_context"),
            handoff_requests=handoff_requests,
        )
        call_cfg = with_nostream(config)
        prompt_messages: list[BaseMessage] = [build_prompt_message(system_prompt), *recent]
        try:
            response = await self._orchestrator_llm.ainvoke(prompt_messages, config=call_cfg)
        except GraphBubbleUp:
            raise
        except Exception as exc:
            if is_unexpected_tool_call_error(exc):
                response = await self._orchestrator_llm.ainvoke(
                    [
                        build_prompt_message(
                            system_prompt,
                            suffix="CRITICAL: Native tool calling is disabled. Respond ONLY with the raw JSON routing object as plain text.",
                        ),
                        *recent,
                    ],
                    config=call_cfg,
                )
            elif is_context_overflow_error(exc) and len(recent) > 2:
                response = await self._orchestrator_llm.ainvoke(
                    [build_prompt_message(system_prompt), *recent[-2:]], config=call_cfg
                )
            else:
                raise
        decision = parse_routing_decision(
            extract_text(response.content),
            registry,
            has_prior_outputs=bool(prior_outputs),
            has_unresolved_questions=any(
                bool(output.artifacts.get("unresolved_questions")) for output in prior_outputs
            ),
        )
        return decision, RunUsage.from_message(response)


__all__ = ["LLMSupervisorPlanner"]
