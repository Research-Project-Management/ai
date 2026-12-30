"""Tests for semantic context planning and policy bounding."""

from ai.orchestrator.context.context_planner import (
    bound_context_plan,
    default_context_plan,
    normalize_context_plan_payload,
)
from ai.shared.contracts.workflow.context_plan import ContextPlan


def test_default_context_plan_is_bounded_to_available_keys() -> None:
    plan = default_context_plan(
        available_keys=("active_topic", "space_memory", "secret_token"),
    )

    assert plan.required_keys == ("active_topic",)
    assert plan.optional_keys == ("space_memory",)
    assert "secret_token" not in plan.required_keys


def test_context_plan_policy_removes_unavailable_and_duplicate_keys() -> None:
    plan = ContextPlan(
        required_keys=("active_topic", "missing", "active_topic"),
        optional_keys=("space_memory", "missing"),
        agent_keys={"rag_agent": ("space_memory", "missing", "space_memory")},
    )

    bounded = bound_context_plan(plan, available_keys=("active_topic", "space_memory"))

    assert bounded.required_keys == ("active_topic",)
    assert bounded.optional_keys == ("space_memory",)
    assert bounded.agent_keys == {"rag_agent": ("space_memory",)}


def test_context_plan_contract_keeps_minimum_budget_for_provider_output() -> None:
    payload = normalize_context_plan_payload({"max_context_chars": 256})

    assert ContextPlan.model_validate(payload).max_context_chars == 1_000
