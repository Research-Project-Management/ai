"""Unit tests for centralized harness HITL action-approval gate."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig

from ai.harness.engine import MultiAgentHarness
from ai.harness.security.approval import (
    evaluate_action_approval,
    verify_approval_response,
)


def test_evaluate_action_approval_policies() -> None:
    # Readonly blocks all non-read tiers monotonically.
    blocked = evaluate_action_approval(
        risk_tier="write",
        default_policy="readonly",
    )
    assert blocked.status == "block"
    assert blocked.is_blocked is True
    assert blocked.requires_human is False
    assert blocked.effective_policy == "readonly"

    assert evaluate_action_approval(risk_tier="read", default_policy="readonly").status == "allow"

    # Destructive policy confirms only destructive actions; all_writes confirms writes too.
    assert (
        evaluate_action_approval(risk_tier="write", default_policy="destructive").status == "allow"
    )
    confirm_destructive = evaluate_action_approval(
        risk_tier="destructive",
        default_policy="destructive",
    )
    assert confirm_destructive.status == "confirm"
    assert confirm_destructive.requires_human is True
    assert confirm_destructive.is_blocked is False

    all_writes = evaluate_action_approval(
        risk_tier="write",
        default_policy="all_writes",
    )
    assert all_writes.status == "confirm"
    assert all_writes.effective_policy == "all_writes"

    # Unrecognized policies fail closed on non-read/non-propose tiers.
    unknown_write = evaluate_action_approval(
        risk_tier="safe_write", default_policy="custom_unknown"
    )
    assert unknown_write.status == "confirm"

    # Disabled gate bypasses confirmation/block.
    disabled = evaluate_action_approval(
        risk_tier="destructive",
        default_policy="readonly",
        enabled=False,
    )
    assert disabled.status == "allow"
    assert disabled.reason == "approval gate disabled"


def test_verify_approval_response_handles_scalars_dicts_and_interrupt_lists() -> None:
    assert verify_approval_response(True) is True
    assert verify_approval_response(False) is False
    assert verify_approval_response("approved") is True
    assert verify_approval_response("reject") is False
    assert verify_approval_response({"approved": True}) is True
    assert verify_approval_response({"decision": "yes"}) is True
    assert (
        verify_approval_response(
            [
                {"interruptId": "int-1", "type": "reject"},
                {"interruptId": "int-2", "type": "approve"},
            ],
            interrupt_id="int-2",
        )
        is True
    )
    assert (
        verify_approval_response(
            [{"interruptId": "int-1", "type": "approve"}],
            interrupt_id="int-missing",
        )
        is False
    )


def test_harness_evaluate_action_risk_respects_profile_and_default_policy() -> None:
    harness = MultiAgentHarness()
    full_cfg: RunnableConfig = {
        "configurable": {
            "harness_profile": "full",
        }
    }
    no_airgap_cfg: RunnableConfig = {
        "configurable": {
            "harness_profile": "without_airgap",
        }
    }

    verdict = harness.evaluate_action_risk(
        risk_tier="write",
        default_policy="all_writes",
        config=full_cfg,
    )
    assert verdict.status == "confirm"
    assert verdict.effective_policy == "all_writes"

    allowed = harness.evaluate_action_risk(
        risk_tier="write",
        default_policy="destructive",
        config=full_cfg,
    )
    assert allowed.status == "allow"
    assert allowed.effective_policy == "destructive"

    bypassed = harness.evaluate_action_risk(
        risk_tier="destructive",
        default_policy="readonly",
        config=no_airgap_cfg,
    )
    assert bypassed.status == "allow"
