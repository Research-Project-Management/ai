"""Contract tests for the closed LLM runtime lifecycle."""

from pydantic import SecretStr

from ai.shared.config.llm import LLMConfig
from ai.shared.llm.lifecycle import LLMLifecycle, LLMQualityFeedback
from ai.shared.resilience.metrics import LLMCallMetrics


def test_lifecycle_exposes_all_roles_and_review_only_quality_feedback() -> None:
    config = LLMConfig(
        api_key=SecretStr("response-key"),
        model="response-model",
            orchestrator_model="openai/gpt-oss-20b",
            agent_model="specialist-model",
    )
    metrics = LLMCallMetrics()
    metrics.record_call(
            "orchestrator",
        "openai/gpt-oss-20b",
        latency_ms=10,
        ok=False,
    )
    lifecycle = LLMLifecycle(config, metrics)
    lifecycle.record_feedback(
        LLMQualityFeedback(
            role="agent",
            model="specialist-model",
            score=0.6,
            source="reviewer",
        )
    )

    snapshot = lifecycle.snapshot()
    assert snapshot["phase"] == "ready"
    assert set(snapshot["roles"]) == {"default", "orchestrator", "agent", "fallback"}
    assert snapshot["roles"]["orchestrator"]["phase"] == "degraded"
    assert snapshot["roles"]["agent"]["quality_score"] == 0.6
    assert "review quality" in snapshot["roles"]["agent"]["recommendation"]


def test_lifecycle_close_is_terminal_and_does_not_rewrite_routing() -> None:
    config = LLMConfig(api_key=SecretStr("key"), model="response-model")
    lifecycle = LLMLifecycle(config, LLMCallMetrics())

    lifecycle.mark_draining()
    assert lifecycle.snapshot()["phase"] == "draining"
    lifecycle.close()
    snapshot = lifecycle.snapshot()
    assert snapshot["phase"] == "closed"
    assert all(role["phase"] == "closed" for role in snapshot["roles"].values())
