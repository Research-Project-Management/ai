"""Contract tests for the closed LLM runtime lifecycle."""

from pydantic import SecretStr

from ai.observability.metrics import LLMCallMetrics
from ai.shared.config.llm import LLMConfig
from ai.shared.llm.lifecycle import LLMLifecycle, LLMQualityFeedback


def test_lifecycle_exposes_all_roles_and_review_only_quality_feedback() -> None:
    config = LLMConfig(
        _env_file=None,
        api_key=SecretStr("response-key"),
        model="response-model",
        execution_model="specialist-model",
    )
    metrics = LLMCallMetrics()
    metrics.record_call(
        "orchestrator",
        "response-model",
        latency_ms=10,
        ok=False,
    )
    lifecycle = LLMLifecycle(config, metrics)
    lifecycle.record_feedback(
        LLMQualityFeedback(
            role="execution",
            model="specialist-model",
            score=0.6,
            source="reviewer",
        )
    )

    snapshot = lifecycle.snapshot()
    assert snapshot["phase"] == "ready"
    assert set(snapshot["roles"]) == {"default", "orchestrator", "execution", "fallback"}
    assert snapshot["roles"]["orchestrator"]["phase"] == "degraded"
    assert snapshot["roles"]["execution"]["quality_score"] == 0.6
    assert "review quality" in snapshot["roles"]["execution"]["recommendation"]


def test_lifecycle_close_is_terminal_and_does_not_rewrite_routing() -> None:
    config = LLMConfig(api_keys=SecretStr("key"), model="response-model")
    lifecycle = LLMLifecycle(config, LLMCallMetrics())

    lifecycle.mark_draining()
    assert lifecycle.snapshot()["phase"] == "draining"
    lifecycle.close()
    snapshot = lifecycle.snapshot()
    assert snapshot["phase"] == "closed"
    assert all(role["phase"] == "closed" for role in snapshot["roles"].values())


def test_lifecycle_warmup_transitions_are_explicit() -> None:
    config = LLMConfig(_env_file=None, api_key=SecretStr("key"), model="model")
    lifecycle = LLMLifecycle(config, LLMCallMetrics())

    lifecycle.mark_warming()
    assert lifecycle.snapshot()["phase"] == "warming"
    lifecycle.mark_degraded()
    assert lifecycle.snapshot()["phase"] == "degraded"
    lifecycle.mark_ready()
    assert lifecycle.snapshot()["phase"] == "ready"
