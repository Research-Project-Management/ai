"""Lifecycle, health, and quality feedback registry for platform LLM roles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ai.observability.metrics import LLMCallMetrics
from ai.shared.config.llm import LLMConfig, supports_reasoning_effort
from ai.shared.llm.factory import ModelRole, resolve_role_model

LifecyclePhase = Literal["warming", "ready", "degraded", "draining", "closed"]


@dataclass(frozen=True)
class LLMQualityFeedback:
    """A reviewed quality signal; it never mutates routing on its own."""

    role: ModelRole
    model: str
    score: float
    source: str


@dataclass(frozen=True)
class LLMRoleSnapshot:
    """Operational and reviewed quality state for one canonical LLM role."""

    role: ModelRole
    model: str
    phase: LifecyclePhase
    configured: bool
    supports_reasoning: bool
    calls: int
    errors: int
    recent_calls: int
    recent_errors: int
    error_rate: float
    quality_score: float | None
    recommendation: str


class LLMLifecycle:
    """Deep module for the LLM role lifecycle and conservative quality decisions.

    The interface deliberately exposes observations and recommendations only. Routing
    changes remain an explicit deployment/configuration action after review.
    """

    _ERROR_RATE_THRESHOLD = 0.20
    _QUALITY_THRESHOLD = 0.80
    _HEALTH_WINDOW_SECONDS = 300.0

    def __init__(self, config: LLMConfig, metrics: LLMCallMetrics) -> None:
        self._config = config
        self._metrics = metrics
        self._phase: LifecyclePhase = "ready"
        self._feedback: dict[tuple[ModelRole, str], LLMQualityFeedback] = {}

    def record_feedback(self, feedback: LLMQualityFeedback) -> None:
        """Store a reviewed evaluator signal without changing model selection."""
        bounded_score = min(1.0, max(0.0, float(feedback.score)))
        self._feedback[(feedback.role, feedback.model)] = LLMQualityFeedback(
            role=feedback.role,
            model=feedback.model,
            score=bounded_score,
            source=feedback.source.strip() or "review",
        )

    def mark_draining(self) -> None:
        """Stop considering the registry ready while existing calls finish."""
        self._phase = "draining"

    def mark_warming(self) -> None:
        """Mark provider connectivity as being established during startup."""
        if self._phase not in {"draining", "closed"}:
            self._phase = "warming"

    def mark_ready(self) -> None:
        """Mark startup warm-up successful without changing model routing."""
        if self._phase not in {"draining", "closed"}:
            self._phase = "ready"

    def mark_degraded(self) -> None:
        """Keep the service available while exposing an incomplete warm-up."""
        if self._phase not in {"draining", "closed"}:
            self._phase = "degraded"

    def close(self) -> None:
        """Mark the registry closed after all role runnables have been released."""
        self._phase = "closed"

    def snapshot(self) -> dict[str, object]:
        """Return a JSON-ready lifecycle snapshot for health and evaluation tooling."""
        roles = {
            role: self._role_snapshot(role)
            for role in ("default", "orchestrator", "execution", "fallback")
        }
        return {
            "phase": self._phase,
            "health_basis": {
                "kind": "rolling_window",
                "window_seconds": self._HEALTH_WINDOW_SECONDS,
                "cumulative_counters_are_audit_only": True,
            },
            "roles": {
                role: {
                    "model": state.model,
                    "phase": state.phase,
                    "configured": state.configured,
                    "supports_reasoning": state.supports_reasoning,
                    "calls": state.calls,
                    "errors": state.errors,
                    "recent_calls": state.recent_calls,
                    "recent_errors": state.recent_errors,
                    "error_rate": state.error_rate,
                    "quality_score": state.quality_score,
                    "recommendation": state.recommendation,
                }
                for role, state in roles.items()
            },
        }

    def _role_snapshot(self, role: ModelRole) -> LLMRoleSnapshot:
        model = resolve_role_model(self._config, role, None)
        key = f"{role}:{model}"
        cumulative = self._metrics.snapshot().get(key, {})
        recent = self._metrics.recent_snapshot(window_seconds=self._HEALTH_WINDOW_SECONDS).get(
            key, {}
        )
        calls = int(cumulative.get("calls", 0))
        errors = int(cumulative.get("errors", 0))
        recent_calls = int(recent.get("calls", 0))
        recent_errors = int(recent.get("errors", 0))
        error_rate = round(recent_errors / recent_calls, 6) if recent_calls else 0.0
        feedback = self._feedback.get((role, model))
        phase = self._phase
        recommendation = "stable"
        if phase == "closed":
            recommendation = "closed"
        elif phase == "draining":
            recommendation = "draining"
        elif recent_calls and error_rate >= self._ERROR_RATE_THRESHOLD:
            phase = "degraded"
            recommendation = "review reliability and provider routing"
        elif feedback is not None and feedback.score < self._QUALITY_THRESHOLD:
            recommendation = "review quality signal before changing routing"
        return LLMRoleSnapshot(
            role=role,
            model=model,
            phase=phase,
            configured=any(
                key.get_secret_value().strip() not in {"", "not-set"}
                for key in self._config.role_api_key_pool(role)
            ),
            supports_reasoning=self._supports_reasoning(model),
            calls=calls,
            errors=errors,
            recent_calls=recent_calls,
            recent_errors=recent_errors,
            error_rate=error_rate,
            quality_score=feedback.score if feedback is not None else None,
            recommendation=recommendation,
        )

    def _supports_reasoning(self, model: str) -> bool:
        return supports_reasoning_effort(model)


__all__ = ["LLMLifecycle", "LLMQualityFeedback", "LLMRoleSnapshot", "LifecyclePhase"]
