"""Deterministic per-run execution trace recorder for auditability and debugging."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ai.shared.contracts.harness import VerificationVerdict
from ai.shared.contracts.run_control import RunUsage


@dataclass(frozen=True)
class AgentTraceSpan:
    """Immutable structured span for one control-plane or agent operation."""

    agent: str
    round_index: int
    operation: str = "invoke_agent"
    task_id: str = ""
    prompt_id: str = ""
    prompt_version: str = ""
    model_provider: str = ""
    model_name: str = ""
    attempt: int = 0
    status: str = "ok"
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    note: str = ""


class RunTraceRecorder:
    """In-run deterministic recorder capturing spans, verification verdicts, and halt events."""

    def __init__(self, *, run_id: str = "", profile_name: str = "full") -> None:
        self._run_id = run_id
        self._profile_name = profile_name
        self._started_at = time.monotonic()
        self._spans: list[AgentTraceSpan] = []
        self._verdicts: list[VerificationVerdict] = []
        self._halt_reason: str = ""

    @property
    def run_id(self) -> str:
        """Identifier of the traced run."""
        return self._run_id

    @property
    def profile_name(self) -> str:
        """Active `HarnessProfile` name for this run."""
        return self._profile_name

    @property
    def spans(self) -> tuple[AgentTraceSpan, ...]:
        """Recorded agent execution spans in chronological order."""
        return tuple(self._spans)

    @property
    def verdicts(self) -> tuple[VerificationVerdict, ...]:
        """Recorded completion verification verdicts."""
        return tuple(self._verdicts)

    @property
    def halt_reason(self) -> str:
        """Non-empty reason if the run was halted early by a control signal."""
        return self._halt_reason

    def record_span(
        self,
        *,
        agent: str,
        round_index: int,
        operation: str = "invoke_agent",
        task_id: str = "",
        prompt_id: str = "",
        prompt_version: str = "",
        model_provider: str = "",
        model_name: str = "",
        attempt: int = 0,
        status: str = "ok",
        usage: RunUsage | None = None,
        latency_ms: float | None = None,
        cost_usd: float = 0.0,
        note: str = "",
    ) -> AgentTraceSpan:
        """Append an `AgentTraceSpan` from optional `RunUsage` telemetry."""
        span = AgentTraceSpan(
            agent=agent.strip() or "unknown",
            round_index=max(0, round_index),
            operation=operation.strip() or "invoke_agent",
            task_id=task_id.strip(),
            prompt_id=prompt_id.strip(),
            prompt_version=prompt_version.strip(),
            model_provider=model_provider.strip(),
            model_name=model_name.strip(),
            attempt=max(0, attempt),
            status=status.strip() or "ok",
            latency_ms=(
                usage.latency_ms
                if usage is not None
                else max(0.0, float(latency_ms or 0.0))
            ),
            input_tokens=usage.input_tokens if usage is not None else 0,
            output_tokens=usage.output_tokens if usage is not None else 0,
            total_tokens=usage.total_tokens if usage is not None else 0,
            cost_usd=max(0.0, float(cost_usd)),
            note=note,
        )
        self._spans.append(span)
        return span

    def record_verdict(self, verdict: VerificationVerdict) -> None:
        """Record a `VerificationVerdict` emitted by completion verification."""
        self._verdicts.append(verdict)

    def record_halt(self, reason: str) -> None:
        """Record an early halt reason from `RunControlBus` or budget/governor."""
        self._halt_reason = reason.strip()

    def summary(self) -> dict[str, Any]:
        """Return a JSON-safe summary dictionary of spans, tokens, cost, and verdicts."""
        total_tokens = sum(span.total_tokens for span in self._spans)
        total_cost_usd = round(sum(span.cost_usd for span in self._spans), 6)
        elapsed_ms = round(max(0.0, (time.monotonic() - self._started_at) * 1000.0), 2)
        return {
            "run_id": self._run_id,
            "profile": self._profile_name,
            "span_count": len(self._spans),
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost_usd,
            "elapsed_ms": elapsed_ms,
            "halted": bool(self._halt_reason),
            "halt_reason": self._halt_reason,
            "spans": [
                {
                    "agent": span.agent,
                    "operation": span.operation,
                    "round_index": span.round_index,
                    "task_id": span.task_id,
                    "prompt_id": span.prompt_id,
                    "prompt_version": span.prompt_version,
                    "model_provider": span.model_provider,
                    "model_name": span.model_name,
                    "attempt": span.attempt,
                    "status": span.status,
                    "latency_ms": span.latency_ms,
                    "input_tokens": span.input_tokens,
                    "output_tokens": span.output_tokens,
                    "total_tokens": span.total_tokens,
                    "cost_usd": span.cost_usd,
                    "note": span.note,
                }
                for span in self._spans
            ],
            "verdicts": [
                {
                    "approved": verdict.approved,
                    "should_replan": verdict.should_replan,
                    "failure_codes": list(verdict.failure_codes),
                }
                for verdict in self._verdicts
            ],
        }


__all__ = ["AgentTraceSpan", "RunTraceRecorder"]
