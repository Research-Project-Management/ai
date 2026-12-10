"""Unit tests for deterministic harness run trace recorder."""

from __future__ import annotations

from ai.harness.engine import MultiAgentHarness
from ai.harness.verification.trace import RunTraceRecorder
from ai.shared.contracts.harness import VerificationVerdict
from ai.shared.contracts.run_control import RunUsage


def test_run_trace_recorder_captures_spans_verdicts_and_halt() -> None:
    recorder = RunTraceRecorder(run_id="run-42", profile_name="full")

    s1 = recorder.record_span(
        agent="rag_agent",
        round_index=1,
        usage=RunUsage(input_tokens=100, output_tokens=50, total_tokens=150, latency_ms=120.5),
        cost_usd=0.002,
    )
    s2 = recorder.record_span(
        agent="editor_agent",
        round_index=2,
        status="error",
        usage=RunUsage(input_tokens=200, output_tokens=20, total_tokens=220, latency_ms=80.0),
        cost_usd=0.003,
        note="timeout",
    )
    assert len(recorder.spans) == 2
    assert s1.agent == "rag_agent"
    assert s2.status == "error"

    verdict = VerificationVerdict(approved=False, should_replan=True, failure_codes=("incomplete_todos",))
    recorder.record_verdict(verdict)
    recorder.record_halt("budget_exceeded")

    summary = recorder.summary()
    assert summary["run_id"] == "run-42"
    assert summary["profile"] == "full"
    assert summary["span_count"] == 2
    assert summary["total_tokens"] == 370
    assert summary["total_cost_usd"] == 0.005
    assert summary["halted"] is True
    assert summary["halt_reason"] == "budget_exceeded"
    assert summary["verdicts"] == [
        {"approved": False, "should_replan": True, "failure_codes": ["incomplete_todos"]}
    ]


def test_harness_create_run_trace_uses_resolved_profile() -> None:
    harness = MultiAgentHarness()
    trace = harness.create_run_trace(
        run_id="run-99",
        config={"configurable": {"harness_profile": "without_airgap"}},
    )
    assert trace.run_id == "run-99"
    assert trace.profile_name == "without_airgap"
