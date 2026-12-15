"""Unit tests for deterministic harness run trace recorder."""

from __future__ import annotations

from ai.api.kernel.streaming.sse import _record_graph_span
from ai.harness.engine import MultiAgentHarness
from ai.harness.verification.trace import RunTraceRecorder
from ai.shared.contracts.harness import VerificationVerdict
from ai.shared.contracts.run_control import RunUsage


def test_run_trace_recorder_captures_spans_verdicts_and_halt() -> None:
    recorder = RunTraceRecorder(run_id="run-42", profile_name="full")

    s1 = recorder.record_span(
        agent="rag_agent",
        round_index=1,
        operation="invoke_agent",
        task_id="rag-task-1",
        prompt_id="agent.rag.grounded_answer",
        prompt_version="1",
        model_provider="openai",
        model_name="test-model",
        attempt=1,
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
    assert s1.prompt_id == "agent.rag.grounded_answer"
    assert s1.attempt == 1
    assert s2.status == "error"

    verdict = VerificationVerdict(
        approved=False, should_replan=True, failure_codes=("incomplete_todos",)
    )
    recorder.record_verdict(verdict)
    recorder.record_halt("budget_exceeded")

    summary = recorder.summary()
    assert summary["run_id"] == "run-42"
    assert summary["profile"] == "full"
    assert summary["span_count"] == 2
    assert summary["total_tokens"] == 370
    assert summary["total_cost_usd"] == 0.005
    assert summary["spans"][0]["prompt_version"] == "1"
    assert summary["spans"][0]["model_name"] == "test-model"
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


def test_graph_events_record_control_plane_spans_without_payloads() -> None:
    recorder = RunTraceRecorder(run_id="run-graph")
    starts: dict[str, tuple[str, str, float, str, str]] = {}
    _record_graph_span(
        recorder,
        {"event": "on_chain_start", "name": "classifier", "run_id": "node-1"},
        starts,
    )
    _record_graph_span(
        recorder,
        {
            "event": "on_chain_end",
            "name": "classifier",
            "run_id": "node-1",
            "data": {"output": "secret"},
        },
        starts,
    )

    assert len(recorder.spans) == 1
    assert recorder.spans[0].operation == "classify"
    assert recorder.spans[0].agent == "classifier"
    assert "secret" not in str(recorder.summary())


def test_model_event_span_preserves_prompt_and_model_identity() -> None:
    recorder = RunTraceRecorder(run_id="run-model")
    starts: dict[str, tuple[str, str, float, str, str]] = {}
    _record_graph_span(
        recorder,
        {
            "event": "on_chat_model_start",
            "name": "control-model",
            "run_id": "model-1",
            "data": {
                "input": [
                    {"additional_kwargs": {"prompt_id": "orchestrator.supervisor", "version": "1"}}
                ]
            },
        },
        starts,
    )
    _record_graph_span(
        recorder,
        {
            "event": "on_chat_model_end",
            "name": "control-model",
            "run_id": "model-1",
            "metadata": {"ls_provider": "test", "ls_model_name": "control-v1"},
        },
        starts,
    )

    span = recorder.spans[0]
    assert span.operation == "model_call"
    assert span.prompt_id == "orchestrator.supervisor"
    assert span.prompt_version == "1"
    assert span.model_provider == "test"
    assert span.model_name == "control-v1"
