"""Unit tests for the repeat-tool guard, ToolHook pipeline, and AgentResult telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from ai.agent_runtime.workflow.events import NullToolEvents
from ai.agent_runtime.workflow.execute import run_tool_batch
from ai.agent_runtime.workflow.gate import build_confirmation_payload, run_policy_gate
from ai.agent_runtime.workflow.guard import CALL_SIG_KEY, call_signature, check_repeat
from ai.api.kernel.streaming.translator import SseTranslator
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.hooks import HookContext, HookPatch, RepeatToolGuardConfig


class _DummyArgs(BaseModel):
    query: str
    limit: int = 5


@dataclass
class _DummyResult:
    tool: str
    status: str = "ok"
    data: Any = None
    error: str | None = None
    citations: tuple[Any, ...] = ()


@dataclass
class _DummySpec:
    name: str
    risk_tier: str = "read"
    idempotent: bool = True
    args_schema: type[BaseModel] = _DummyArgs

    def format_confirmation(self, args: dict[str, Any]) -> str:
        return f"Confirm {self.name}({args})"


def test_guard_config_rejects_invalid_thresholds() -> None:
    with pytest.raises(ValidationError):
        RepeatToolGuardConfig(thresholds=())
    with pytest.raises(ValidationError):
        RepeatToolGuardConfig(thresholds=(1, 3))
    with pytest.raises(ValidationError):
        RepeatToolGuardConfig(thresholds=(2, 2))
    with pytest.raises(ValidationError):
        RepeatToolGuardConfig(thresholds=(4, 2))


def test_call_signature_ignores_dict_key_order() -> None:
    s1 = call_signature("search", {"a": 1, "b": {"x": 2, "y": 3}})
    s2 = call_signature("search", {"b": {"y": 3, "x": 2}, "a": 1})
    assert s1 == s2


def test_repeat_guard_thresholds_and_excluded_tools() -> None:
    cfg = RepeatToolGuardConfig(thresholds=(2, 4), exclude=frozenset({"todo_write"}))
    sig = call_signature("search", {"query": "rag"})

    assert (
        check_repeat(tool="search", args={"query": "rag"}, prior_observations=[], config=cfg)
        is None
    )

    prior = [
        {"tool": "search", "status": "ok", CALL_SIG_KEY: sig},
        {
            "tool": "todo_write",
            "status": "ok",
            CALL_SIG_KEY: call_signature("todo_write", {"x": 1}),
        },
    ]
    msg2 = check_repeat(tool="search", args={"query": "rag"}, prior_observations=prior, config=cfg)
    assert msg2 is not None
    assert "2 times consecutively" in msg2

    broken = [*prior, {"tool": "other", "status": "ok", CALL_SIG_KEY: call_signature("other", {})}]
    assert (
        check_repeat(tool="search", args={"query": "rag"}, prior_observations=broken, config=cfg)
        is None
    )


def test_policy_gate_counts_repeated_denied_calls() -> None:
    spec = _DummySpec(name="delete_item", risk_tier="destructive")
    res1 = run_policy_gate(
        pending=[{"tool": "delete_item", "args": {"query": "x"}}],
        observations=[],
        get_spec=lambda n: spec if n == "delete_item" else None,
        policy="readonly",
        step=1,
        id_prefix="t",
        build_confirmation=lambda s, iid, a: build_confirmation_payload(
            interrupt_id=iid, spec=s, validated_args=a
        ),
    )
    assert "advisory" not in res1["observations"][-1]

    res2 = run_policy_gate(
        pending=[{"tool": "delete_item", "args": {"query": "x"}}],
        observations=res1["observations"],
        get_spec=lambda n: spec if n == "delete_item" else None,
        policy="readonly",
        step=2,
        id_prefix="t",
        build_confirmation=lambda s, iid, a: build_confirmation_payload(
            interrupt_id=iid, spec=s, validated_args=a
        ),
    )
    assert "advisory" in res2["observations"][-1]
    assert "2 times consecutively" in res2["observations"][-1]["advisory"]


@pytest.mark.asyncio
async def test_run_tool_batch_applies_hooks_and_repeat_guard() -> None:
    spec = _DummySpec(name="search")
    hook_seen: list[str] = []

    async def custom_hook(ctx: HookContext) -> HookPatch | None:
        hook_seen.append(ctx.tool)
        return None

    async def invoke(s: Any, args: BaseModel) -> _DummyResult:
        return _DummyResult(tool=s.name, status="ok", data={"q": args.model_dump()["query"]})

    outcome = await run_tool_batch(
        approved=[
            {"tool": "search", "args": {"query": "hello", "limit": 5}},
            {"tool": "search", "args": {"limit": 5, "query": "hello"}},
        ],
        get_spec=lambda n: spec if n == "search" else None,
        invoke=invoke,
        failure=lambda t, m: _DummyResult(tool=t, status="error", error=m),
        gateway_error=RuntimeError,
        events=NullToolEvents(),
        config={},
        timeout_seconds=5.0,
        observations=[],
        citations=[],
        hooks=(custom_hook,),
    )
    assert hook_seen == ["search", "search"]
    assert len(outcome.observations) == 2
    assert "advisory" in outcome.observations[1]
    assert outcome.observations[1]["data"] == {"q": "hello"}


@pytest.mark.asyncio
async def test_run_tool_batch_isolates_invalid_args_from_valid_calls() -> None:
    spec = _DummySpec(name="search")
    invoked: list[str] = []

    async def invoke(s: Any, args: BaseModel) -> _DummyResult:
        invoked.append(args.query)
        return _DummyResult(tool=s.name, status="ok", data={"q": args.query})

    outcome = await run_tool_batch(
        approved=[
            {"tool": "search", "args": {"limit": 5}},
            {"tool": "search", "args": {"query": "valid"}},
        ],
        get_spec=lambda n: spec if n == "search" else None,
        invoke=invoke,
        failure=lambda t, m: _DummyResult(tool=t, status="error", error=m),
        gateway_error=RuntimeError,
        events=NullToolEvents(),
        config={},
        timeout_seconds=5.0,
        observations=[],
        citations=[],
    )

    assert invoked == ["valid"]
    assert len(outcome.observations) == 2
    assert outcome.observations[0]["status"] == "error"
    assert "ValidationError" in outcome.observations[0]["error"]
    assert outcome.observations[1]["status"] == "ok"


def test_sse_translator_emits_agent_finished_stop_fields() -> None:
    translator = SseTranslator(specialist_names=frozenset({"editor"}))
    out = AgentResult(
        agent="editor",
        status="error",
        stop_reason="timed_out",
        error_source="upstream_llm",
        error="TimeoutError: specialist exceeded 60s",
    )
    frames = translator.translate(
        {
            "event": "on_chain_end",
            "name": "editor",
            "metadata": {"langgraph_node": "editor"},
            "data": {"output": {"agent_outputs": [out]}},
        }
    )
    assert len(frames) == 1
    assert '"stop_reason": "timed_out"' in frames[0]
    assert '"error_source": "upstream_llm"' in frames[0]


def test_sse_translator_sanitizes_secrets_and_urls_in_error_frames() -> None:
    translator = SseTranslator(specialist_names=frozenset({"editor"}))
    out = AgentResult(
        agent="editor",
        status="error",
        stop_reason="error",
        error_source="backend_api",
        error="Failed https://internal.svc/api with Bearer secret_tok_123 at /app/src/main.py",
    )
    agent_pairs = translator.translate_pairs(
        {
            "event": "on_chain_end",
            "name": "editor",
            "metadata": {"langgraph_node": "editor"},
            "data": {"output": {"agent_outputs": [out]}},
        }
    )
    assert len(agent_pairs) == 1
    agent_err = agent_pairs[0][1]["error"]
    assert "internal.svc" not in agent_err
    assert "secret_tok_123" not in agent_err
    assert "/app/src/main.py" not in agent_err
    assert "[redacted-url]" in agent_err
    assert "[redacted]" in agent_err
    assert "[redacted-path]" in agent_err

    tool_pairs = translator.translate_pairs(
        {
            "event": "on_custom_event",
            "name": "tool.completed",
            "data": {
                "tool": "read_file",
                "agent": "editor",
                "status": "error",
                "error": "Key sk-live-secret999 failed at http://10.0.0.5:8000/v1",
            },
        }
    )
    assert len(tool_pairs) == 1
    tool_err = tool_pairs[0][1]["error"]
    assert "sk-live-secret999" not in tool_err
    assert "10.0.0.5" not in tool_err
    assert "[redacted]" in tool_err
    assert "[redacted-url]" in tool_err
