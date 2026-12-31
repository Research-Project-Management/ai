"""Translator converting LangGraph v2 events into typed SSE frames."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from langgraph.constants import TAG_NOSTREAM

from ai.agent_runtime.workflow.events import (
    PATCH_PREVIEW,
    TODO_UPDATED,
    TOOL_COMPLETED,
    TOOL_STARTED,
)
from ai.orchestrator.governance.grounding import ABSTENTION_MESSAGE
from ai.shared.contracts.agents.registry import AgentName
from ai.shared.contracts.errors import sanitize_error_message
from ai.shared.contracts.harness import HarnessTelemetry
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import reduce_harness_telemetry
from ai.shared.llm.output import StreamChannelSplitter, strip_reasoning

LIVE_STREAM_NODES = frozenset(
    {
        "direct",
        "synthesizer",
        "compose_answer",
        "synthesize",
        "synthesize_answer",
        "synthesize_response",
    }
)


type JsonPrimitive = str | int | float | bool | None
type JsonValue = JsonPrimitive | list[JsonValue] | dict[str, JsonValue]
type JsonDict = dict[str, JsonValue]


def format_sse(event: str, data: Mapping[str, Any]) -> str:
    """Format one typed SSE frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def to_json_safe(value: object) -> JsonValue:
    """Recursively convert Pydantic models and containers into JSON-safe primitives."""
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return to_json_safe(model_dump(mode="json"))
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_json_safe(item) for item in value]
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return str(value)


def serialize_artifacts(raw_artifacts: object) -> JsonDict:
    if not isinstance(raw_artifacts, dict) or not raw_artifacts:
        return {}
    return {str(k): to_json_safe(v) for k, v in raw_artifacts.items()}


def serialize_citations(raw_citations: object) -> list[dict[str, Any]]:
    if not isinstance(raw_citations, Sequence) or isinstance(raw_citations, str | bytes):
        return []
    result: list[dict[str, Any]] = []
    for item in raw_citations:
        model_dump = getattr(item, "model_dump", None)
        if callable(model_dump):
            dumped = model_dump()
            if isinstance(dumped, dict):
                result.append(dumped)
        elif isinstance(item, dict):
            result.append(item)
    return result


class SseTranslator:
    """Stateful translator mapping LangGraph v2 events to gateway SSE frames."""

    def __init__(
        self,
        *,
        specialist_names: frozenset[str],
        grounding_required: bool = False,
        evidence_scope: str | None = None,
    ) -> None:
        self._specialists = specialist_names
        self._grounding_required = grounding_required
        self._evidence_scope = evidence_scope
        self._splitter = StreamChannelSplitter()
        self.usage = RunUsage()
        self.observed_telemetry = HarnessTelemetry()
        self.observed_route = "direct"
        self.observed_citations: list[dict[str, Any]] = []
        self.observed_artifacts: dict[str, Any] = {}
        self.text_emitted = False
        self._text_chunks: list[str] = []
        self._deferred_text_chunks: list[str] = []
        self._block_index = -1
        self._open_block_type: str | None = None
        self._open_block_chunks: list[str] = []
        self._handlers: dict[
            str, Callable[[Mapping[str, Any]], list[tuple[str, dict[str, Any]]]]
        ] = {
            "on_chain_start": self._on_chain_start,
            "on_chain_end": self._on_chain_end,
            "on_tool_start": self._on_tool_start,
            "on_tool_end": self._on_tool_end,
            "on_custom_event": self._on_custom_event,
            "on_chat_model_stream": self._on_chat_stream,
            "on_chat_model_end": self._on_chat_end,
        }
        self._custom_handlers: dict[
            str, Callable[[dict[str, Any]], list[tuple[str, dict[str, Any]]]]
        ] = {
            TOOL_STARTED: self._on_custom_tool_started,
            TOOL_COMPLETED: self._on_custom_tool_completed,
            TODO_UPDATED: self._on_custom_todo_updated,
            PATCH_PREVIEW: self._on_custom_patch_preview,
        }

    def translate_pairs(self, event: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        """Translate a single LangGraph event into zero or more `(event_type, data)` pairs."""
        handler = self._handlers.get(str(event.get("event") or ""))
        if handler is None:
            return []
        return handler(event)

    def translate(self, event: Mapping[str, Any]) -> list[str]:
        """Translate a single LangGraph event into zero or more SSE frames."""
        return [format_sse(ev_type, data) for ev_type, data in self.translate_pairs(event)]

    def close_open_block(self) -> list[tuple[str, dict[str, Any]]]:
        """Close the currently open text or reasoning block if one is active."""
        if self._open_block_type is None:
            return []
        block_type = self._open_block_type
        text = "".join(self._open_block_chunks)
        self._open_block_type = None
        self._open_block_chunks = []
        return [
            (
                "block.end",
                {"index": self._block_index, "block_type": block_type, "text": text},
            )
        ]

    def _on_chain_start(self, event: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        name = str(event.get("name") or "")
        node_name = str((event.get("metadata") or {}).get("langgraph_node") or "")
        if (name in self._specialists or name == "supervisor") and node_name == name:
            return [*self.close_open_block(), ("agent.started", {"agent": name})]
        return []

    def _on_chain_end(self, event: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        name = str(event.get("name") or "")
        node_name = str((event.get("metadata") or {}).get("langgraph_node") or "")
        output = (event.get("data") or {}).get("output")
        if node_name == name and isinstance(output, dict) and "harness_telemetry" in output:
            self.observed_telemetry = reduce_harness_telemetry(
                self.observed_telemetry,
                output["harness_telemetry"],
            )

        if name == "supervisor" and isinstance(output, dict):
            route = output.get("route")
            if isinstance(route, str) and route:
                self.observed_route = route
            decision = output.get("routing_decision")
            if isinstance(decision, RouteDecision):
                return [
                    *self.close_open_block(),
                    (
                        "agent.routed",
                        {
                            "mode": decision.mode,
                            "targets": [t.agent for t in decision.targets],
                            "needs_followup": decision.needs_followup,
                            "reasoning": decision.reasoning,
                        },
                    ),
                ]
            return []

        if name in self._specialists and node_name == name:
            finished_payload: dict[str, Any] = {
                "agent": name,
                "status": "ok",
                "stop_reason": "completed",
            }
            if isinstance(output, dict):
                outputs = output.get("agent_outputs")
                if isinstance(outputs, list) and outputs:
                    last_out = outputs[-1]
                    if hasattr(last_out, "status"):
                        finished_payload["status"] = str(last_out.status)
                    if hasattr(last_out, "stop_reason"):
                        finished_payload["stop_reason"] = str(last_out.stop_reason)
                    if getattr(last_out, "error_source", None):
                        finished_payload["error_source"] = str(last_out.error_source)
                    if getattr(last_out, "error_detail", None):
                        finished_payload["error_code"] = last_out.error_detail.code
                        finished_payload["error_retryable"] = last_out.error_detail.retryable
                        finished_payload["error_remediation"] = last_out.error_detail.remediation
                    if getattr(last_out, "error", None):
                        finished_payload["error"] = sanitize_error_message(str(last_out.error))
            return [*self.close_open_block(), ("agent.finished", finished_payload)]

        if name == "validator" and node_name == "validator" and isinstance(output, dict):
            if output.get("citations"):
                self.observed_citations = serialize_citations(output.get("citations"))
            if output.get("artifacts"):
                self.observed_artifacts = serialize_artifacts(output.get("artifacts"))
            final_text = output.get("final_response", "")
            if self._grounding_required:
                expected = "web_search_agent" if self._evidence_scope == "web" else "rag_agent"
                if self.observed_route != expected or not self.observed_citations:
                    final_text = ABSTENTION_MESSAGE
                elif not final_text and self._deferred_text_chunks:
                    final_text = "".join(self._deferred_text_chunks)
            if not self.text_emitted and isinstance(final_text, str) and final_text:
                cleaned = strip_reasoning(final_text)
                if cleaned:
                    return [
                        *self._emit_channel_deltas([("text", cleaned)]),
                        *self.close_open_block(),
                    ]
            return self.close_open_block()
        return []

    def _on_tool_start(self, event: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        name = str(event.get("name") or "")
        node_name = str((event.get("metadata") or {}).get("langgraph_node") or "")
        return [*self.close_open_block(), ("tool.called", {"tool": name, "agent": node_name})]

    def _on_tool_end(self, event: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        name = str(event.get("name") or "")
        node_name = str((event.get("metadata") or {}).get("langgraph_node") or "")
        return [("tool.completed", {"tool": name, "agent": node_name})]

    def _on_custom_event(self, event: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        name = str(event.get("name") or "")
        raw_data = event.get("data")
        if not isinstance(raw_data, dict):
            return []
        handler = self._custom_handlers.get(name)
        if handler is None:
            return []
        return handler(dict(raw_data))

    def _on_custom_tool_started(self, data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        raw_input = data.get("input")
        payload: dict[str, Any] = {
            "tool": str(data.get("tool") or ""),
            "agent": str(data.get("agent") or ""),
        }
        call_id = data.get("call_id")
        if isinstance(call_id, str) and call_id.strip():
            payload["call_id"] = call_id.strip()
        if isinstance(raw_input, dict) and raw_input:
            payload["input"] = to_json_safe(raw_input)
        return [*self.close_open_block(), ("tool.called", payload)]

    def _on_custom_tool_completed(self, data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        err_val = data.get("error")
        done_payload: dict[str, Any] = {
            "tool": str(data.get("tool") or ""),
            "agent": str(data.get("agent") or ""),
            "status": str(data.get("status") or "ok"),
        }
        call_id = data.get("call_id")
        if isinstance(call_id, str) and call_id.strip():
            done_payload["call_id"] = call_id.strip()
        if isinstance(err_val, str) and err_val.strip():
            done_payload["error"] = sanitize_error_message(err_val)
        spilled_val = data.get("spilled")
        if isinstance(spilled_val, dict) and spilled_val:
            done_payload["spilled"] = to_json_safe(spilled_val)
        advisory_val = data.get("advisory")
        if isinstance(advisory_val, str) and advisory_val.strip():
            done_payload["advisory"] = advisory_val.strip()[:300]
        return [("tool.completed", done_payload)]

    def _on_custom_todo_updated(self, data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        raw_todos = data.get("todos")
        if isinstance(raw_todos, list):
            return [(TODO_UPDATED, {"todos": to_json_safe(raw_todos)})]
        return []

    def _on_custom_patch_preview(self, data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        patch_payload = data.get("patch")
        if not patch_payload:
            return []
        return [
            *self.close_open_block(),
            (
                PATCH_PREVIEW,
                {
                    "patch": to_json_safe(patch_payload),
                    "total_patches": int(data.get("total_patches") or 1),
                    "agent": str(data.get("agent") or AgentName.EDITOR),
                },
            ),
        ]

    @property
    def observed_text(self) -> str:
        """Accumulated assistant text streamed so far in this run."""
        return "".join(self._text_chunks)

    def _emit_channel_deltas(
        self, items: Sequence[tuple[str, str]]
    ) -> list[tuple[str, dict[str, Any]]]:
        frames: list[tuple[str, dict[str, Any]]] = []
        for channel, delta in items:
            if not delta:
                continue
            block_type = "reasoning" if channel == "reasoning" else "text"
            if self._open_block_type != block_type:
                frames.extend(self.close_open_block())
                self._block_index += 1
                self._open_block_type = block_type
                self._open_block_chunks = []
                frames.append(
                    ("block.start", {"index": self._block_index, "block_type": block_type})
                )
            self._open_block_chunks.append(delta)
            if block_type == "reasoning":
                frames.append(("reasoning.delta", {"index": self._block_index, "delta": delta}))
            else:
                self.text_emitted = True
                self._text_chunks.append(delta)
                frames.append(("text.delta", {"index": self._block_index, "delta": delta}))
        return frames

    def _on_chat_stream(self, event: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        tags = event.get("tags") or ()
        node_name = str((event.get("metadata") or {}).get("langgraph_node") or "")
        if TAG_NOSTREAM in tags or node_name not in LIVE_STREAM_NODES:
            return []
        chunk = (event.get("data") or {}).get("chunk")
        items = self._splitter.feed_chunk(chunk)
        if not self._grounding_required:
            return self._emit_channel_deltas(items)
        frames: list[tuple[str, dict[str, Any]]] = []
        for channel, delta in items:
            if channel == "text":
                self._deferred_text_chunks.append(delta)
            else:
                frames.extend(self._emit_channel_deltas([(channel, delta)]))
        return frames

    def _on_chat_end(self, event: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        tags = event.get("tags") or ()
        node_name = str((event.get("metadata") or {}).get("langgraph_node") or "")
        frames: list[tuple[str, dict[str, Any]]] = []
        if TAG_NOSTREAM not in tags and node_name in LIVE_STREAM_NODES:
            frames.extend(self._emit_channel_deltas(self._splitter.flush()))
            frames.extend(self.close_open_block())
        output_msg = (event.get("data") or {}).get("output")
        self.usage = self.usage.merge(RunUsage.from_message(output_msg))
        return frames


__all__ = [
    "LIVE_STREAM_NODES",
    "SseTranslator",
    "format_sse",
    "serialize_artifacts",
    "serialize_citations",
    "to_json_safe",
]
