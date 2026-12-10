"""Shared agent output, citation, specification, and root state contracts."""

import re
from collections.abc import Mapping
from typing import Annotated, Any, Final, Literal

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing_extensions import TypedDict

from ai.shared.contracts.citations import CitationItem
from ai.shared.contracts.harness import BlackboardEntry, HarnessProfile, HarnessTelemetry
from ai.shared.contracts.interaction import PlanState, TodoItem
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.session import SessionSummary

RESERVED_NODE_NAMES: Final[frozenset[str]] = frozenset(
    {
        "turn_init",
        "supervisor",
        "round_gate",
        "direct_respond",
        "direct_tools",
        "synthesizer",
        "output_guard",
    }
)
_AGENT_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]{1,48}$")

RESET_AGENT_OUTPUTS: Final[str] = "__RESET__"
RESET_BLACKBOARD: Final[str] = "__RESET_BLACKBOARD__"
RESET_HARNESS_TELEMETRY: Final[str] = "__RESET_TELEMETRY__"
RESET_RUN_USAGE: Final[str] = "__RESET_USAGE__"

AgentStopReason = Literal[
    "completed",
    "timed_out",
    "cancelled",
    "max_steps",
    "interrupted",
    "error",
]
AgentErrorSource = Literal["upstream_llm", "backend_api", "tool", "internal"]


class AgentOutput(BaseModel):
    """Normalized immutable result produced by a specialist agent node."""

    model_config = ConfigDict(frozen=True)

    agent: str = Field(..., min_length=1)
    task_id: str = ""
    content: str = ""
    status: Literal["ok", "error"] = "ok"
    stop_reason: AgentStopReason = "completed"
    error_source: AgentErrorSource | None = None
    error: str | None = None
    citations: tuple[CitationItem, ...] = ()
    artifacts: dict[str, Any] = Field(default_factory=dict)
    usage: RunUsage = Field(default_factory=RunUsage)
    is_final: bool = False


class AgentSpec(BaseModel):
    """Declarative registration spec for plugging a specialist agent into the root graph."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    name: str
    description: str = Field(..., min_length=1)
    handler: Any
    capabilities: tuple[str, ...] = ()
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    air_gapped: bool = False

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        stripped = value.strip()
        if stripped == "direct" or stripped in RESERVED_NODE_NAMES:
            raise ValueError(f"Agent name '{stripped}' is reserved")
        if not _AGENT_NAME_RE.match(stripped):
            raise ValueError(f"Agent name '{stripped}' must match ^[a-z][a-z0-9_]{{1,48}}$")
        return stripped

    @field_validator("handler")
    @classmethod
    def _validate_handler(cls, value: Any) -> Any:
        if not (callable(value) or hasattr(value, "ainvoke")):
            raise ValueError("Agent handler must be callable or expose .ainvoke()")
        return value


class AgentTaskAssignment(BaseModel):
    """A single delegated task slice targeting a registered specialist agent."""

    model_config = ConfigDict(frozen=True)

    agent: str = Field(..., min_length=1)
    instruction: str = Field(..., min_length=1)
    task_id: str = ""
    source_ids: tuple[str, ...] = ()
    target_urls: tuple[str, ...] = ()


class RoutingDecision(BaseModel):
    """Structured routing decision emitted by a RoutePlanner."""

    model_config = ConfigDict(frozen=True)

    mode: Literal["direct", "delegate", "synthesize"] = "direct"
    response_tier: Literal["fast", "standard"] = "standard"
    targets: tuple[AgentTaskAssignment, ...] = ()
    needs_followup: bool = False
    planned_stages: tuple[tuple[str, ...], ...] = ()
    plan_summary: str = ""
    reasoning: str = ""


def reduce_agent_outputs(
    existing: list[AgentOutput] | None,
    update: list[AgentOutput] | str,
) -> list[AgentOutput]:
    """Accumulate parallel/multi-round specialist outputs within a turn, or reset between turns."""
    if update == RESET_AGENT_OUTPUTS:
        return []
    if isinstance(update, list):
        return [*(existing or []), *update]
    return list(existing or [])


def _coerce_blackboard_entry(item: BlackboardEntry | Mapping[str, Any]) -> BlackboardEntry:
    return item if isinstance(item, BlackboardEntry) else BlackboardEntry.model_validate(item)


def reduce_blackboard(
    existing: list[BlackboardEntry | Mapping[str, Any]] | None,
    update: list[BlackboardEntry | Mapping[str, Any]] | str,
) -> list[BlackboardEntry]:
    """Accumulate typed Blackboard entries across parallel/multi-round steps, or reset per turn."""
    if update == RESET_BLACKBOARD:
        return []
    coerced_existing = [_coerce_blackboard_entry(item) for item in (existing or [])]
    if isinstance(update, list):
        by_id: dict[str, BlackboardEntry] = {entry.entry_id: entry for entry in coerced_existing}
        ordered: list[BlackboardEntry] = list(coerced_existing)
        for raw_entry in update:
            entry = _coerce_blackboard_entry(raw_entry)
            if entry.entry_id not in by_id:
                by_id[entry.entry_id] = entry
                ordered.append(entry)
        return ordered
    return coerced_existing


def reduce_run_usage(
    existing: RunUsage | None,
    update: RunUsage | str,
) -> RunUsage:
    """Accumulate token counts within a turn, or reset between turns."""
    if update == RESET_RUN_USAGE:
        return RunUsage()
    if isinstance(update, RunUsage):
        base = existing or RunUsage()
        return base.merge(update)
    return existing or RunUsage()


def _coerce_harness_telemetry(
    item: HarnessTelemetry | Mapping[str, Any] | None,
) -> HarnessTelemetry:
    if isinstance(item, HarnessTelemetry):
        return item
    if isinstance(item, Mapping):
        return HarnessTelemetry.model_validate(item)
    return HarnessTelemetry()


def reduce_harness_telemetry(
    existing: HarnessTelemetry | Mapping[str, Any] | None,
    update: HarnessTelemetry | Mapping[str, Any] | str | None,
) -> HarnessTelemetry:
    """Accumulate white-box Harness telemetry counters within a turn, or reset between turns."""
    if update == RESET_HARNESS_TELEMETRY:
        return HarnessTelemetry()
    base = _coerce_harness_telemetry(existing)
    if isinstance(update, (HarnessTelemetry, Mapping)):
        return base.merge(_coerce_harness_telemetry(update))
    return base


class RootState(TypedDict, total=False):
    """Shared state for the root orchestration graph."""

    messages: Annotated[list[BaseMessage], add_messages]
    session_summary: SessionSummary | None
    todos: list[TodoItem]
    plan_state: PlanState | None
    intent_hint: str | None
    model_id: str | None
    context: dict[str, Any]
    round_count: int
    plan_summary: str
    remaining_stages: list[list[str]]
    executed_rounds: list[str]
    routing_decision: RoutingDecision | None
    delegation_plan: dict[str, Any] | None
    route: str
    active_agent: str
    active_task_id: str
    active_instruction: str
    active_source_ids: tuple[str, ...]
    active_target_urls: tuple[str, ...]
    supervisor_delegated: bool
    harness_profile: HarnessProfile
    harness_telemetry: Annotated[HarnessTelemetry, reduce_harness_telemetry]
    peer_findings_enabled: bool
    blackboard: Annotated[list[BlackboardEntry], reduce_blackboard]
    entity_ledger: list[dict[str, Any]]
    verification_feedback: str
    verification_retries: int
    agent_outputs: Annotated[list[AgentOutput], reduce_agent_outputs]
    citations: list[CitationItem]
    artifacts: dict[str, Any]
    usage: Annotated[RunUsage, reduce_run_usage]
    final_response: str
    direct_tool_round: int
    direct_tool_messages: list[BaseMessage]


__all__ = [
    "RESERVED_NODE_NAMES",
    "RESET_AGENT_OUTPUTS",
    "RESET_BLACKBOARD",
    "RESET_HARNESS_TELEMETRY",
    "RESET_RUN_USAGE",
    "AgentErrorSource",
    "AgentOutput",
    "AgentSpec",
    "AgentStopReason",
    "AgentTaskAssignment",
    "RootState",
    "RoutingDecision",
    "reduce_agent_outputs",
    "reduce_blackboard",
    "reduce_harness_telemetry",
    "reduce_run_usage",
]
