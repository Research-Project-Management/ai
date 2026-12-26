"""Specialist-agent registration contract."""

import inspect
import re
from collections.abc import Awaitable
from typing import Final, Protocol, runtime_checkable

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field, SkipValidation, field_validator

from ai.shared.contracts.workflow.state import WorkflowState


@runtime_checkable
class AsyncAgentCallable(Protocol):
    """Async function contract accepted for specialist implementations."""

    def __call__(
        self, state: WorkflowState, run_config: RunnableConfig, /
    ) -> Awaitable[object]: ...


@runtime_checkable
class AsyncAgentRunnable(Protocol):
    """LangChain-style async runnable contract accepted by the orchestrator."""

    def ainvoke(
        self, input: WorkflowState, *, config: RunnableConfig
    ) -> Awaitable[object]: ...


AgentHandler = AsyncAgentCallable | AsyncAgentRunnable

RESERVED_NODE_NAMES: Final[frozenset[str]] = frozenset(
    {
        "initializer",
        "classifier",
        "supervisor",
        "selector",
        "planner",
        "termination",
        "direct",
        "direct_tools",
        "synthesizer",
        "validator",
    }
)
_AGENT_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]{1,48}$")


class AgentDefinition(BaseModel):
    """Registration contract used by the root graph to invoke a specialist."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    name: str
    description: str = Field(..., min_length=1)
    handler: SkipValidation[AgentHandler]
    capabilities: tuple[str, ...] = ()
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    retry_max_attempts: int = Field(default=2, ge=1, le=5)
    retry_base_delay_seconds: float = Field(default=1.0, ge=0.0, le=60.0)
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
    def _validate_handler(cls, value: object) -> AgentHandler:
        if isinstance(value, AsyncAgentRunnable):
            if inspect.iscoroutinefunction(value.ainvoke):
                return value
        if isinstance(value, AsyncAgentCallable):
            call = value if inspect.isfunction(value) or inspect.ismethod(value) else type(value).__call__
            if inspect.iscoroutinefunction(call):
                return value
        raise ValueError("Agent handler must implement async __call__() or async .ainvoke()")


__all__ = [
    "RESERVED_NODE_NAMES",
    "AgentDefinition",
    "AgentHandler",
    "AsyncAgentCallable",
    "AsyncAgentRunnable",
]
