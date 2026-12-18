"""Specialist-agent registration contract."""

import re
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

RESERVED_NODE_NAMES: Final[frozenset[str]] = frozenset(
    {
        "initializer",
        "selector",
        "planner",
        "termination",
        "direct_executor",
        "direct_tool_executor",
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
    handler: Any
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
    def _validate_handler(cls, value: Any) -> Any:
        if not (callable(value) or hasattr(value, "ainvoke")):
            raise ValueError("Agent handler must be callable or expose .ainvoke()")
        return value


__all__ = ["RESERVED_NODE_NAMES", "AgentDefinition"]
