"""Post-execute tool hook contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field, field_validator


class GuardConfig(BaseModel):
    """Thresholds and exclusions for consecutive repeat-tool advisories."""

    model_config = ConfigDict(frozen=True)

    thresholds: tuple[int, ...] = (2, 4)
    exclude: frozenset[str] = frozenset()
    args_preview_chars: int = Field(default=300, ge=40, le=2000)

    @field_validator("thresholds")
    @classmethod
    def _validate_thresholds(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value:
            raise ValueError("GuardConfig.thresholds must not be empty")
        if any(t < 2 for t in value):
            raise ValueError("GuardConfig.thresholds entries must all be >= 2")
        if len(set(value)) != len(value):
            raise ValueError("GuardConfig.thresholds must not contain duplicates")
        if tuple(sorted(value)) != value:
            raise ValueError("GuardConfig.thresholds must be strictly increasing")
        return value


class SpillMeta(BaseModel):
    """Metadata attached when a tool output is spilled to external storage."""

    model_config = ConfigDict(frozen=True)

    spill_id: str = Field(..., min_length=1)
    total_chars: int = Field(..., ge=1)
    omitted_chars: int = Field(..., ge=1)


@dataclass(frozen=True)
class HookContext:
    """Immutable context passed to each ToolHook after a tool call settles."""

    tool: str
    args: Mapping[str, Any]
    result: Any
    observation: dict[str, Any]
    prior_observations: Sequence[Mapping[str, Any]]
    config: RunnableConfig


@dataclass(frozen=True)
class HookPatch:
    """Optional observation update or metadata returned by a ToolHook."""

    observation: dict[str, Any] | None = None
    advisory: str | None = None
    spilled: SpillMeta | None = None


class ToolHook(Protocol):
    """Post-execute hook called after a tool settles."""

    async def __call__(self, ctx: HookContext) -> HookPatch | None: ...
