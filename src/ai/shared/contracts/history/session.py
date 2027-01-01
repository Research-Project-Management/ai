"""Conversation summary, history budget, and compaction contracts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.shared.contracts.run_control import RunUsage


class CheckpointSummary(BaseModel):
    """Transport-neutral descriptor of one persisted conversation checkpoint."""

    model_config = ConfigDict(frozen=True)

    checkpoint_id: str
    parent_checkpoint_id: str | None = None
    created_at: str | None = None
    step: int | None = None
    message_count: int = 0
    route: str | None = None
    preview: str = ""


class SummaryEntity(BaseModel):
    """Stable entity reference preserved across compacted conversation turns."""

    model_config = ConfigDict(frozen=True)

    kind: str = Field(..., min_length=1, max_length=64)
    identifier: str = Field(..., min_length=1, max_length=256)
    label: str = Field(default="", max_length=256)


class SessionSummary(BaseModel):
    """Structured conversation memory persisted beside full message history."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(..., min_length=1)
    goals: tuple[str, ...] = ()
    decisions: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    completed_actions: tuple[str, ...] = ()
    pending_actions: tuple[str, ...] = ()
    open_questions: tuple[str, ...] = ()
    source_refs: tuple[str, ...] = ()
    entities: tuple[SummaryEntity, ...] = ()
    compacted_count: int = Field(..., ge=1)
    version: int = Field(default=1, ge=1)


CompactionReason = Literal["threshold", "overflow", "post_turn"]


class CompactionResult(BaseModel):
    """One auditable history-compaction outcome."""

    model_config = ConfigDict(frozen=True)

    summary: SessionSummary | None = None
    usage: RunUsage = Field(default_factory=RunUsage)
    reason: CompactionReason
    compacted: bool = False


class CompactionConfig(BaseModel):
    """Thresholds controlling rolling conversation summaries."""

    model_config = ConfigDict(frozen=True)

    trigger_messages: int = Field(default=14, ge=4)
    trigger_chars: int = Field(default=20_000, ge=1_000)
    trigger_tokens: int = Field(default=6_000, ge=250)
    keep_recent_messages: int = Field(default=6, ge=2)
    max_summary_chars: int = Field(default=3_000, ge=400, le=12_000)

    @model_validator(mode="after")
    def _validate_window(self) -> CompactionConfig:
        if self.keep_recent_messages >= self.trigger_messages:
            raise ValueError("keep_recent_messages must be strictly less than trigger_messages")
        return self


def estimate_tokens(text: str) -> int:
    """Fast model-agnostic token estimate."""
    if not text:
        return 0
    return max(1, (len(text) * 2 + 6) // 7)


class ContextBudget(BaseModel):
    """Single history/spill/compaction budget derived from model context window."""

    model_config = ConfigDict(frozen=True)

    context_window_tokens: int = Field(default=128_000, ge=8_000, le=2_000_000)
    max_history_messages: int = Field(default=14, ge=4, le=40)
    max_history_chars: int = Field(default=28_000, ge=4_000, le=120_000)
    max_history_tokens: int = Field(default=8_000, ge=500, le=64_000)
    spill_threshold_chars: int = Field(default=8_192, ge=1_024, le=32_768)
    spill_head_chars: int = Field(default=4_096, ge=256, le=16_384)
    spill_tail_chars: int = Field(default=1_024, ge=128, le=8_192)
    compaction: CompactionConfig = Field(default_factory=CompactionConfig)

    @classmethod
    def for_context_window(cls, context_window_tokens: int) -> ContextBudget:
        window = max(8_000, min(context_window_tokens, 2_000_000))
        if window <= 32_000:
            return cls(
                context_window_tokens=window,
                max_history_messages=10,
                max_history_chars=16_000,
                max_history_tokens=4_500,
                spill_threshold_chars=6_144,
                spill_head_chars=3_072,
                spill_tail_chars=768,
                compaction=CompactionConfig(
                    trigger_messages=10,
                    trigger_chars=12_000,
                    trigger_tokens=3_500,
                    keep_recent_messages=4,
                    max_summary_chars=2_000,
                ),
            )
        if window >= 200_000:
            return cls(
                context_window_tokens=window,
                max_history_messages=20,
                max_history_chars=48_000,
                max_history_tokens=14_000,
                spill_threshold_chars=12_288,
                spill_head_chars=6_144,
                spill_tail_chars=1_536,
                compaction=CompactionConfig(
                    trigger_messages=18,
                    trigger_chars=36_000,
                    trigger_tokens=11_000,
                    keep_recent_messages=8,
                    max_summary_chars=4_000,
                ),
            )
        return cls(
            context_window_tokens=window,
            max_history_messages=14,
            max_history_chars=28_000,
            max_history_tokens=8_000,
            spill_threshold_chars=8_192,
            spill_head_chars=4_096,
            spill_tail_chars=1_024,
            compaction=CompactionConfig(
                trigger_messages=14,
                trigger_chars=20_000,
                trigger_tokens=6_000,
                keep_recent_messages=6,
                max_summary_chars=3_000,
            ),
        )


class ContextCompactor(Protocol):
    """Strategy contract for bounded, usage-accounted compaction."""

    async def compact(
        self,
        messages: Sequence[BaseMessage],
        *,
        existing: SessionSummary | None,
        config: RunnableConfig,
        budget: ContextBudget | None = None,
        force: bool = False,
        reason: CompactionReason = "threshold",
    ) -> CompactionResult: ...


__all__ = [
    "CompactionConfig",
    "CheckpointSummary",
    "CompactionReason",
    "CompactionResult",
    "ContextBudget",
    "ContextCompactor",
    "SessionSummary",
    "SummaryEntity",
    "estimate_tokens",
]
