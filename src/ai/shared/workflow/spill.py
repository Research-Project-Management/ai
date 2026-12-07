"""Head/tail retention and external spill hook for oversized tool outputs."""

from __future__ import annotations

import json
import logging

from pydantic import BaseModel, ConfigDict, Field, model_validator
from redis.exceptions import RedisError

from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.hooks import HookContext, HookPatch, SpillMeta, SpillStore, ToolHook
from ai.shared.contracts.session import ContextBudget

logger = logging.getLogger(__name__)

PRUNE_MARKER = "\n\n[... middle pruned ({omitted} chars omitted) ...]\n\n"


class SpillConfig(BaseModel):
    """Retention budget for spilling oversized tool results."""

    model_config = ConfigDict(frozen=True)

    threshold_chars: int = Field(default=8_192, ge=512)
    head_chars: int = Field(default=4_096, ge=128)
    tail_chars: int = Field(default=1_024, ge=64)

    @model_validator(mode="after")
    def _validate_budget(self) -> SpillConfig:
        # Reserve space for the notice marker so one-pass retention always shrinks input.
        if self.head_chars + self.tail_chars + 256 >= self.threshold_chars:
            raise ValueError(
                "head_chars + tail_chars + 256 must be strictly less than threshold_chars"
            )
        return self

    @classmethod
    def from_budget(cls, budget: ContextBudget) -> SpillConfig:
        """Build a `SpillConfig` derived from a unified `ContextBudget`."""
        return cls(
            threshold_chars=budget.spill_threshold_chars,
            head_chars=budget.spill_head_chars,
            tail_chars=budget.spill_tail_chars,
        )


def prune_head_tail(
    text: str,
    *,
    threshold_chars: int = 8_192,
    head_chars: int = 4_096,
    tail_chars: int = 1_024,
    spill_id: str | None = None,
) -> tuple[str, int]:
    """Return `(retained_text, omitted_chars)` keeping head and tail slices."""
    total = len(text)
    if total <= threshold_chars:
        return text, 0
    omitted = max(1, total - head_chars - tail_chars)
    if spill_id:
        marker = (
            f"\n\n[... omitted {omitted} of {total} chars; full result stored as "
            f"spill_id={spill_id} ...]\n\n"
        )
    else:
        marker = PRUNE_MARKER.format(omitted=omitted)
    retained = text[:head_chars] + marker + text[-tail_chars:]
    if len(retained) >= total:
        return text, 0
    return retained, omitted


def spill_hook(
    store: SpillStore,
    *,
    config: SpillConfig | None = None,
    space_id: str = "default",
) -> ToolHook:
    """Create a ToolHook that spills oversized `observation['data']` to `store`."""
    cfg = config or SpillConfig()

    async def _hook(ctx: HookContext) -> HookPatch | None:
        if not HarnessProfile.from_config(ctx.config).execution_governor:
            return None
        data = ctx.observation.get("data")
        if data is None:
            return None
        serialized = (
            data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, default=str)
        )
        total_chars = len(serialized)
        if total_chars <= cfg.threshold_chars:
            return None

        resolved_space = str(
            (ctx.config.get("configurable") or {}).get("space_id") or space_id
        )
        try:
            spill_id = await store.save_text(
                space_id=resolved_space,
                tool=ctx.tool,
                text=serialized,
            )
        except (RedisError, OSError, RuntimeError, TimeoutError) as exc:
            logger.warning("SpillStore save_text failed for tool '%s': %s", ctx.tool, exc)
            return None

        retained, omitted = prune_head_tail(
            serialized,
            threshold_chars=cfg.threshold_chars,
            head_chars=cfg.head_chars,
            tail_chars=cfg.tail_chars,
            spill_id=spill_id,
        )
        if omitted <= 0:
            return None

        updated = dict(ctx.observation)
        updated["data"] = retained
        meta = SpillMeta(
            spill_id=spill_id,
            total_chars=total_chars,
            omitted_chars=omitted,
        )
        updated["spilled"] = meta.model_dump()
        return HookPatch(observation=updated, spilled=meta)

    return _hook
