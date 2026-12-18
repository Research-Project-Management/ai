"""Advisory guard for consecutive identical tool calls."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from ai.shared.contracts.hooks import (
    HookContext,
    HookPatch,
    RepeatToolGuardConfig,
    ToolHook,
)

CALL_SIG_KEY = "_call_sig"


def canonical_args(args: Mapping[str, Any]) -> str:
    """Serialize tool arguments deterministically regardless of key order."""
    return json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)


def call_signature(tool: str, args: Mapping[str, Any]) -> str:
    """Return a deterministic key for a (tool, args) call."""
    return f"{tool}:{canonical_args(args)}"


def count_repeats(
    *,
    tool: str,
    signature: str,
    prior_observations: Sequence[Mapping[str, Any]],
    exclude: frozenset[str] = frozenset(),
) -> int:
    """Count consecutive trailing calls matching `signature` (including the current call)."""
    if tool in exclude:
        return 0
    count = 1
    for obs in reversed(prior_observations):
        obs_tool = str(obs.get("tool") or "")
        if obs_tool in exclude:
            continue
        obs_sig = obs.get(CALL_SIG_KEY)
        if not isinstance(obs_sig, str):
            raw_args = obs.get("args")
            if isinstance(raw_args, Mapping) and obs_tool:
                obs_sig = call_signature(obs_tool, raw_args)
            else:
                break
        if obs_sig == signature:
            count += 1
        else:
            break
    return count


def repeat_advisory(
    *,
    tool: str,
    args: Mapping[str, Any],
    repeat_count: int,
    config: RepeatToolGuardConfig,
) -> str | None:
    """Build an advisory message when `repeat_count` hits a configured threshold."""
    if repeat_count not in config.thresholds:
        return None
    if repeat_count == config.thresholds[0]:
        return (
            f"Advisory: `{tool}` was called {repeat_count} times consecutively with identical "
            "arguments. Inspect the previous result and adjust your approach or finish."
        )
    preview = canonical_args(args)
    if len(preview) > config.args_preview_chars:
        preview = preview[: config.args_preview_chars - 1] + "…"
    return (
        f"Advisory: `{tool}` has been repeated {repeat_count} times consecutively with identical "
        f"arguments ({preview}). Do not repeat the same call; change parameters, use another "
        "tool, or synthesize with the evidence already gathered."
    )


def check_repeat(
    *,
    tool: str,
    args: Mapping[str, Any],
    prior_observations: Sequence[Mapping[str, Any]],
    config: RepeatToolGuardConfig | None = None,
) -> str | None:
    """Check consecutive repeat count and return an advisory if a threshold is reached."""
    cfg = config or RepeatToolGuardConfig()
    if tool in cfg.exclude:
        return None
    sig = call_signature(tool, args)
    repeats = count_repeats(
        tool=tool,
        signature=sig,
        prior_observations=prior_observations,
        exclude=cfg.exclude,
    )
    return repeat_advisory(tool=tool, args=args, repeat_count=repeats, config=cfg)


def repeat_guard_hook(config: RepeatToolGuardConfig | None = None) -> ToolHook:
    """Create a ToolHook that attaches an advisory on repeated identical calls."""
    cfg = config or RepeatToolGuardConfig()

    async def _hook(ctx: HookContext) -> HookPatch | None:
        advisory = check_repeat(
            tool=ctx.tool,
            args=ctx.args,
            prior_observations=ctx.prior_observations,
            config=cfg,
        )
        if advisory is None:
            return None
        updated = dict(ctx.observation)
        updated["advisory"] = advisory
        return HookPatch(observation=updated, advisory=advisory)

    return _hook
