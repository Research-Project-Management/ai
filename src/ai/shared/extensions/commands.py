"""Slash command parser and registry executed outside LLM conversation history."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_CMD_RE = re.compile(r"^/([a-z][a-z0-9_-]{0,31})(?:\s+(.*))?$", re.DOTALL)


class SlashCommandInfo(BaseModel):
    """Public descriptor exposed to clients for Composer `/` autocomplete."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., min_length=1, max_length=32)
    usage: str = Field(..., min_length=1, max_length=80)
    description: str = Field(..., min_length=1, max_length=200)


@dataclass(frozen=True, slots=True)
class ParsedCommand:
    """Single-pass O(L) parsed slash command from a user message."""

    name: str
    args: str


@dataclass(frozen=True, slots=True)
class CommandDispatch:
    """Structured outcome of executing a slash command before LLM invocation."""

    handled: bool
    reply: str = ""
    context_patch: dict[str, Any] | None = None
    steer_text: str | None = None
    force_compact: bool = False
    remember_kv: tuple[str, str] | None = None


def parse_slash_command(text: str) -> ParsedCommand | None:
    """Parse a leading `/command [args]` in O(L) time; returns None for normal text."""
    stripped = text.strip()
    if not stripped.startswith("/"):
        return None
    match = _CMD_RE.match(stripped)
    if match is None:
        return None
    return ParsedCommand(name=match.group(1), args=(match.group(2) or "").strip())


DEFAULT_COMMANDS: tuple[SlashCommandInfo, ...] = (
    SlashCommandInfo(
        name="plan",
        usage="/plan [on|off|<task>]",
        description="Toggle Plan Mode or start planning a multi-step workspace task.",
    ),
    SlashCommandInfo(
        name="compact",
        usage="/compact",
        description="Compress older conversation turns into a rolling summary immediately.",
    ),
    SlashCommandInfo(
        name="remember",
        usage="/remember key=value",
        description="Save a workspace preference to long-term memory.",
    ),
    SlashCommandInfo(
        name="review",
        usage="/review [focus]",
        description="Switch to Peer Reviewer preset to critique drafts or arguments.",
    ),
    SlashCommandInfo(
        name="cite",
        usage="/cite [query]",
        description="Search library and verify citations before answering.",
    ),
)


class CommandRegistry:
    """O(1) lookup registry mapping slash command names to deterministic dispatch specs."""

    def __init__(self, commands: Sequence[SlashCommandInfo] = DEFAULT_COMMANDS) -> None:
        self._by_name: dict[str, SlashCommandInfo] = {c.name: c for c in commands}

    def list(self) -> tuple[SlashCommandInfo, ...]:
        return tuple(self._by_name.values())

    def get(self, name: str) -> SlashCommandInfo | None:
        return self._by_name.get(name)

    def dispatch(self, text: str) -> CommandDispatch | None:
        """Resolve a user slash command in O(L + 1) without mutating model history."""
        parsed = parse_slash_command(text)
        if parsed is None or parsed.name not in self._by_name:
            return None

        if parsed.name == "plan":
            lower = parsed.args.lower()
            if lower == "off":
                return CommandDispatch(
                    handled=True,
                    reply="Plan Mode disabled.",
                    context_patch={"plan_mode": False},
                )
            steer = parsed.args if lower not in {"", "on"} else None
            return CommandDispatch(
                handled=steer is None,
                reply="Plan Mode enabled." if steer is None else "",
                context_patch={"plan_mode": True},
                steer_text=steer,
            )

        if parsed.name == "compact":
            return CommandDispatch(
                handled=True,
                reply="Session history compacted.",
                force_compact=True,
            )

        if parsed.name == "remember":
            if "=" not in parsed.args:
                return CommandDispatch(
                    handled=True,
                    reply="Usage: /remember key=value (example: /remember citation_style=IEEE)",
                )
            key, val = parsed.args.split("=", 1)
            key_c, val_c = key.strip(), val.strip()
            if not key_c or not val_c:
                return CommandDispatch(
                    handled=True,
                    reply="Both key and value are required: /remember key=value",
                )
            return CommandDispatch(
                handled=True,
                reply=f"Saved workspace preference `{key_c}`.",
                remember_kv=(key_c, val_c),
            )

        if parsed.name == "review":
            steer = parsed.args or "Review the current draft for rigor, clarity, and gaps."
            return CommandDispatch(
                handled=False,
                context_patch={"preset_id": "reviewer"},
                steer_text=steer,
            )

        if parsed.name == "cite":
            steer = parsed.args or "Verify citations and find supporting references in the library."
            return CommandDispatch(
                handled=False,
                context_patch={"preset_id": "researcher"},
                steer_text=steer,
            )

        return None
