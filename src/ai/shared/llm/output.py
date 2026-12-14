"""LLM output normalization, JSON parsing, and stream-suppression helpers."""

import json
import re
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.constants import TAG_NOSTREAM

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
_REASONING_BLOCK_TYPES = frozenset({"thinking", "reasoning"})
_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"

StreamChannel = Literal["reasoning", "text"]


def extract_text(content: Any) -> str:
    """Flatten a LangChain message `content` into plain answer text, excluding thinking blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        btype = str(content.get("type") or "").strip().lower()
        if btype in _REASONING_BLOCK_TYPES:
            return ""
        text_val = content.get("text")
        return text_val if isinstance(text_val, str) else ""
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = str(block.get("type") or "").strip().lower()
                if btype in _REASONING_BLOCK_TYPES:
                    continue
                if isinstance(block.get("text"), str):
                    parts.append(block["text"])
        return "".join(parts)
    return str(content)


def extract_reasoning(chunk: Any) -> str:
    """Extract structured reasoning/thinking text from a chunk's metadata or content blocks."""
    parts: list[str] = []
    additional = getattr(chunk, "additional_kwargs", None)
    rc_primary = ""
    if isinstance(additional, dict):
        rc = additional.get("reasoning_content")
        if isinstance(rc, str) and rc:
            rc_primary = rc
            parts.append(rc)
        r_alt = additional.get("reasoning")
        if isinstance(r_alt, str) and r_alt and r_alt != rc_primary:
            parts.append(r_alt)

    content = getattr(chunk, "content", None)
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = str(block.get("type") or "").strip().lower()
            if btype not in _REASONING_BLOCK_TYPES:
                continue
            raw_thinking = block.get("thinking")
            raw_text = raw_thinking if isinstance(raw_thinking, str) else block.get("text")
            if isinstance(raw_text, str) and raw_text:
                parts.append(raw_text)

    return "".join(parts)


def _partial_tag_prefix_len(buf: str, tag: str) -> int:
    """Return length of longest non-empty suffix of `buf` that starts `tag` (case-insensitive)."""
    lowered = buf.lower()
    max_check = min(len(lowered), len(tag) - 1)
    for k in range(max_check, 0, -1):
        if lowered.endswith(tag[:k]):
            return k
    return 0


def _append_part(
    events: list[tuple[StreamChannel, str]],
    channel: StreamChannel,
    delta: str,
) -> None:
    if not delta:
        return
    if events and events[-1][0] == channel:
        events[-1] = (channel, events[-1][1] + delta)
    else:
        events.append((channel, delta))


class StreamChannelSplitter:
    """Split a streaming LLM chunk sequence cleanly into `reasoning` and `text` deltas.

    Handles both provider-native reasoning channels (`additional_kwargs["reasoning_content"]`,
    `thinking` / `reasoning` content blocks) and inline `<think>...</think>` tags split across
    arbitrary chunk boundaries.
    """

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed_chunk(self, chunk: Any) -> list[tuple[StreamChannel, str]]:
        """Process one streamed chunk and emit ready `(channel, delta)` pairs."""
        events: list[tuple[StreamChannel, str]] = []
        reasoning_part = extract_reasoning(chunk)
        if reasoning_part:
            _append_part(events, "reasoning", reasoning_part)

        raw_content = chunk if isinstance(chunk, str) else getattr(chunk, "content", None)
        text_part = extract_text(raw_content)
        if not text_part:
            return events

        self._buf += text_part
        while self._buf:
            if not self._in_think:
                idx = self._buf.lower().find(_OPEN_TAG)
                if idx != -1:
                    _append_part(events, "text", self._buf[:idx])
                    self._buf = self._buf[idx + len(_OPEN_TAG) :]
                    self._in_think = True
                    continue
                hold = _partial_tag_prefix_len(self._buf, _OPEN_TAG)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    _append_part(events, "text", self._buf[:emit_len])
                    self._buf = self._buf[emit_len:]
                break

            idx = self._buf.lower().find(_CLOSE_TAG)
            if idx != -1:
                _append_part(events, "reasoning", self._buf[:idx])
                self._buf = self._buf[idx + len(_CLOSE_TAG) :]
                self._in_think = False
                continue
            hold = _partial_tag_prefix_len(self._buf, _CLOSE_TAG)
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                _append_part(events, "reasoning", self._buf[:emit_len])
                self._buf = self._buf[emit_len:]
            break

        return events

    def flush(self) -> list[tuple[StreamChannel, str]]:
        """Flush any held partial-tag suffix at the end of an LLM stream."""
        if not self._buf:
            self._in_think = False
            return []
        channel: StreamChannel = "reasoning" if self._in_think else "text"
        tail = self._buf
        self._buf = ""
        self._in_think = False
        return [(channel, tail)]


def strip_reasoning(text: str) -> str:
    """Remove `<think>...</think>` blocks (and unclosed trailing `<think>...`) from model output."""
    without_closed = _THINK_BLOCK_RE.sub("", text)
    return _UNCLOSED_THINK_RE.sub("", without_closed).strip()


def is_unexpected_tool_call_error(exc: BaseException) -> bool:
    """Return True when an upstream model attempted a native tool call while `tool_choice` was none."""
    lowered = str(exc).lower()
    return (
        "tool choice is none" in lowered
        or "tool_use_failed" in lowered
        or ("called a tool" in lowered and "tool choice" in lowered)
    )


def _extract_embedded_json_dict(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    search_from = 0
    while True:
        brace_idx = text.find("{", search_from)
        if brace_idx == -1:
            return None
        try:
            candidate, _ = decoder.raw_decode(text, brace_idx)
        except json.JSONDecodeError:
            search_from = brace_idx + 1
            continue
        if isinstance(candidate, dict):
            return candidate
        search_from = brace_idx + 1


def parse_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON object from model output, tolerating `<think>` blocks, prose, and code fences.

    Returns `None` when the text does not contain a valid JSON object, so callers own their fallback.
    """
    cleaned = strip_reasoning(raw_text)
    if not cleaned:
        return None

    try:
        direct = json.loads(cleaned)
        return direct if isinstance(direct, dict) else None
    except json.JSONDecodeError:
        # Not plain top-level JSON; fall through to fenced and embedded extraction.
        pass

    for fence in _CODE_FENCE_RE.finditer(cleaned):
        candidate = fence.group(1).strip()
        if not candidate:
            continue
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            # Skip non-JSON Markdown code fences and inspect remaining fences.
            continue
        if isinstance(payload, dict):
            return payload
    return _extract_embedded_json_dict(cleaned)


def with_nostream(config: RunnableConfig) -> RunnableConfig:
    """Return a copy of RunnableConfig tagged to suppress intermediate token streaming."""
    tags = list(config.get("tags") or ())
    if TAG_NOSTREAM not in tags:
        tags.append(TAG_NOSTREAM)
    return {**config, "tags": tags}


def without_nostream(config: RunnableConfig) -> RunnableConfig:
    """Return a copy that permits streaming after an upstream planning step suppressed it."""
    tags = [tag for tag in (config.get("tags") or ()) if tag != TAG_NOSTREAM]
    return {**config, "tags": tags}
