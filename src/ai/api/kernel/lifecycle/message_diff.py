"""LangChain message conversion and O(M + N) KMP checkpoint message diffing."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from ai.api.kernel.schemas import ChatMessageInput
from ai.shared.llm.output import extract_text


def to_langchain_messages(items: list[ChatMessageInput]) -> list[BaseMessage]:
    """Convert API message DTOs into LangChain BaseMessage instances."""
    converted: list[BaseMessage] = []
    for item in items:
        if item.role == "user":
            converted.append(HumanMessage(content=item.content))
        elif item.role == "assistant":
            converted.append(AIMessage(content=item.content))
        else:
            converted.append(SystemMessage(content=item.content))
    return converted


def _message_role(msg: BaseMessage) -> str:
    if isinstance(msg, HumanMessage):
        return "user"
    if isinstance(msg, AIMessage):
        return "assistant"
    return "system"


def _message_key(msg: BaseMessage) -> tuple[str, str]:
    return (_message_role(msg), extract_text(msg.content).strip())


def _kmp_last_match(
    haystack: Sequence[tuple[str, str]],
    needle: Sequence[tuple[str, str]],
) -> int:
    """Find the rightmost start index of `needle` in `haystack` in O(M + N) via KMP."""
    m = len(needle)
    n = len(haystack)
    if m == 0 or m > n:
        return -1

    lps = [0] * m
    length = 0
    i = 1
    while i < m:
        if needle[i] == needle[length]:
            length += 1
            lps[i] = length
            i += 1
        elif length > 0:
            length = lps[length - 1]
        else:
            lps[i] = 0
            i += 1

    last_match = -1
    j = 0
    for idx, item in enumerate(haystack):
        while j > 0 and item != needle[j]:
            j = lps[j - 1]
        if item == needle[j]:
            j += 1
            if j == m:
                last_match = idx - m + 1
                j = lps[j - 1]
    return last_match


def _is_conversational_message(msg: BaseMessage) -> bool:
    """Exclude internal ToolMessages and tool-only AIMessage calls from history diffing."""
    if isinstance(msg, ToolMessage):
        return False
    if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
        return bool(extract_text(msg.content).strip())
    return True


def select_new_checkpoint_messages(
    incoming: list[BaseMessage],
    existing: Sequence[BaseMessage],
) -> list[BaseMessage]:
    """Return only trailing message(s) not yet persisted in `existing` in O(M + N) time."""
    if not existing or not incoming:
        return incoming

    conv_existing = [m for m in existing if _is_conversational_message(m)]
    if not conv_existing:
        return incoming

    n_existing = len(conv_existing)
    if len(incoming) < n_existing:
        return incoming

    existing_keys = [_message_key(m) for m in conv_existing]
    incoming_keys = [_message_key(m) for m in incoming]

    offset = _kmp_last_match(incoming_keys, existing_keys)
    if offset >= 0:
        return incoming[offset + n_existing :]

    if len(incoming) > n_existing:
        prefix_keys = incoming_keys[:n_existing]
        if all(
            inc_role == ex_role and (ex_role != "user" or inc_text == ex_text)
            for (inc_role, inc_text), (ex_role, ex_text) in zip(
                prefix_keys, existing_keys, strict=True
            )
        ):
            return incoming[n_existing:]

    return incoming


async def resolve_graph_messages(
    graph: CompiledStateGraph,
    run_config: RunnableConfig,
    lc_messages: list[BaseMessage],
    *,
    stateless: bool,
) -> list[BaseMessage]:
    """Diff incoming messages against checkpointed state so only new turns are appended."""
    if stateless or graph.checkpointer is None:
        return lc_messages
    snapshot = await graph.aget_state(run_config)
    values = snapshot.values if isinstance(snapshot.values, dict) else {}
    existing = values.get("messages") or ()
    if not isinstance(existing, Sequence) or isinstance(existing, str | bytes):
        return lc_messages
    return select_new_checkpoint_messages(lc_messages, existing)
