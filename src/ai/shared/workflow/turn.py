"""Turn inputs shared by every specialist: the active request text and a short conversation tail."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from ai.shared.llm.output import extract_text

_TAIL_CHARS = 2400


def latest_query(state: Mapping[str, Any]) -> str:
    """Return the supervisor's delegated instruction, else the latest user message text."""
    instruction = str(state.get("active_instruction") or "").strip()
    if instruction:
        return instruction
    for msg in reversed(state.get("messages") or ()):
        if isinstance(msg, HumanMessage):
            return extract_text(msg.content).strip()
    return ""


def recent_tail(
    messages: Sequence[BaseMessage],
    *,
    limit: int = 4,
    exclude_query: str = "",
) -> list[str]:
    """Render the last `limit` messages as `role: text` lines, truncated for prompt budgets."""
    candidates = list(messages)
    clean_exclude = exclude_query.strip()
    if (
        clean_exclude
        and candidates
        and isinstance(candidates[-1], HumanMessage)
        and extract_text(candidates[-1].content).strip() == clean_exclude
    ):
        candidates = candidates[:-1]

    lines: list[str] = []
    for msg in candidates[-limit:]:
        role = (
            "user"
            if isinstance(msg, HumanMessage)
            else "assistant"
            if isinstance(msg, AIMessage)
            else "system"
        )
        text = extract_text(msg.content).strip()
        if text:
            if len(text) > _TAIL_CHARS:
                text = f"{text[:_TAIL_CHARS]}[...truncated]"
            lines.append(f"{role}: {text}")
    return lines


def build_turn_tail(
    state: Mapping[str, Any],
    *,
    limit: int = 4,
    exclude_query: str = "",
) -> list[str]:
    """Build specialist conversation tail combining session summary, recent turns, and peer hints."""
    lines: list[str] = []
    summary = state.get("session_summary")
    summary_text = getattr(summary, "text", None)
    if isinstance(summary_text, str) and summary_text.strip():
        snippet = summary_text.strip()
        if len(snippet) > _TAIL_CHARS:
            snippet = f"{snippet[:_TAIL_CHARS]}[...truncated]"
        lines.append(f"session_summary: {snippet}")

    lines.extend(
        recent_tail(
            list(state.get("messages") or ()),
            limit=limit,
            exclude_query=exclude_query,
        )
    )
    return lines


def extract_peer_findings(
    state: Mapping[str, Any],
    *,
    exclude_agent: str,
    include_citations: bool = False,
    max_chars: int = 2500,
) -> list[dict[str, Any]]:
    """Collect successful peer agent results from workflow state for cross-agent grounding."""
    if state.get("peer_findings_enabled") is False:
        return []
    active_task_id = str(state.get("active_task_id") or "").strip()
    outputs = state.get("agent_outputs") or ()
    findings: list[dict[str, Any]] = []
    for out in outputs:
        same_slice = bool(active_task_id and getattr(out, "task_id", "") == active_task_id)
        if out.status != "ok" or same_slice:
            continue
        if out.agent == exclude_agent and not getattr(out, "task_id", ""):
            continue
        snippet = out.content.strip()
        if len(snippet) > max_chars:
            snippet = snippet[:max_chars] + "\n...[truncated]"
        cite_summaries = (
            [
                {
                    "source_id": c.source_id,
                    "title": c.title,
                    "url": c.url,
                    "page": c.page,
                }
                for c in out.citations[:10]
            ]
            if include_citations
            else []
        )
        raw_exported = out.artifacts.get("exported_assets")
        exported_assets = (
            [dict(item) for item in raw_exported[:4] if isinstance(item, Mapping)]
            if isinstance(raw_exported, list | tuple)
            else []
        )
        if snippet or cite_summaries or exported_assets:
            entry: dict[str, Any] = {"agent": out.agent, "content": snippet}
            if out.finding is not None:
                entry["finding"] = out.finding.model_dump(mode="json")
            if out.evidence_set is not None:
                entry["evidence_set"] = out.evidence_set.model_dump(mode="json")
            if out.source_proposals:
                entry["source_proposals"] = [
                    proposal.model_dump(mode="json") for proposal in out.source_proposals[:10]
                ]
            if cite_summaries:
                entry["citations"] = cite_summaries
            if exported_assets:
                entry["exported_assets"] = exported_assets
            findings.append(entry)
    return findings


def dedupe_str_list(raw: object, *, max_items: int) -> list[str]:
    """Extract up to `max_items` non-empty, case-insensitively unique strings from a JSON list."""
    if not isinstance(raw, list) or max_items <= 0:
        return []
    items: list[str] = []
    seen: set[str] = set()
    for entry in raw:
        text = str(entry or "").strip()
        low = text.lower()
        if text and low not in seen:
            seen.add(low)
            items.append(text)
            if len(items) >= max_items:
                break
    return items


__all__ = [
    "build_turn_tail",
    "dedupe_str_list",
    "extract_peer_findings",
    "latest_query",
    "recent_tail",
]
