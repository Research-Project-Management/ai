"""Canonical normalization of specialist handler results."""

from __future__ import annotations

from typing import Any

from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.output import extract_text, strip_reasoning


def _normalize_citations(raw_citations: Any) -> tuple[CitationItem, ...]:
    if not raw_citations:
        return ()
    return tuple(
        item if isinstance(item, CitationItem) else CitationItem.model_validate(item)
        for item in raw_citations
        if isinstance(item, (CitationItem, dict))
    )


def normalize_agent_output(agent_name: str, raw: Any) -> AgentResult:
    """Coerce a specialist handler value into the canonical result contract."""
    if isinstance(raw, AgentResult):
        cleaned = strip_reasoning(raw.content)
        return raw if cleaned == raw.content else raw.model_copy(update={"content": cleaned})
    if isinstance(raw, str):
        return AgentResult(agent=agent_name, content=strip_reasoning(raw))
    if isinstance(raw, dict):
        content = raw.get("final_response") or raw.get("content")
        if content is None:
            messages = raw.get("messages")
            if isinstance(messages, list) and messages:
                last = messages[-1]
                content = (
                    last.get("content", "")
                    if isinstance(last, dict)
                    else getattr(last, "content", "")
                )
            else:
                content = ""
        if not isinstance(content, str):
            content = extract_text(content)
        status = "error" if raw.get("status") == "error" else "ok"
        raw_stop = raw.get("stop_reason")
        stop_reason = (
            raw_stop
            if raw_stop
            in {"completed", "timed_out", "cancelled", "max_steps", "interrupted", "error"}
            else ("error" if status == "error" else "completed")
        )
        raw_source = raw.get("error_source")
        error_source = (
            raw_source
            if raw_source in {"upstream_llm", "backend_api", "tool", "internal"}
            else None
        )
        usage = raw.get("usage")
        return AgentResult(
            agent=agent_name,
            task_id=str(raw.get("task_id") or ""),
            content=strip_reasoning(content),
            status=status,
            stop_reason=stop_reason,
            error_source=error_source,
            error=str(raw["error"]) if raw.get("error") is not None else None,
            citations=_normalize_citations(raw.get("citations")),
            artifacts=dict(raw.get("artifacts") or {}),
            usage=usage if isinstance(usage, RunUsage) else RunUsage(),
            is_final=bool(raw.get("is_final", False)),
        )
    return AgentResult(agent=agent_name, content=str(raw))


__all__ = ["normalize_agent_output"]
