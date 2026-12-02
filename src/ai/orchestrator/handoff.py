"""Typed multi-round specialist handoff builder (mitigates MAST FM-2.4 Information Withholding)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.orchestrator.contracts import AgentOutput

_ID_KEYS = frozenset(
    {
        "id",
        "item_id",
        "page_id",
        "work_item_id",
        "project_id",
        "document_id",
        "source_id",
        "file_id",
        "collection_id",
    }
)


def _collect_ids(value: Any, out: list[str], seen: set[str], *, limit: int = 24) -> None:
    if len(out) >= limit:
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            if len(out) >= limit:
                return
            if k in _ID_KEYS and isinstance(v, str):
                clean = v.strip()
                if clean and clean not in seen:
                    seen.add(clean)
                    out.append(f"{k}={clean}")
            elif isinstance(v, Mapping | list | tuple):
                _collect_ids(v, out, seen, limit=limit)
    elif isinstance(value, list | tuple):
        for item in value:
            if len(out) >= limit:
                return
            _collect_ids(item, out, seen, limit=limit)


def build_structured_handoff(
    prior_outputs: Sequence[AgentOutput],
    *,
    max_chars: int = 1500,
) -> str:
    """Build a compact structured handoff block from prior-round specialist outputs in O(N)."""
    if not prior_outputs:
        return ""

    sections: list[str] = ["[Prior Round Handoff]"]
    ids: list[str] = []
    seen_ids: set[str] = set()
    escalated: list[str] = []
    ok_outputs: list[AgentOutput] = []

    for out in prior_outputs:
        raw_q = out.artifacts.get("unresolved_questions")
        added = False
        if isinstance(raw_q, list | tuple):
            for item in raw_q:
                text = str(item or "").strip()
                if text:
                    escalated.append(f"[{out.agent}] {text}")
                    added = True
        if not added and out.artifacts.get("abstained"):
            missing = str(out.artifacts.get("missing_info") or "").strip()
            if missing:
                escalated.append(f"[{out.agent}] {missing}")

        if out.status == "error":
            continue
        for cite in out.citations:
            sid = cite.source_id.strip()
            if sid and sid not in seen_ids:
                seen_ids.add(sid)
                ids.append(f"source_id={sid}")
        _collect_ids(out.artifacts, ids, seen_ids)
        if out.content.strip():
            ok_outputs.append(out)

    if ids:
        sections.append("Verified IDs: " + ", ".join(ids[:16]))
    if escalated:
        sections.append(
            "Unresolved Questions (ask user via ask_user_question): " + "; ".join(escalated[:4])
        )

    budget = max(300, max_chars - sum(len(s) for s in sections) - 40)
    per_agent_cap = max(250, budget // max(1, len(ok_outputs)))
    for out in ok_outputs:
        body = out.content.strip()
        if len(body) > per_agent_cap:
            body = body[:per_agent_cap].rstrip() + "…"
        sections.append(f"- [{out.agent}]: {body}")

    if len(sections) == 1:
        return ""
    return "\n".join(sections)
