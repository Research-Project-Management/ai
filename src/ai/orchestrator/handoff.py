"""Typed multi-round specialist handoff builder (mitigates MAST FM-2.4 Information Withholding)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.orchestrator.contracts import AgentOutput
from ai.shared.workflow.spill import prune_head_tail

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
_MAX_ESCALATED_ITEM_CHARS = 220
_MAX_ESCALATED_ITEMS = 4
_MAX_PROVENANCE_ROWS = 12


def _clip_inline(text: str, limit: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    if limit >= 160:
        head = max(64, int((limit - 64) * 0.7))
        tail = max(32, limit - 64 - head)
        retained, omitted = prune_head_tail(
            clean,
            threshold_chars=limit,
            head_chars=head,
            tail_chars=tail,
        )
        if omitted > 0 and len(retained) <= limit:
            return retained
    return clean[: max(1, limit - 1)].rstrip() + "…"


def _bound_block(text: str, limit: int) -> str:
    clean = text.strip()
    if len(clean) <= limit:
        return clean
    if limit >= 200:
        head = max(80, int((limit - 72) * 0.7))
        tail = max(40, limit - 72 - head)
        retained, omitted = prune_head_tail(
            clean,
            threshold_chars=limit,
            head_chars=head,
            tail_chars=tail,
        )
        if omitted > 0 and len(retained) <= limit:
            return retained
    return clean[: max(1, limit - 1)].rstrip() + "…"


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
    max_chars: int = 3000,
    include_prose: bool = True,
) -> str:
    """Build a bounded structured handoff block from prior-round specialist outputs."""
    if not prior_outputs or max_chars <= 0:
        return ""

    sections: list[str] = ["[Prior Round Handoff]"]
    ids: list[str] = []
    seen_ids: set[str] = set()
    provenance_rows: list[str] = []
    escalated: list[str] = []
    ok_outputs: list[AgentOutput] = []

    for out in prior_outputs:
        raw_q = out.artifacts.get("unresolved_questions")
        added = False
        if isinstance(raw_q, list | tuple):
            for item in raw_q:
                text = _clip_inline(str(item or "").strip(), _MAX_ESCALATED_ITEM_CHARS)
                if text and len(escalated) < _MAX_ESCALATED_ITEMS:
                    escalated.append(f"[{out.agent}] {text}")
                    added = True
        if not added and out.artifacts.get("abstained") and len(escalated) < _MAX_ESCALATED_ITEMS:
            missing = _clip_inline(
                str(out.artifacts.get("missing_info") or "").strip(),
                _MAX_ESCALATED_ITEM_CHARS,
            )
            if missing:
                escalated.append(f"[{out.agent}] {missing}")

        if out.status == "error":
            continue
        for cite in out.citations:
            sid = cite.source_id.strip()
            if sid and sid not in seen_ids:
                seen_ids.add(sid)
                ids.append(f"source_id={sid}")
                if len(provenance_rows) < _MAX_PROVENANCE_ROWS:
                    meta_parts = [f"source_id={sid}", f"agent={out.agent}"]
                    if cite.title.strip():
                        meta_parts.append(f"title={_clip_inline(cite.title, 60)}")
                    if cite.page is not None:
                        meta_parts.append(f"page={cite.page}")
                    provenance_rows.append(" | ".join(meta_parts))

        before_art_len = len(ids)
        _collect_ids(out.artifacts, ids, seen_ids)
        for kv in ids[before_art_len:]:
            if len(provenance_rows) < _MAX_PROVENANCE_ROWS:
                provenance_rows.append(f"{kv} | agent={out.agent}")

        if out.content.strip():
            ok_outputs.append(out)

    if provenance_rows:
        sections.append("[Verified Entities]\n" + "\n".join(f"- {row}" for row in provenance_rows))
    elif ids:
        sections.append("Verified IDs: " + ", ".join(ids[:16]))

    if escalated:
        sections.append(
            "Unresolved Questions (ask user via ask_user_question): "
            + "; ".join(escalated[:_MAX_ESCALATED_ITEMS])
        )

    if include_prose and ok_outputs:
        used_chars = sum(len(s) + 1 for s in sections)
        remaining = max_chars - used_chars - 24
        if remaining >= 80:
            per_agent_cap = max(80, remaining // len(ok_outputs))
            for out in ok_outputs:
                prefix = f"- [{out.agent}]: "
                body_cap = max(40, per_agent_cap - len(prefix))
                body = _bound_block(out.content, body_cap)
                sections.append(f"{prefix}{body}")

    if len(sections) == 1:
        return ""

    rendered = "\n".join(sections)
    if len(rendered) > max_chars:
        rendered = _bound_block(rendered, max_chars)
    return rendered
