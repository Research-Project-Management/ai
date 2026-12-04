"""Routing policy enforcing attached-source reading before downstream writes."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Final

from ai.orchestrator.contracts import (
    AgentName,
    AgentRegistry,
    AgentTaskAssignment,
    RoutingDecision,
)
from ai.orchestrator.policies.contracts import PolicyContext
from ai.shared.contracts.sources import AttachedSource, parse_attached_sources

_DOWNSTREAM_ACTION_AGENTS = frozenset({AgentName.PROJECT, AgentName.EDITOR})
_READ_PREREQ_AGENTS = frozenset({AgentName.RAG, AgentName.LIBRARY})
_PURE_EDITOR_LOCAL_FIX_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:compile\s*errors?|syntax\s*errors?|undefined\s*control\s*sequence|missing\s*\$"
    r"|unbalanced|overfull|underfull|lint(?:\s+errors?)?|typo|spelling|grammar"
    r"|\\usepackage|preamble|brace|bracket|delimiter)\b"
    r"|lỗi\s*(?:biên\s*dịch|compile|cú\s*pháp|latex|chính\s*tả)"
    r"|thiếu\s*(?:ngoặc|gói|\$)|dấu\s*ngoặc)",
    re.IGNORECASE,
)
_SOURCE_REFERENCE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:attached|pdf|papers?|sources?|documents?|articles?|uploads?|library)\b"
    r"|đính\s*kèm|tài\s*liệu|bài\s*báo|nguồn)",
    re.IGNORECASE,
)
_COMPILE_FIX_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:fix|resolve|error)\b|sửa",
    re.IGNORECASE,
)


def _select_source_prereq_agent(
    attached: Sequence[AttachedSource],
    registry: AgentRegistry,
) -> str | None:
    needs_fulltext = any(bool(src.effective_source_id) for src in attached)
    has_library_item = any(bool(src.item_id) for src in attached)
    if needs_fulltext and AgentName.RAG in registry.names:
        return AgentName.RAG
    if has_library_item and AgentName.LIBRARY in registry.names:
        return AgentName.LIBRARY
    if needs_fulltext and AgentName.LIBRARY in registry.names:
        return AgentName.LIBRARY
    return None


def _is_pure_editor_local_turn(query: str, request_context: Mapping[str, Any] | None) -> bool:
    if _SOURCE_REFERENCE_RE.search(query):
        return False
    if _PURE_EDITOR_LOCAL_FIX_RE.search(query):
        return True
    has_compile_errors = isinstance(request_context, Mapping) and bool(
        request_context.get("compile_errors")
    )
    return bool(has_compile_errors and _COMPILE_FIX_RE.search(query))


class AttachedSourcePolicy:
    """Forces round-1 source reading (`rag_agent`/`library_agent`) before downstream writes."""

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision:
        if ctx.prior_outputs or (ctx.intent_hint or "").strip():
            return decision
        attached = parse_attached_sources((ctx.request_context or {}).get("attached_sources"))
        if not attached:
            return decision

        target_agents = {t.agent for t in decision.targets}
        if target_agents & _READ_PREREQ_AGENTS:
            return decision

        is_downstream_only = (
            decision.mode == "delegate"
            and bool(target_agents)
            and target_agents.issubset(_DOWNSTREAM_ACTION_AGENTS)
        )
        if not is_downstream_only:
            return decision

        if target_agents == {AgentName.EDITOR} and _is_pure_editor_local_turn(
            ctx.query or "", ctx.request_context
        ):
            return decision

        prereq = _select_source_prereq_agent(attached, ctx.registry)
        if prereq is None:
            return decision

        if prereq == AgentName.RAG:
            titles = ", ".join(
                s.title or s.effective_source_id or "attached source" for s in attached[:5]
            )
            instruction = (
                f"Read and extract key sections, findings, and actionable details from the "
                f"attached source(s) ({titles}) for the user's request: {ctx.query}"
            )
        else:
            refs = ", ".join(
                f"{s.title or 'paper'} (item_id={s.item_id})" if s.item_id else (s.title or "paper")
                for s in attached[:5]
            )
            instruction = (
                f"Inspect the attached library item(s) via get_item ({refs}) to retrieve "
                f"metadata, abstract, and notes for the user's request: {ctx.query}"
            )

        downstream = ", ".join(t.agent for t in decision.targets)
        plan_summary = decision.plan_summary or f"1) {prereq} -> 2) {downstream}"
        return RoutingDecision(
            mode="delegate",
            targets=(AgentTaskAssignment(agent=prereq, instruction=instruction),),
            needs_followup=True,
            plan_summary=plan_summary,
            reasoning=f"enforced attached-source prerequisite ({prereq})",
        )
