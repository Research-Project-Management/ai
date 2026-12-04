"""Ordered routing policies applied after Supervisor planning."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol

from ai.orchestrator.contracts import (
    AgentName,
    AgentOutput,
    AgentRegistry,
    AgentTaskAssignment,
    RoutingDecision,
)
from ai.shared.contracts.auth import get_delegation_token
from ai.shared.contracts.sources import AttachedSource, parse_attached_sources

_DOWNSTREAM_ACTION_AGENTS = frozenset({AgentName.PROJECT, AgentName.EDITOR})
_READ_PREREQ_AGENTS = frozenset({AgentName.RAG, AgentName.LIBRARY})
_DELEGATION_REQUIRED_AGENTS: Final[frozenset[str]] = frozenset(
    {AgentName.PROJECT, AgentName.LIBRARY}
)
_ACTIVE_EDITOR_MUTATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:apply|insert|replace|rewrite|polish|fix|patch|edit|append|integrate|update|push|commit|github)\b"
    r"|(?<!cách\s)áp\s*dụng|sửa\s*(?:nội\s*dung|vào|bài|đoạn|câu|dòng|lỗi|lại|giúp|đi)|chỉnh\s*sửa"
    r"|chèn\s*vào|thay\s*thế|cập\s*nhật\s*(?:vào|bài|nội\s*dung|tài\s*liệu)"
    r"|viết\s*(?:tiếp|thêm)\s*vào|viết\s*lại"
    r"|xóa\s*(?:đoạn|câu|dòng|phần|nội\s*dung)"
    r"|thêm\s*(?:đoạn|phần|câu|vào|bảng)|rút\s*gọn"
    r"|đưa\s*(?:nội\s*dung|đoạn\s*này|nó\s+vào|vào))",
    re.IGNORECASE,
)
_CONCEPTUAL_QUESTION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:how\s+(?:do|can|to|would|should)\s+(?:i|we|you)|what\s+(?:is|are|does)"
    r"|why\s+(?:is|are|do|does)|explain)\b"
    r"|tại\s*sao|vì\s*sao|là\s*gì|cách\s*áp\s*dụng|giải\s*thích(?:\s+cho|\s+về|\s+ý\s*nghĩa)?)",
    re.IGNORECASE,
)
_EXPLICIT_DOC_EDIT_TARGET_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:in|into|to)\s+(?:the\s+)?(?:document|page|file|paper|section|abstract|\w+\.tex)\b"
    r"|vào\s*(?:bài|file|tài\s*liệu|trang|phần)|trong\s*(?:bài|file|\w+\.tex))",
    re.IGNORECASE,
)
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


@dataclass(frozen=True)
class PolicyContext:
    """Immutable turn inputs inspected by routing invariant policies."""

    query: str
    request_context: Mapping[str, Any] | None
    prior_outputs: Sequence[AgentOutput]
    registry: AgentRegistry
    intent_hint: str | None = None
    has_delegation_token: bool | None = None


class RoutingPolicy(Protocol):
    """Single deterministic invariant policy transforming a parsed RoutingDecision."""

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision: ...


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


def _has_active_editor_context(request_context: Mapping[str, Any] | None) -> bool:
    if not isinstance(request_context, Mapping):
        return False
    return any(
        bool(str(request_context.get(key) or "").strip())
        for key in ("page_id", "active_file_id", "active_file_path", "file_content", "selection")
    )


def _is_pure_editor_local_turn(query: str, request_context: Mapping[str, Any] | None) -> bool:
    if _SOURCE_REFERENCE_RE.search(query):
        return False
    if _PURE_EDITOR_LOCAL_FIX_RE.search(query):
        return True
    has_compile_errors = isinstance(request_context, Mapping) and bool(
        request_context.get("compile_errors")
    )
    return bool(has_compile_errors and _COMPILE_FIX_RE.search(query))


class ActiveEditorEditPolicy:
    """Enforces `editor_agent` when user asks to edit/insert into an active page (round 1 or post-RAG)."""

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision:
        mistaken_web_only = (
            decision.mode == "delegate"
            and bool(decision.targets)
            and all(t.agent == AgentName.WEB_SEARCH for t in decision.targets)
            and not has_external_web_scope(ctx.request_context)
        )
        if (
            (ctx.intent_hint or "").strip() == "direct"
            or (decision.mode not in ("direct", "synthesize") and not mistaken_web_only)
            or AgentName.EDITOR not in ctx.registry.names
            or not _has_active_editor_context(ctx.request_context)
            or any(out.agent == AgentName.EDITOR for out in ctx.prior_outputs)
        ):
            return decision
        query = (ctx.query or "").strip()
        if not query or not _ACTIVE_EDITOR_MUTATION_RE.search(query):
            return decision
        if _CONCEPTUAL_QUESTION_RE.search(query) and not _EXPLICIT_DOC_EDIT_TARGET_RE.search(query):
            return decision
        return RoutingDecision(
            mode="delegate",
            targets=(AgentTaskAssignment(agent=AgentName.EDITOR, instruction=query),),
            needs_followup=False,
            reasoning="enforced editor_agent for active-editor edit/apply intent",
        )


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


class DelegationTokenPolicy:
    """Drops backend-auth-gated specialists when no user delegation token is active."""

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision:
        has_token = (
            ctx.has_delegation_token
            if ctx.has_delegation_token is not None
            else bool(get_delegation_token())
        )
        if decision.mode != "delegate" or not decision.targets or has_token:
            return decision
        if not any(target.agent in _DELEGATION_REQUIRED_AGENTS for target in decision.targets):
            return decision

        remaining = tuple(
            target for target in decision.targets if target.agent not in _DELEGATION_REQUIRED_AGENTS
        )
        if remaining:
            return decision.model_copy(update={"targets": remaining})
        if AgentName.RAG in ctx.registry.names:
            fallback_instruction = ctx.query or "Answer using space knowledge"
            return decision.model_copy(
                update={
                    "targets": (
                        AgentTaskAssignment(agent=AgentName.RAG, instruction=fallback_instruction),
                    ),
                    "needs_followup": False,
                }
            )
        return RoutingDecision(
            mode="direct",
            reasoning="delegation token missing for specialist targets",
        )


_SELF_RETRYING_AGENTS = frozenset({AgentName.RAG, AgentName.WEB_SEARCH})


class NoRedundantRetrievalPolicy:
    """Prevents re-dispatching self-retrying retrieval agents that already abstained in a prior round."""

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision:
        if decision.mode != "delegate" or not decision.targets or not ctx.prior_outputs:
            return decision
        abstained_agents = {
            out.agent
            for out in ctx.prior_outputs
            if out.agent in _SELF_RETRYING_AGENTS and bool(out.artifacts.get("abstained"))
        }
        if not abstained_agents:
            return decision
        remaining = tuple(t for t in decision.targets if t.agent not in abstained_agents)
        if len(remaining) == len(decision.targets):
            return decision
        if remaining:
            return decision.model_copy(update={"targets": remaining})
        return RoutingDecision(
            mode="synthesize",
            reasoning="retrieval agent already abstained after internal retries",
        )


def has_external_web_scope(request_context: Mapping[str, Any] | None) -> bool:
    """Return True when the user explicitly enabled web search or external fetch scope."""
    if not isinstance(request_context, Mapping):
        return False
    for key in (
        "allowed_domains",
        "include_domains",
        "target_urls",
        "urls",
        "external_sources",
        "client_sources",
    ):
        val = request_context.get(key)
        if isinstance(val, list | tuple | set) and len(val) > 0:
            return True
    return bool(str(request_context.get("search_mode") or "").strip())


def should_fallback_rag_to_web(
    prior_outputs: Sequence[AgentOutput],
    request_context: Mapping[str, Any] | None,
    registry: AgentRegistry,
) -> bool:
    """Deterministic CRAG predicate: RAG abstained, web search is enabled, and web has not run."""
    if not prior_outputs or AgentName.WEB_SEARCH not in registry.names:
        return False
    if not has_external_web_scope(request_context):
        return False
    rag_abstained = any(
        out.agent == AgentName.RAG and bool(out.artifacts.get("abstained"))
        for out in prior_outputs
    )
    if not rag_abstained:
        return False
    web_already_ran = any(out.agent == AgentName.WEB_SEARCH for out in prior_outputs)
    return not web_already_ran


class ExplicitWebScopePolicy:
    """Upgrades round-1 `direct` fallback to `web_search_agent` when web/scholar scope is enabled."""

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision:
        if (
            ctx.prior_outputs
            or (ctx.intent_hint or "").strip() == "direct"
            or decision.mode != "direct"
            or AgentName.WEB_SEARCH not in ctx.registry.names
            or not has_external_web_scope(ctx.request_context)
        ):
            return decision
        query = (ctx.query or "").strip()
        if not query:
            return decision
        return RoutingDecision(
            mode="delegate",
            targets=(AgentTaskAssignment(agent=AgentName.WEB_SEARCH, instruction=query),),
            needs_followup=False,
            reasoning="enforced web_search_agent because external web/scholar scope is enabled",
        )


class RagAbstainWebFallbackPolicy:
    """CRAG fallback: when RAG abstains and web scope is enabled, route once to `web_search_agent`."""

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision:
        if not should_fallback_rag_to_web(ctx.prior_outputs, ctx.request_context, ctx.registry):
            return decision
        if decision.mode == "delegate" and any(
            t.agent == AgentName.WEB_SEARCH for t in decision.targets
        ):
            return decision
        fallback_instruction = ctx.query or "Search external scholarly and web sources"
        return RoutingDecision(
            mode="delegate",
            targets=(
                AgentTaskAssignment(
                    agent=AgentName.WEB_SEARCH,
                    instruction=fallback_instruction,
                ),
            ),
            needs_followup=False,
            reasoning="CRAG fallback: workspace RAG abstained with external web scope enabled",
        )


class PolicyChain:
    """Ordered pipeline applying deterministic RoutingPolicy rules sequentially."""

    def __init__(self, policies: Sequence[RoutingPolicy] = ()) -> None:
        self._policies = tuple(policies)

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision:
        current = decision
        for policy in self._policies:
            current = policy.apply(current, ctx)
        return current


DEFAULT_POLICIES = PolicyChain(
    (
        ActiveEditorEditPolicy(),
        ExplicitWebScopePolicy(),
        AttachedSourcePolicy(),
        DelegationTokenPolicy(),
        NoRedundantRetrievalPolicy(),
        RagAbstainWebFallbackPolicy(),
    )
)

__all__ = [
    "DEFAULT_POLICIES",
    "ActiveEditorEditPolicy",
    "AttachedSourcePolicy",
    "DelegationTokenPolicy",
    "ExplicitWebScopePolicy",
    "NoRedundantRetrievalPolicy",
    "PolicyChain",
    "PolicyContext",
    "RagAbstainWebFallbackPolicy",
    "RoutingPolicy",
    "has_external_web_scope",
    "should_fallback_rag_to_web",
]
