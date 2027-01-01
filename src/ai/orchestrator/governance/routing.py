"""Deterministic zero-LLM pre-router and Chain-of-Responsibility routing invariant policies."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol

from ai.harness.security.airgap import has_external_web_scope, unauthorized_agents
from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.registry import AgentName, AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.auth import get_delegation_token
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.sources import AttachedSource, parse_attached_sources

_SELF_RETRYING_AGENTS: Final[frozenset[str]] = frozenset({AgentName.RAG, AgentName.WEB_SEARCH})
_DOWNSTREAM_ACTION_AGENTS: Final[frozenset[str]] = frozenset(
    {AgentName.PROJECT, AgentName.EDITOR, AgentName.EXPERIMENT}
)
_READ_PREREQ_AGENTS: Final[frozenset[str]] = frozenset({AgentName.RAG, AgentName.LIBRARY})

_ACTIVE_EDITOR_MUTATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:apply|insert|replace|rewrite|polish|fix|patch|edit|append|integrate|update|push|commit|github)\b"
    r"|(?<!cách\s)áp\s+dụng|\bsửa\b|\bchỉnh\s+sửa\b|\bchèn\b|\bthay\s+thế\b|\bcập\s+nhật\b"
    r"|\bviết\s+(?:tiếp|thêm|lại)\b|\bxóa\b|\bthêm\b|\brút\s+gọn\b|\bđưa\s+.*?\bvào\b)",
    re.IGNORECASE,
)
_CONCEPTUAL_QUESTION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:how\s+(?:do|can|to|would|should)\s+(?:i|we|you)|what\s+(?:is|are|does)"
    r"|why\s+(?:is|are|do|does)|explain)\b"
    r"|\btại\s+sao\b|\bvì\s+sao\b|\blà\s+gì\b|\bcách\s+áp\s+dụng\b|\bgiải\s+thích\b)",
    re.IGNORECASE,
)
_EXPLICIT_DOC_EDIT_TARGET_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:in|into|to)\s+(?:the\s+)?(?:document|page|file|paper|section|abstract|\w+\.tex)\b"
    r"|\b(?:vào|trong)\s+(?:bài|file|tài\s+liệu|trang|phần|\w+\.tex)\b)",
    re.IGNORECASE,
)
_TEX_DIAGNOSTIC_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\\usepackage|\bcompile\s+errors?\b|\bsyntax\s+errors?\b|\blint\s+errors?\b"
    r"|\bmissing\s+\$|\bundefined\s+control\s+sequence\b|\b(?:over|under)full\s+\\[hv]box\b)",
    re.IGNORECASE,
)
_ACTIVE_EDITOR_LATEX_FIX_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\\(?:section|subsection|begin|end|usepackage|textbf|textit|cite|ref|label|documentclass)\b"
    r"|\bbị\s+lỗi\b|\bsửa\s+lỗi\b|\bvá\b|\bfix\b|\bpatch\b|\bcompile\s+error\b)",
    re.IGNORECASE,
)
_SOURCE_READ_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:attached|attachment|document|paper|pdf|file|source|summarize|cite)\b"
    r"|\btài\s+liệu\b|\bđính\s+kèm\b|\bbài\s+báo\b|\btóm\s+tắt\b|\btrích\s+dẫn\b)",
    re.IGNORECASE,
)
_LIBRARY_METADATA_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:library|thư\s+viện)\b", re.IGNORECASE
)
_LIBRARY_FULLTEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:full.?text|toàn\s+văn|đọc\s+(?:file|pdf)|read\s+(?:the\s+)?pdf)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PolicyContext:
    """Immutable turn inputs inspected by deterministic routing policies."""

    query: str
    request_context: Mapping[str, Any] | None
    prior_outputs: Sequence[AgentResult]
    registry: AgentRegistry
    intent_hint: str | None = None
    has_delegation_token: bool | None = None


class RoutingPolicy(Protocol):
    """Single deterministic invariant policy transforming a parsed route decision."""

    def apply(self, decision: RouteDecision, ctx: PolicyContext) -> RouteDecision: ...


class PolicyChain:
    """Ordered pipeline applying deterministic `RoutingPolicy` rules sequentially."""

    def __init__(self, policies: Sequence[RoutingPolicy] = ()) -> None:
        self._policies = tuple(policies)

    def apply(self, decision: RouteDecision, ctx: PolicyContext) -> RouteDecision:
        current = decision
        for policy in self._policies:
            current = policy.apply(current, ctx)
        return current


def _has_active_editor_context(request_context: Mapping[str, Any] | None) -> bool:
    if not isinstance(request_context, Mapping):
        return False
    return any(
        bool(str(request_context.get(key) or "").strip())
        for key in ("page_id", "active_file_id", "active_file_path", "file_content", "selection")
    )


def _has_active_experiments_context(request_context: Mapping[str, Any] | None) -> bool:
    if not isinstance(request_context, Mapping):
        return False
    active_mod = str(request_context.get("active_module") or "").strip().lower()
    if active_mod in {"experiment", "experiments"}:
        return True
    exp_block = request_context.get("experiments")
    return isinstance(exp_block, Mapping) and any(
        bool(exp_block.get(k))
        for k in ("selected_group_id", "active_run_id", "selected_run_ids", "active_view")
    )


def _active_business_agent(request_context: Mapping[str, Any] | None) -> str | None:
    if not isinstance(request_context, Mapping):
        return None
    module = str(request_context.get("active_module") or "").strip().lower()
    return {
        "projects": AgentName.PROJECT,
        "library": AgentName.LIBRARY,
        "writing": AgentName.EDITOR,
    }.get(module)


def should_fallback_rag_to_web(
    prior_outputs: Sequence[AgentResult],
    request_context: Mapping[str, Any] | None,
    registry: AgentRegistry,
) -> bool:
    """Return True when space retrieval abstained/failed CRAG, web scope is active, and web has not run."""
    if not prior_outputs or AgentName.WEB_SEARCH not in registry.names:
        return False
    if not has_external_web_scope(request_context):
        return False
    rag_abstained = any(
        out.agent == AgentName.RAG
        and (
            bool(out.artifacts.get("abstained"))
            or out.artifacts.get("crag_verdict") == "incorrect"
            or bool(out.artifacts.get("escalate_to_web"))
        )
        for out in prior_outputs
    )
    if not rag_abstained:
        return False
    return not any(out.agent == AgentName.WEB_SEARCH for out in prior_outputs)


def pre_route_turn(
    ctx: PolicyContext,
    *,
    scope_enabled: bool = True,
) -> RouteDecision | None:
    """Zero-LLM deterministic pre-router resolving unambiguous turns before calling Supervisor LLM."""
    if ctx.registry.is_empty:
        return RouteDecision(mode="answer", reasoning="no specialists registered")

    hint = (ctx.intent_hint or "").strip()
    if hint in {"experiment", "experiments"}:
        hint = str(AgentName.EXPERIMENT)
    if hint and not ctx.prior_outputs:
        if hint == "answer":
            return RouteDecision(mode="answer", reasoning="explicit answer intent_hint")
        if ctx.registry.get(hint) is not None:
            return RouteDecision(
                mode="agent",
                targets=(
                    AgentTaskAssignment(
                        agent=hint,
                        instruction=ctx.query or f"Execute {hint}",
                    ),
                ),
                reasoning=f"explicit intent_hint={hint}",
            )

    if scope_enabled and should_fallback_rag_to_web(
        ctx.prior_outputs, ctx.request_context, ctx.registry
    ):
        return RouteDecision(
            mode="agent",
            targets=(
                AgentTaskAssignment(
                    agent=AgentName.WEB_SEARCH,
                    instruction=ctx.query or "Search external scholarly and web sources",
                ),
            ),
            needs_followup=False,
            reasoning="deterministic web fallback after space retrieval abstention",
        )

    if (
        not ctx.prior_outputs
        and AgentName.EDITOR in ctx.registry.names
        and _has_active_editor_context(ctx.request_context)
        and not has_external_web_scope(ctx.request_context)
        and not parse_attached_sources((ctx.request_context or {}).get("attached_sources"))
    ):
        query = (ctx.query or "").strip()
        if (
            query
            and _ACTIVE_EDITOR_LATEX_FIX_RE.search(query)
            and not (
                _CONCEPTUAL_QUESTION_RE.search(query)
                and not _EXPLICIT_DOC_EDIT_TARGET_RE.search(query)
            )
        ):
            return RouteDecision(
                mode="agent",
                targets=(AgentTaskAssignment(agent=AgentName.EDITOR, instruction=query),),
                needs_followup=False,
                reasoning="deterministic O(1) pre-route to editor_agent for active-editor LaTeX fix",
            )
    return None


class ActiveEditorEditPolicy:
    """Enforces `editor_agent` when user asks to edit/insert into an active page."""

    def apply(self, decision: RouteDecision, ctx: PolicyContext) -> RouteDecision:
        post_rag_editor_handoff = bool(ctx.prior_outputs) and not decision.targets and any(
            out.agent == AgentName.RAG for out in ctx.prior_outputs
        )
        mistaken_web_only = (
            decision.mode == "agent"
            and bool(decision.targets)
            and all(t.agent == AgentName.WEB_SEARCH for t in decision.targets)
            and not has_external_web_scope(ctx.request_context)
        )
        if (
            (ctx.intent_hint or "").strip() == "answer"
            or (
                decision.mode != "answer"
                and not mistaken_web_only
                and not post_rag_editor_handoff
            )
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
        return RouteDecision(
            mode="agent",
            targets=(AgentTaskAssignment(agent=AgentName.EDITOR, instruction=query),),
            needs_followup=False,
            reasoning="enforced editor_agent for active-editor edit/apply intent",
        )


class ActiveExperimentsContextPolicy:
    """Routes round-1 answer fallback to `experiment_agent` when Experiments UI context is active."""

    def apply(self, decision: RouteDecision, ctx: PolicyContext) -> RouteDecision:
        if (
            ctx.prior_outputs
            or (ctx.intent_hint or "").strip() == "answer"
            or decision.mode != "answer"
            or AgentName.EXPERIMENT not in ctx.registry.names
            or not _has_active_experiments_context(ctx.request_context)
            or has_external_web_scope(ctx.request_context)
            or parse_attached_sources((ctx.request_context or {}).get("attached_sources"))
        ):
            return decision
        query = (ctx.query or "").strip()
        if not query or _CONCEPTUAL_QUESTION_RE.search(query):
            return decision
        return RouteDecision(
            mode="agent",
            targets=(AgentTaskAssignment(agent=AgentName.EXPERIMENT, instruction=query),),
            needs_followup=False,
            reasoning="enforced experiment_agent for active Experiments space context",
        )


class ActiveBusinessContextPolicy:
    """Routes ambiguous companion turns to the business surface owning the turn."""

    def apply(self, decision: RouteDecision, ctx: PolicyContext) -> RouteDecision:
        if (
            ctx.prior_outputs
            or (ctx.intent_hint or "").strip() == "answer"
            or decision.mode != "answer"
            or has_external_web_scope(ctx.request_context)
            or parse_attached_sources((ctx.request_context or {}).get("attached_sources"))
        ):
            return decision
        agent = _active_business_agent(ctx.request_context)
        if agent is None or agent not in ctx.registry.names:
            return decision
        query = (ctx.query or "").strip()
        if not query or _CONCEPTUAL_QUESTION_RE.search(query):
            return decision
        return RouteDecision(
            mode="agent",
            targets=(AgentTaskAssignment(agent=agent, instruction=query),),
            needs_followup=False,
            reasoning=f"enforced {agent} for active business context",
        )


class LibraryMetadataPolicy:
    """Use the Library catalog for explicit item metadata questions."""

    def apply(self, decision: RouteDecision, ctx: PolicyContext) -> RouteDecision:
        query = (ctx.query or "").strip()
        if (
            ctx.prior_outputs
            or (ctx.intent_hint or "").strip() == "answer"
            or AgentName.LIBRARY not in ctx.registry.names
            or has_external_web_scope(ctx.request_context)
            or parse_attached_sources((ctx.request_context or {}).get("attached_sources"))
            or not _LIBRARY_METADATA_RE.search(query)
            or _LIBRARY_FULLTEXT_RE.search(query)
        ):
            return decision
        if decision.mode == "agent" and any(
            target.agent == AgentName.LIBRARY for target in decision.targets
        ):
            return decision
        return RouteDecision(
            mode="agent",
            targets=(AgentTaskAssignment(agent=AgentName.LIBRARY, instruction=query),),
            needs_followup=False,
            reasoning="explicit Library catalog ownership",
        )


class ExplicitWebScopePolicy:
    """Upgrades round-1 answer fallback to `web_search_agent` when web/scholar scope is enabled."""

    def apply(self, decision: RouteDecision, ctx: PolicyContext) -> RouteDecision:
        if (
            ctx.prior_outputs
            or (ctx.intent_hint or "").strip() == "answer"
            or decision.mode != "answer"
            or AgentName.WEB_SEARCH not in ctx.registry.names
            or not has_external_web_scope(ctx.request_context)
        ):
            return decision
        query = (ctx.query or "").strip()
        if not query:
            return decision
        return RouteDecision(
            mode="agent",
            targets=(AgentTaskAssignment(agent=AgentName.WEB_SEARCH, instruction=query),),
            needs_followup=False,
            reasoning="enforced web_search_agent because external web/scholar scope is enabled",
        )


class ExternalSourceBoundaryPolicy:
    """Keep internal-space requests out of external search without web scope."""

    def apply(self, decision: RouteDecision, ctx: PolicyContext) -> RouteDecision:
        if decision.mode != "agent" or has_external_web_scope(ctx.request_context):
            return decision
        internal_targets = tuple(
            target for target in decision.targets if target.agent != AgentName.WEB_SEARCH
        )
        if len(internal_targets) == len(decision.targets):
            return decision
        if internal_targets:
            return decision.model_copy(update={"targets": internal_targets})
        return RouteDecision(mode="answer", reasoning="external search scope was not enabled")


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


def _is_compiler_diagnostic_turn(query: str, request_context: Mapping[str, Any] | None) -> bool:
    has_compile_errors = isinstance(request_context, Mapping) and bool(
        request_context.get("compile_errors")
    )
    if has_compile_errors:
        return True
    return bool(_TEX_DIAGNOSTIC_TOKEN_RE.search(query))


class AttachedSourcePolicy:
    """Forces round-1 source reading (`rag_agent`/`library_agent`) before downstream writes."""

    def apply(self, decision: RouteDecision, ctx: PolicyContext) -> RouteDecision:
        if ctx.prior_outputs or (ctx.intent_hint or "").strip():
            return decision
        attached = parse_attached_sources((ctx.request_context or {}).get("attached_sources"))
        if not attached:
            return decision

        target_agents = {t.agent for t in decision.targets}
        if target_agents & _READ_PREREQ_AGENTS:
            return decision

        prereq = _select_source_prereq_agent(attached, ctx.registry)
        if prereq is None:
            return decision

        if decision.mode == "answer":
            query = (ctx.query or "").strip()
            if not query or not _SOURCE_READ_RE.search(query):
                return decision
            return RouteDecision(
                mode="agent",
                targets=(AgentTaskAssignment(agent=prereq, instruction=query),),
                needs_followup=False,
                reasoning=f"read attached source with {prereq}",
            )

        is_downstream_only = (
            decision.mode == "agent"
            and bool(target_agents)
            and target_agents.issubset(_DOWNSTREAM_ACTION_AGENTS)
        )
        if not is_downstream_only:
            return decision

        if target_agents == {AgentName.EDITOR} and _is_compiler_diagnostic_turn(
            ctx.query or "", ctx.request_context
        ):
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

        downstream_names = tuple(dict.fromkeys(t.agent for t in decision.targets))
        downstream = ", ".join(downstream_names)
        plan_summary = decision.plan_summary or f"1) {prereq} -> 2) {downstream}"
        return RouteDecision(
            mode="agent",
            targets=(AgentTaskAssignment(agent=prereq, instruction=instruction),),
            needs_followup=True,
            planned_stages=((prereq,), downstream_names),
            plan_summary=plan_summary,
            reasoning=f"enforced attached-source prerequisite ({prereq})",
        )


class DelegationTokenPolicy:
    """Drops backend-auth-gated specialists when no user delegation token is active."""

    def apply(self, decision: RouteDecision, ctx: PolicyContext) -> RouteDecision:
        has_token = (
            ctx.has_delegation_token
            if ctx.has_delegation_token is not None
            else bool(get_delegation_token())
        )
        if decision.mode != "agent" or not decision.targets or has_token:
            return decision

        gated_agents = unauthorized_agents(
            ctx.request_context,
            has_delegation_token=has_token,
        )
        if not any(target.agent in gated_agents for target in decision.targets):
            return decision

        remaining = tuple(target for target in decision.targets if target.agent not in gated_agents)
        if remaining:
            return decision.model_copy(update={"targets": remaining})
        return RouteDecision(
            mode="answer",
            reasoning="delegation token missing for specialist targets",
        )


class NoRedundantRetrievalPolicy:
    """Prevents re-dispatching self-retrying retrieval agents that already abstained."""

    def apply(self, decision: RouteDecision, ctx: PolicyContext) -> RouteDecision:
        if decision.mode != "agent" or not decision.targets or not ctx.prior_outputs:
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
        return RouteDecision(
            mode="agent",
            status="blocked",
            reasoning="retrieval agent already abstained after internal retries",
        )


class RagAbstainWebFallbackPolicy:
    """Web fallback: when space retrieval abstains and web scope is enabled, route once to `web_search_agent`."""

    def apply(self, decision: RouteDecision, ctx: PolicyContext) -> RouteDecision:
        if not should_fallback_rag_to_web(ctx.prior_outputs, ctx.request_context, ctx.registry):
            return decision
        if decision.mode == "agent" and any(
            t.agent == AgentName.WEB_SEARCH for t in decision.targets
        ):
            return decision
        fallback_instruction = ctx.query or "Search external scholarly and web sources"
        return RouteDecision(
            mode="agent",
            targets=(
                AgentTaskAssignment(
                    agent=AgentName.WEB_SEARCH,
                    instruction=fallback_instruction,
                ),
            ),
            needs_followup=False,
            reasoning="web fallback: space retrieval abstained with external web scope enabled",
        )


DEFAULT_POLICIES = PolicyChain(
    (
        ExternalSourceBoundaryPolicy(),
        ActiveEditorEditPolicy(),
        ActiveExperimentsContextPolicy(),
        ActiveBusinessContextPolicy(),
        LibraryMetadataPolicy(),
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
    "ActiveExperimentsContextPolicy",
    "ActiveBusinessContextPolicy",
    "AttachedSourcePolicy",
    "DelegationTokenPolicy",
    "ExplicitWebScopePolicy",
    "ExternalSourceBoundaryPolicy",
    "LibraryMetadataPolicy",
    "NoRedundantRetrievalPolicy",
    "PolicyChain",
    "PolicyContext",
    "RagAbstainWebFallbackPolicy",
    "RoutingPolicy",
    "pre_route_turn",
    "should_fallback_rag_to_web",
]
