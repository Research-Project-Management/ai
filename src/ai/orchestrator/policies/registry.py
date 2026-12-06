"""Default routing policy chain registry applied after Supervisor planning."""

from __future__ import annotations

from ai.orchestrator.policies.active_editor import ActiveEditorEditPolicy
from ai.orchestrator.policies.attached_source import AttachedSourcePolicy
from ai.orchestrator.policies.contracts import PolicyChain, PolicyContext, RoutingPolicy
from ai.orchestrator.policies.delegation_token import DelegationTokenPolicy
from ai.orchestrator.policies.no_redundant_retrieval import NoRedundantRetrievalPolicy
from ai.orchestrator.policies.web_scope import (
    ExplicitWebScopePolicy,
    RagAbstainWebFallbackPolicy,
    has_external_web_scope,
    should_fallback_rag_to_web,
)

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
