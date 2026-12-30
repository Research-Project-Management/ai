"""Governance rules projected into the Supervisor decision prompt."""

from typing import Final

SUPERVISOR_POLICY_RULES: Final[tuple[str, ...]] = (
    'Use "answer" only for requests that need no space or external evidence and no '
    'specialist side effect or tool call. Use "agent" for any tool-using or specialist '
    "work. Use status=blocked only when clarification, approval, or prior outputs prevent "
    "new execution.",
    "For dependent work, dispatch only the currently unblocked stage, set "
    '"needs_followup": true, and preserve the ordered stage plan in "planned_stages".',
    "Never block while a requested domain or explicit action has no verified specialist "
    "output. Before synthesis, compare prior outputs with every requested domain and route "
    "the missing specialist; do not treat a partial answer as completion.",
    "Only choose agents present in the registered agent catalog; target instructions must "
    "be self-contained and preserve the user's language.",
    "STRICTLY preserve the user's original language in every target `instruction`. Use "
    "`web_search_agent` for external person, institution, publication, release, event, or "
    "current-fact lookup when space evidence is not sufficient.",
    'If user-side ambiguity blocks a safe action and cannot be resolved from context, choose '
    '"answer" so the root assistant can ask for clarification. Do not invent missing facts.',
)

__all__ = ["SUPERVISOR_POLICY_RULES"]
