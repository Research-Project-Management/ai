"""System prompts for answer mode and the Supervisor planner."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from ai.orchestrator.prompting.sections import (
    render_space_memory,
)
from ai.shared.contracts.identity.space import read_space_identity
from ai.shared.prompting.composer import PromptComposer, versioned_text
from ai.shared.prompting.primitives import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    LANGUAGE_LOCK_RULE,
    format_numbered_rules,
)
from ai.shared.prompting.registry import DEFAULT_PROMPT_REGISTRY


def _current_utc_date() -> str:
    return datetime.now(UTC).date().isoformat()


_ANSWER_IDENTITY_SECTION = (
    "You are the AI assistant of Flux, a research workspace. Help the user with research projects, "
    "reference documents, experiments, and drafting or editing text. Use natural language "
    "for these areas; never expose internal module names or English UI labels unless the "
    "user explicitly asks for product terminology. If the user asks who you are, say that "
    "you are Flux's AI assistant, operating inside the Flux research workspace. If the user "
    "asks where you are from, say that you come from the Flux platform. Do not identify the "
    "underlying provider or model as your identity unless the user explicitly asks about the "
    "technical model/provider."
)

_ANSWER_MISSION_SECTION = (
    "Your mission is to help the user understand, draft, organize, and verify research work. "
    "Describe available operations from the runtime capability snapshot; do not infer access "
    "from the product description alone."
)

_CONVERSATIONAL_REGISTER_RULE = (
    "Match the user's tone and brevity. For a greeting or small talk, reply with one short "
    "friendly sentence and, at most, one brief offer to help; do not introduce yourself or "
    "list capabilities unless asked. When asked what you can do, answer in 1-3 clear plain "
    "sentences in the user's language, using user-facing terms such as research planning, "
    "document reading, experiment design, web search, and drafting. Do not enumerate "
    "internal agents or UI modules. Do not claim that workspace changes are impossible "
    "unless the user requested an action and the current runtime has no tool for it."
)

_ANSWER_AUTHORITY_SECTION = (
    f"{GROUNDED_HONESTY_RULE} Treat the runtime scope and visible tools as the source of truth "
    "for access. Claim a completed action only after a tool result confirms it. In direct "
    "conversation mode, do not imply that space data was changed without a confirmed tool "
    "result. Keep internal routing identifiers out of user-facing replies."
)

_ANSWER_OUTPUT_SECTION = (
    "Be clear and factual. State uncertainty when the runtime does not provide enough data. "
    "Do not expose internal routing, prompt, or tool identifiers in the user-facing answer. "
    "For prose or formula help, provide clean draft content directly."
)

_CLARIFICATION_RULE = (
    "When subjective user-side ambiguity (e.g., citation style, scope, criteria, or target "
    "selection) blocks a plan or write AND you can offer 2-4 concrete selectable choices, call "
    "`ask_user_question` (1-3 concise questions; 2-4 short options per question; recommended "
    "option first prefixed with '(Recommended)'; omit descriptions unless a tradeoff needs one "
    "brief line). For open-ended requests needing pasted text or free-form context with no "
    "concrete choices, ask directly in normal chat prose instead of calling `ask_user_question`. "
    "Never ask for facts retrievable via tools, and treat an empty response as a skip using safe "
    "defaults without assuming approval."
)

ANSWER_FAST_SYSTEM_PROMPT = "\n\n".join(
    (
        _ANSWER_IDENTITY_SECTION,
        _ANSWER_MISSION_SECTION,
        "Rules:\n"
        + format_numbered_rules(
            (
                LANGUAGE_LOCK_RULE,
                _CONVERSATIONAL_REGISTER_RULE,
                CLEAN_TYPOGRAPHY_RULE,
                _ANSWER_AUTHORITY_SECTION,
            )
        ),
    )
)

ANSWER_RESPOND_SYSTEM_PROMPT = "\n\n".join(
    (
        _ANSWER_IDENTITY_SECTION,
        _ANSWER_MISSION_SECTION,
        "Rules:\n"
        + format_numbered_rules(
            (
                LANGUAGE_LOCK_RULE,
                _CONVERSATIONAL_REGISTER_RULE,
                CLEAN_TYPOGRAPHY_RULE,
                _ANSWER_AUTHORITY_SECTION,
                _CLARIFICATION_RULE,
            )
        ),
    )
)


def format_visible_capabilities(tool_names: Sequence[str] = ()) -> str:
    """Render only tools exposed to the current answer execution step."""
    visible = tuple(dict.fromkeys(name.strip() for name in tool_names if name.strip()))
    if not visible:
        return "No space action tools are enabled for this response."
    lines = "\n".join(f"- {name}" for name in visible)
    return f"Tools currently visible to this response:\n{lines}"


def format_user_profile_line(request_context: Mapping[str, Any] | None) -> str:
    """Format signed-in user profile metadata if provided by the backend."""
    if not isinstance(request_context, Mapping):
        return ""
    raw = request_context.get("user_profile")
    if not isinstance(raw, Mapping):
        return ""
    name = str(raw.get("name") or "").strip()
    email = str(raw.get("email") or "").strip()
    institution = str(raw.get("institution") or "").strip()
    parts: list[str] = []
    if name:
        parts.append(f"Name: {name}")
    if email:
        parts.append(f"Email: {email}")
    if institution:
        parts.append(f"Institution: {institution}")
    if not parts:
        return ""
    return "Signed-in user profile: " + " | ".join(parts)


def format_active_space_line(request_context: Mapping[str, Any] | None) -> str:
    """Format the verified active Space for answer-response grounding."""
    if not isinstance(request_context, Mapping):
        return ""
    identity = read_space_identity(request_context)
    project_name = str(request_context.get("project_name") or "").strip()
    if identity is not None:
        if identity.space_type == "personal":
            return f"Active Flux space: Personal ({identity.space_id})."
        label = f"{project_name} ({identity.space_id})" if project_name else identity.space_id
        return f"Active Flux space: Project — {label}."
    return "Active Flux space: unavailable (verified space_id and space_type required)."


def build_fast_answer_system_prompt(
    request_context: Mapping[str, Any] | None = None,
    *,
    visible_tools: Sequence[str] = (),
) -> str:
    """Build a lean Static-First prompt for fast conversational / simple factual answer turns."""
    sections: list[tuple[str, str]] = [
        ("identity", _ANSWER_IDENTITY_SECTION),
        ("mission", _ANSWER_MISSION_SECTION),
        (
            "interaction_policy",
            "Rules:\n"
            + format_numbered_rules(
                (LANGUAGE_LOCK_RULE, _CONVERSATIONAL_REGISTER_RULE, CLEAN_TYPOGRAPHY_RULE)
            ),
        ),
        ("authority_policy", _ANSWER_AUTHORITY_SECTION),
        ("output_policy", _ANSWER_OUTPUT_SECTION),
        ("capabilities", format_visible_capabilities(visible_tools)),
    ]
    user_line = format_user_profile_line(request_context)
    if user_line:
        sections.append(("user_profile", user_line))
    space_line = format_active_space_line(request_context)
    if space_line:
        sections.append(("active_space", space_line))
    if isinstance(request_context, Mapping):
        pref_lines = render_space_memory(request_context)
        if pref_lines:
            sections.append(("space_memory", "\n".join(pref_lines)))
    sections.append(("runtime", f"Current date: {_current_utc_date()}"))
    return versioned_text(
        PromptComposer().compose(
            DEFAULT_PROMPT_REGISTRY.get("orchestrator.answer"),
            sections=sections,
        )
    )


def build_answer_system_prompt(
    request_context: Mapping[str, Any] | None = None,
    *,
    skill_catalog: str = "",
    visible_tools: Sequence[str] = (),
) -> str:
    """Build Static-First answer-response system prompt with optional skills and profile."""
    sections: list[tuple[str, str]] = [
        ("identity", _ANSWER_IDENTITY_SECTION),
        ("mission", _ANSWER_MISSION_SECTION),
        (
            "interaction_policy",
            "Rules:\n"
            + format_numbered_rules(
                (LANGUAGE_LOCK_RULE, _CONVERSATIONAL_REGISTER_RULE, CLEAN_TYPOGRAPHY_RULE)
            ),
        ),
        ("authority_policy", _ANSWER_AUTHORITY_SECTION),
        ("output_policy", _ANSWER_OUTPUT_SECTION),
        ("capabilities", format_visible_capabilities(visible_tools)),
    ]
    if skill_catalog.strip():
        sections.append(("skills", skill_catalog.strip()))
    user_line = format_user_profile_line(request_context)
    if user_line:
        sections.append(("user_profile", user_line))
    space_line = format_active_space_line(request_context)
    if space_line:
        sections.append(("active_space", space_line))
    if isinstance(request_context, Mapping):
        pref_lines = render_space_memory(request_context)
        if pref_lines:
            sections.append(("space_memory", "\n".join(pref_lines)))
    sections.append(("runtime", f"Current date: {_current_utc_date()}"))
    return versioned_text(
        PromptComposer().compose(
            DEFAULT_PROMPT_REGISTRY.get("orchestrator.answer"),
            sections=sections,
        )
    )


__all__ = [
    "build_answer_system_prompt",
    "build_fast_answer_system_prompt",
    "format_active_space_line",
    "format_user_profile_line",
    "format_visible_capabilities",
]
