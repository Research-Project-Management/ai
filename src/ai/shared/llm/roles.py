"""Canonical LLM roles and use-case bindings for the AI platform."""

from typing import Final, Literal

LLMProfile = Literal["orchestrator", "execution", "default", "fallback", "embedding"]
LLMUseCase = Literal[
    "classifier",
    "context",
    "supervisor",
    "coordinator",
    "execution",
    "default",
    "orchestrator",
    "fallback",
]

USE_CASE_PROFILE: Final[dict[LLMUseCase, LLMProfile]] = {
    "classifier": "orchestrator",
    "context": "orchestrator",
    "supervisor": "orchestrator",
    "coordinator": "orchestrator",
    "execution": "execution",
    "default": "default",
    "orchestrator": "orchestrator",
    "fallback": "fallback",
}


def profile_for(use_case: LLMUseCase) -> LLMProfile:
    """Resolve the model profile for a logical LLM use case."""

    return USE_CASE_PROFILE[use_case]


__all__ = ["USE_CASE_PROFILE", "LLMProfile", "LLMUseCase", "profile_for"]
