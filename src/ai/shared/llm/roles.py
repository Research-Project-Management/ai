"""Canonical LLM roles and use-case bindings for the AI platform."""

from typing import Final, Literal

LLMProfile = Literal["control", "specialist", "response", "utility", "embedding"]
LLMUseCase = Literal[
    "classifier", "context", "supervisor", "coordinator", "specialist", "response", "utility"
]

USE_CASE_PROFILE: Final[dict[LLMUseCase, LLMProfile]] = {
    "classifier": "control",
    "context": "control",
    "supervisor": "control",
    "coordinator": "control",
    "specialist": "specialist",
    "response": "response",
    "utility": "utility",
}


def profile_for(use_case: LLMUseCase) -> LLMProfile:
    """Resolve the model profile for a logical LLM use case."""

    return USE_CASE_PROFILE[use_case]


__all__ = ["LLMProfile", "LLMUseCase", "USE_CASE_PROFILE", "profile_for"]
