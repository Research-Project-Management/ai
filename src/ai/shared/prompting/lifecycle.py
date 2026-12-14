"""Explicit prompt release, rollback, and reviewed feedback lifecycle."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

from ai.shared.prompting.contracts import PromptDefinition
from ai.shared.prompting.registry import PromptRegistry

PromptReleasePhase = Literal["draft", "canary", "active", "deprecated"]


@dataclass(frozen=True)
class PromptFeedback:
    prompt_id: str
    version: str
    score: float
    source: str


class PromptReleaseManager:
    """Manage explicit prompt promotion; feedback never changes production automatically."""

    def __init__(self, registry: PromptRegistry) -> None:
        self._registry = registry
        self._phases: dict[tuple[str, str], PromptReleasePhase] = {
            (item.prompt_id, item.version): "active" if item.status == "active" else "draft"
            for item in registry.list()
        }
        self._previous_active: dict[str, str] = {}
        self._feedback: list[PromptFeedback] = []

    def phase(self, prompt_id: str, version: str) -> PromptReleasePhase:
        return self._phases[(prompt_id, version)]

    def promote_to_canary(self, prompt_id: str, version: str) -> None:
        self._require(prompt_id, version)
        self._phases[(prompt_id, version)] = "canary"

    def promote_to_active(self, prompt_id: str, version: str) -> None:
        self._require(prompt_id, version)
        current = self._active_version(prompt_id)
        if current is not None and current != version:
            self._previous_active[prompt_id] = current
            self._phases[(prompt_id, current)] = "deprecated"
        self._phases[(prompt_id, version)] = "active"

    def rollback(self, prompt_id: str) -> str:
        previous = self._previous_active.get(prompt_id)
        if previous is None:
            raise KeyError(f"No previous active prompt version for {prompt_id!r}")
        current = self._active_version(prompt_id)
        if current is not None:
            self._phases[(prompt_id, current)] = "deprecated"
        self._phases[(prompt_id, previous)] = "active"
        return previous

    def record_feedback(self, feedback: PromptFeedback) -> None:
        self._require(feedback.prompt_id, feedback.version)
        self._feedback.append(
            PromptFeedback(
                prompt_id=feedback.prompt_id,
                version=feedback.version,
                score=min(1.0, max(0.0, float(feedback.score))),
                source=feedback.source.strip() or "review",
            )
        )

    def feedback(self) -> tuple[PromptFeedback, ...]:
        return tuple(self._feedback)

    def select_version(
        self,
        prompt_id: str,
        *,
        stable_version: str,
        canary_version: str | None = None,
        rollout_percent: int = 0,
        rollout_key: str = "",
    ) -> str:
        """Select a canary deterministically; callers still own rollout policy approval."""
        if canary_version is None or rollout_percent <= 0:
            return stable_version
        if rollout_percent >= 100:
            return canary_version
        self._require(prompt_id, stable_version)
        self._require(prompt_id, canary_version)
        bucket = int(hashlib.sha256(rollout_key.encode("utf-8")).hexdigest()[:8], 16) % 100
        return canary_version if bucket < rollout_percent else stable_version

    def _require(self, prompt_id: str, version: str) -> PromptDefinition:
        definition = self._registry.get(prompt_id, version=version)
        self._phases.setdefault((prompt_id, version), "draft")
        return definition

    def _active_version(self, prompt_id: str) -> str | None:
        versions = [
            version
            for (candidate, version), phase in self._phases.items()
            if candidate == prompt_id and phase == "active"
        ]
        return sorted(versions)[-1] if versions else None


__all__ = ["PromptFeedback", "PromptReleaseManager", "PromptReleasePhase"]
