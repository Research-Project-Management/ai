"""Shared Multi-Agent Harness contracts, ablation profiles, and typed Blackboard DTOs."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HarnessPillar(StrEnum):
    """Five orthogonal Multi-Agent Harness capabilities supporting leave-one-out ablation."""

    HANDOFF_BLACKBOARD = "handoff_blackboard"
    PROVENANCE_GATE = "provenance_gate"
    SCOPE_AIRGAP = "scope_airgap"
    EXECUTION_GOVERNOR = "execution_governor"
    COMPLETION_VERIFIER = "completion_verifier"


_ABLATION_PRESET_NAMES: dict[HarnessPillar, str] = {
    HarnessPillar.HANDOFF_BLACKBOARD: "without_blackboard",
    HarnessPillar.PROVENANCE_GATE: "without_provenance",
    HarnessPillar.SCOPE_AIRGAP: "without_airgap",
    HarnessPillar.EXECUTION_GOVERNOR: "without_governor",
    HarnessPillar.COMPLETION_VERIFIER: "without_verifier",
}

_PILLAR_ALIASES: dict[str, HarnessPillar] = {
    "blackboard": HarnessPillar.HANDOFF_BLACKBOARD,
    "handoff_blackboard": HarnessPillar.HANDOFF_BLACKBOARD,
    "provenance": HarnessPillar.PROVENANCE_GATE,
    "provenance_gate": HarnessPillar.PROVENANCE_GATE,
    "airgap": HarnessPillar.SCOPE_AIRGAP,
    "scope_airgap": HarnessPillar.SCOPE_AIRGAP,
    "governor": HarnessPillar.EXECUTION_GOVERNOR,
    "execution_governor": HarnessPillar.EXECUTION_GOVERNOR,
    "verifier": HarnessPillar.COMPLETION_VERIFIER,
    "completion_verifier": HarnessPillar.COMPLETION_VERIFIER,
}

ArtifactVisibility = Literal["public_safe", "space_private"]

VERIFIED_ENTITY_ID_KEYS: frozenset[str] = frozenset(
    {
        "item_id",
        "collection_id",
        "work_item_id",
        "project_id",
        "page_id",
        "file_id",
        "experiment_id",
        "run_id",
        "sweep_id",
        "artifact_id",
        "protocol_id",
        "capsule_id",
        "document_id",
    }
)
BLACKBOARD_ENTITY_ID_KEYS: frozenset[str] = VERIFIED_ENTITY_ID_KEYS | frozenset({"id", "source_id"})
NESTED_ENTITY_CONTAINER_TO_ID_KEY: dict[str, str] = {
    "item": "item_id",
    "paper": "item_id",
    "collection": "collection_id",
    "work_item": "work_item_id",
    "project": "project_id",
    "page": "page_id",
    "file": "file_id",
    "experiment": "experiment_id",
    "run": "run_id",
    "sweep": "sweep_id",
    "artifact": "artifact_id",
    "protocol": "protocol_id",
    "capsule": "capsule_id",
}


class HarnessProfile(BaseModel):
    """Immutable toggle profile controlling the five Multi-Agent Harness capabilities."""

    model_config = ConfigDict(frozen=True)

    name: str = "full"
    handoff_blackboard: bool = True
    provenance_gate: bool = True
    scope_airgap: bool = True
    execution_governor: bool = True
    completion_verifier: bool = True

    @property
    def enabled_pillars(self) -> tuple[str, ...]:
        """Return tuple of active `HarnessPillar` names in canonical order."""
        return tuple(p.value for p in HarnessPillar if bool(getattr(self, p.value)))

    @classmethod
    def full(cls) -> HarnessProfile:
        """Production configuration with all Multi-Agent Harness capabilities active."""
        return cls(name="full")

    @classmethod
    def bare(cls) -> HarnessProfile:
        """Standard Centralized Multi-Agent baseline with all Harness capabilities disabled."""
        return cls(
            name="bare",
            handoff_blackboard=False,
            provenance_gate=False,
            scope_airgap=False,
            execution_governor=False,
            completion_verifier=False,
        )

    @classmethod
    def ablate(cls, pillar: HarnessPillar | str) -> HarnessProfile:
        """Leave-one-out ablation profile disabling exactly one capability from `full`."""
        key = str(pillar).strip().lower()
        resolved = _PILLAR_ALIASES.get(key) or HarnessPillar(key)
        preset_name = _ABLATION_PRESET_NAMES[resolved]
        kwargs: dict[str, Any] = {"name": preset_name, resolved.value: False}
        return cls(**kwargs)

    @classmethod
    def named_presets(cls) -> dict[str, HarnessProfile]:
        """Return canonical 7-profile ablation matrix (`bare`, `full`, and 5 leave-one-out presets)."""
        presets: dict[str, HarnessProfile] = {
            "bare": cls.bare(),
            "full": cls.full(),
        }
        for pillar in HarnessPillar:
            prof = cls.ablate(pillar)
            presets[prof.name] = prof
        return presets

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | None,
        *,
        default: HarnessProfile | None = None,
    ) -> HarnessProfile:
        """Resolve active `HarnessProfile` from `RunnableConfig['configurable']['harness_profile']`."""
        fallback = default if default is not None else cls.full()
        if not isinstance(config, Mapping):
            return fallback
        configurable = config.get("configurable")
        if not isinstance(configurable, Mapping):
            return fallback
        raw = configurable.get("harness_profile")
        if raw is None:
            return fallback
        if isinstance(raw, HarnessProfile):
            return raw
        if isinstance(raw, str):
            presets = cls.named_presets()
            key = raw.strip().lower()
            if key in presets:
                return presets[key]
            if key.startswith("without_") and key[8:] in _PILLAR_ALIASES:
                return cls.ablate(_PILLAR_ALIASES[key[8:]])
            return fallback
        if isinstance(raw, Mapping):
            return cls.model_validate(raw)
        return fallback


class BlackboardEntry(BaseModel):
    """Typed cross-agent state artifact recorded after specialist execution."""

    model_config = ConfigDict(frozen=True)

    entry_id: str = Field(..., min_length=1)
    producer: str = Field(..., min_length=1)
    task_id: str = ""
    round_index: int = Field(default=1, ge=1)
    visibility: ArtifactVisibility = "space_private"
    summary: str = ""
    verified_ids: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    citation_ids: tuple[str, ...] = ()
    unresolved_questions: tuple[str, ...] = ()
    abstained: bool = False

    @field_validator("visibility", mode="before")
    @classmethod
    def _normalize_legacy_visibility(cls, value: Any) -> Any:
        if value == "workspace_private":
            return "space_private"
        return value


class VerificationVerdict(BaseModel):
    """Pre-delivery closed-loop contract verification verdict."""

    model_config = ConfigDict(frozen=True)

    approved: bool = True
    should_replan: bool = False
    feedback: str = ""
    failure_codes: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)


class HarnessTelemetry(BaseModel):
    """White-box mechanistic counters accumulated across a multi-agent turn."""

    model_config = ConfigDict(frozen=True)

    llm_hops: int = 0
    pre_route_bypasses: int = 0
    policy_adjustments: int = 0
    blackboard_entries_recorded: int = 0
    blackboard_ids_projected: int = 0
    airgap_keys_scrubbed: int = 0
    phantom_citations_stripped: int = 0
    verifier_replans: int = 0

    def merge(self, delta: HarnessTelemetry) -> HarnessTelemetry:
        """Accumulate counters monotonically across graph nodes."""
        return HarnessTelemetry(
            llm_hops=self.llm_hops + delta.llm_hops,
            pre_route_bypasses=self.pre_route_bypasses + delta.pre_route_bypasses,
            policy_adjustments=self.policy_adjustments + delta.policy_adjustments,
            blackboard_entries_recorded=(
                self.blackboard_entries_recorded + delta.blackboard_entries_recorded
            ),
            blackboard_ids_projected=(
                self.blackboard_ids_projected + delta.blackboard_ids_projected
            ),
            airgap_keys_scrubbed=self.airgap_keys_scrubbed + delta.airgap_keys_scrubbed,
            phantom_citations_stripped=(
                self.phantom_citations_stripped + delta.phantom_citations_stripped
            ),
            verifier_replans=self.verifier_replans + delta.verifier_replans,
        )


__all__ = [
    "BLACKBOARD_ENTITY_ID_KEYS",
    "NESTED_ENTITY_CONTAINER_TO_ID_KEY",
    "VERIFIED_ENTITY_ID_KEYS",
    "ArtifactVisibility",
    "BlackboardEntry",
    "HarnessPillar",
    "HarnessProfile",
    "HarnessTelemetry",
    "VerificationVerdict",
]
