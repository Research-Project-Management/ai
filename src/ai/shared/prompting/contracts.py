"""Contracts for versioned prompt definitions and rendered prompt metadata."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PromptStatus = Literal["draft", "active", "deprecated"]


class PromptDefinition(BaseModel):
    """Stable identity and governance metadata for one prompt family."""

    model_config = ConfigDict(frozen=True)

    prompt_id: str = Field(..., min_length=1)
    version: str = Field(..., min_length=1)
    owner: str = Field(default="", min_length=0)
    purpose: str = Field(default="", min_length=0)
    use_case: str = Field(..., min_length=1)
    model_profile: str = Field(..., min_length=1)
    input_contract: str = ""
    output_schema: str = "text"
    eval_suite: str = ""
    risk_level: Literal["low", "medium", "high", "critical"] = "medium"
    regression_threshold: float = Field(default=1.0, ge=0.0, le=1.0)
    rollback_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    rollback_min_samples: int = Field(default=3, ge=1, le=1000)
    status: PromptStatus = "active"

    @model_validator(mode="before")
    @classmethod
    def derive_defaults(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        payload = dict(value)
        prompt_id = str(payload.get("prompt_id") or "")
        if not payload.get("owner"):
            payload["owner"] = "platform"
        if not payload.get("purpose"):
            payload["purpose"] = str(payload.get("use_case") or "prompt execution")
        if not payload.get("eval_suite"):
            payload["eval_suite"] = prompt_id.replace(".", "_")
        return payload


class PromptMetadata(BaseModel):
    """Traceable metadata emitted alongside a rendered prompt."""

    model_config = ConfigDict(frozen=True)

    prompt_id: str
    version: str
    prompt_hash: str
    owner: str
    purpose: str
    use_case: str
    model_profile: str
    input_contract: str = ""
    output_schema: str = "text"
    eval_suite: str = ""
    risk_level: str = "medium"
    section_names: tuple[str, ...] = ()
    token_budget: int | None = Field(default=None, ge=1)
    attributes: dict[str, Any] = Field(default_factory=dict)


class RenderedPrompt(BaseModel):
    """Rendered prompt text plus metadata required for telemetry and evaluation."""

    model_config = ConfigDict(frozen=True)

    text: str
    metadata: PromptMetadata


__all__ = ["PromptDefinition", "PromptMetadata", "PromptStatus", "RenderedPrompt"]
