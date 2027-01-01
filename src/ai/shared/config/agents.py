"""Execution and HITL safety configuration for backend-backed specialist agents."""

from typing import Literal

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from ai.shared.config.base import EnvConfigBase


class BackendAgentConfig(EnvConfigBase):
    """Execution bounds common to the editor, library, project, and experiment agents."""

    enabled: bool = True
    request_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    tool_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    agent_timeout_seconds: float = Field(default=90.0, gt=0.0, le=300.0)


class EditorConfig(BackendAgentConfig):
    """Flux LaTeX Editor agent execution bounds (`EDITOR_*`)."""

    model_config = SettingsConfigDict(env_prefix="EDITOR_")

    max_steps: int = Field(default=6, ge=1, le=12)
    max_patches_per_turn: int = Field(default=8, ge=1, le=20)
    viewport_radius_lines: int = Field(default=45, ge=10, le=200)
    max_file_chars: int = Field(default=40_000, ge=2_000, le=120_000)
    hitl_policy: Literal["all_writes", "readonly"] = "all_writes"


class LibraryConfig(BackendAgentConfig):
    """Flux Library agent execution bounds (`LIBRARY_*`)."""

    model_config = SettingsConfigDict(env_prefix="LIBRARY_")

    request_timeout_seconds: float = Field(default=35.0, gt=0.0, le=120.0)
    tool_timeout_seconds: float = Field(default=35.0, gt=0.0, le=120.0)
    agent_timeout_seconds: float = Field(default=175.0, gt=0.0, le=300.0)
    max_steps: int = Field(default=5, ge=1, le=12)
    max_items_per_call: int = Field(default=20, ge=1, le=50)
    hitl_policy: Literal["destructive", "all_writes", "readonly"] = "destructive"


class ProjectConfig(BackendAgentConfig):
    """Flux Project Management agent execution bounds (`PROJECT_*`)."""

    model_config = SettingsConfigDict(env_prefix="PROJECT_")

    max_steps: int = Field(default=6, ge=1, le=12)
    hitl_policy: Literal["destructive", "all_writes", "readonly"] = "destructive"


class ExperimentConfig(BackendAgentConfig):
    """Flux Scientific Experiments agent execution bounds (`EXPERIMENT_*`)."""

    model_config = SettingsConfigDict(env_prefix="EXPERIMENT_")

    request_timeout_seconds: float = Field(default=20.0, gt=0.0, le=120.0)
    tool_timeout_seconds: float = Field(default=20.0, gt=0.0, le=120.0)
    agent_timeout_seconds: float = Field(default=120.0, gt=0.0, le=300.0)
    max_steps: int = Field(default=6, ge=1, le=12)
    hitl_policy: Literal["destructive", "all_writes", "readonly"] = "destructive"


__all__ = [
    "BackendAgentConfig",
    "EditorConfig",
    "ExperimentConfig",
    "LibraryConfig",
    "ProjectConfig",
]
