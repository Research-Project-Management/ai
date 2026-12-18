"""Explicit control-plane strategy contracts used by the orchestrator graph."""

from typing import Literal

ContextPlanningMode = Literal["adaptive", "default"]
ContextCompactionMode = Literal["enabled", "disabled"]
ContextSelectionMode = Literal["scoped", "common_only"]
CoordinatorMode = Literal["validated", "pass_through"]
FanoutMode = Literal["planned", "single_target"]
ReplanMode = Literal["enabled", "disabled"]

__all__ = [
    "ContextCompactionMode",
    "ContextPlanningMode",
    "ContextSelectionMode",
    "CoordinatorMode",
    "FanoutMode",
    "ReplanMode",
]
