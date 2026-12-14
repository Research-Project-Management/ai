"""Canonical execution topology vocabulary shared by classification and routing."""

from typing import Literal

ExecutionTopology = Literal[
    "single",
    "sequential",
    "parallel",
    "hierarchical",
    "iterative",
]

__all__ = ["ExecutionTopology"]
