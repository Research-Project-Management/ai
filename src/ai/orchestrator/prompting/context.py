"""Public prompt seam for context planning.

Context-planning prompt construction belongs to the context module. This file
keeps the prompting package surface explicit without duplicating that logic.
"""

from ai.orchestrator.context.planning_prompt import (
    CONTEXT_PLANNING_PROMPT,
    build_context_planning_messages,
)

__all__ = ["CONTEXT_PLANNING_PROMPT", "build_context_planning_messages"]
