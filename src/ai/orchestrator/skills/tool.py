"""Progressive skill loading tool owned by the orchestrator."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from ai.shared.contracts.tools import SharedToolResult, SharedToolSpec

from .registry import SkillRegistry


class LoadSkillArgs(BaseModel):
    """Arguments for loading one known skill."""

    name: str = Field(..., min_length=2, max_length=64)


def load_skill_tool(registry: SkillRegistry) -> SharedToolSpec:
    """Build the orchestrator skill loader backed by one registry."""

    async def _handle(raw_args: BaseModel, config: RunnableConfig) -> SharedToolResult:
        del config
        args = LoadSkillArgs.model_validate(raw_args.model_dump())
        skill = registry.get(args.name)
        if skill is None or not skill.model_invocable:
            known = ", ".join(item.name for item in registry.list_summaries())
            return SharedToolResult(
                tool="load_skill",
                status="error",
                error=f"Unknown skill '{args.name}'. Available skills: {known}",
            )
        return SharedToolResult(
            tool="load_skill",
            status="ok",
            data={
                "name": skill.name,
                "description": skill.description,
                "instructions": skill.instructions,
            },
        )

    return SharedToolSpec(
        name="load_skill",
        description="Load full instructions for a listed specialized skill.",
        args_schema=LoadSkillArgs,
        handler=_handle,
        risk_tier="read",
        idempotent=True,
    )


def create_load_skill_tool(registry: SkillRegistry) -> BaseTool:
    """Build the direct-mode LangChain tool backed by the same registry."""

    def _run(name: str) -> str:
        skill = registry.get(name)
        if skill is None or not skill.model_invocable:
            return f"Skill '{name}' is not available."
        return f'<skill_content name="{skill.name}">\n{skill.instructions}\n</skill_content>'

    return StructuredTool.from_function(
        func=_run,
        name="load_skill",
        description="Load full instructions for a skill listed in <available_skills>.",
        args_schema=LoadSkillArgs,
    )


__all__ = ["LoadSkillArgs", "create_load_skill_tool", "load_skill_tool"]
