"""Immutable, version-pinned Agent Presets (Flyweight/Prototype pattern)."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field


class AgentPreset(BaseModel):
    """Immutable persona & routing preset pinned by `version` to preserve KV-cache."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., min_length=1, max_length=40)
    version: int = Field(default=1, ge=1)
    name: str = Field(..., min_length=1, max_length=80)
    description: str = Field(..., min_length=1, max_length=240)
    prompt_addendum: str = Field(default="", max_length=1200)
    allowed_agents: tuple[str, ...] = ()
    preferred_model: str | None = None


DEFAULT_PRESETS: tuple[AgentPreset, ...] = (
    AgentPreset(
        id="default",
        version=1,
        name="Workspace Assistant",
        description="Balanced assistant across research, library, editor, and project tasks.",
    ),
    AgentPreset(
        id="researcher",
        version=1,
        name="Literature Researcher",
        description="Prioritizes grounded citations, paper comparisons, and evidence synthesis.",
        prompt_addendum=(
            "[Preset: Literature Researcher]\n"
            "Ground every claim in retrieved papers or verified web sources. Highlight "
            "methodology differences, limitations, and exact citations."
        ),
        allowed_agents=("rag_agent", "library_agent", "web_search_agent"),
    ),
    AgentPreset(
        id="reviewer",
        version=1,
        name="Peer Reviewer",
        description="Critiques arguments, structure, rigor, and citation completeness.",
        prompt_addendum=(
            "[Preset: Peer Reviewer]\n"
            "Act as a constructive, rigorous academic reviewer. Identify logical gaps, "
            "unsupported claims, unclear notation, and suggest concrete improvements."
        ),
        allowed_agents=("rag_agent", "library_agent", "editor_agent"),
    ),
    AgentPreset(
        id="editor",
        version=1,
        name="LaTeX & Manuscript Editor",
        description="Focuses on clean LaTeX prose, equations, tables, and surgical patches.",
        prompt_addendum=(
            "[Preset: LaTeX Editor]\n"
            "Produce clean, publication-ready LaTeX edits with minimal diff footprint "
            "and preserve existing macro/citation conventions."
        ),
        allowed_agents=("editor_agent", "library_agent", "rag_agent"),
    ),
    AgentPreset(
        id="pm",
        version=1,
        name="Project Coordinator",
        description="Organizes milestones, work items, priorities, and risk summaries.",
        prompt_addendum=(
            "[Preset: Project Coordinator]\n"
            "Focus on actionable task breakdown, clear owners/priorities, blockers, "
            "and concise status summaries."
        ),
        allowed_agents=("project_agent", "rag_agent"),
    ),
)


class PresetRegistry:
    """O(1) lookup registry for immutable, versioned AgentPresets."""

    def __init__(self, presets: Sequence[AgentPreset] = DEFAULT_PRESETS) -> None:
        self._by_id: dict[str, AgentPreset] = {p.id: p for p in presets}

    def list(self) -> tuple[AgentPreset, ...]:
        return tuple(self._by_id.values())

    def get(self, preset_id: str | None) -> AgentPreset | None:
        if not preset_id:
            return None
        return self._by_id.get(preset_id.strip())
