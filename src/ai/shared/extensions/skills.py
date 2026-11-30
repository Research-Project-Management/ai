"""2-phase progressive Skill catalog with SHA-256 digest dedup and lazy `load_skill` tool."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field


class SkillEntry(BaseModel):
    """Reusable domain workflow loaded lazily on demand to keep system prompts compact."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., min_length=1, max_length=500)
    instructions: str = Field(..., min_length=1, max_length=16_000)
    model_invocable: bool = True
    user_invocable: bool = True


class SkillSummary(BaseModel):
    """Public metadata exposed to clients without full instruction bodies."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    user_invocable: bool = True


DEFAULT_SKILLS: tuple[SkillEntry, ...] = (
    SkillEntry(
        name="literature-matrix",
        description="Synthesize 3+ papers into a structured comparison matrix (method, dataset, metrics, gaps).",
        instructions=(
            "1. Extract each paper's core method, dataset, key metric, and stated limitations.\n"
            "2. Build a concise Markdown comparison table with inline citations.\n"
            "3. Conclude with 2-3 research gaps directly supported by the matrix."
        ),
    ),
    SkillEntry(
        name="latex-polish",
        description="Refine academic LaTeX prose for clarity, conciseness, and valid math/citation syntax.",
        instructions=(
            "1. Preserve all `\\cite{}`, `\\ref{}`, and custom macros untouched.\n"
            "2. Tighten wordy sentences without altering technical claims.\n"
            "3. Verify balanced environments (`\\begin{...}` / `\\end{...}`)."
        ),
    ),
    SkillEntry(
        name="sprint-triage",
        description="Audit open project work items, surface overdue blockers, and propose a prioritized plan.",
        instructions=(
            "1. Group work items by status and highlight overdue or blocked items first.\n"
            "2. Propose top 3 immediate actions with clear rationale.\n"
            "3. Ask before executing bulk updates or deletions."
        ),
    ),
)


class SkillRegistry:
    """O(1) lookup + O(1) cached digest catalog for progressive skill disclosure."""

    def __init__(self, skills: Sequence[SkillEntry] = DEFAULT_SKILLS) -> None:
        self._by_name: dict[str, SkillEntry] = {s.name: s for s in skills}
        self._sorted_names: tuple[str, ...] = tuple(sorted(self._by_name))
        self._catalog_text, self._digest = self._precompute_catalog()

    def _precompute_catalog(self) -> tuple[str, str]:
        invocable = [
            self._by_name[n] for n in self._sorted_names if self._by_name[n].model_invocable
        ]
        if not invocable:
            return "", ""
        lines = ["<available_skills>"]
        for skill in invocable:
            desc = skill.description[:500].replace("\n", " ").strip()
            lines.append(f"- {skill.name}: {desc}")
        lines.append("</available_skills>")
        text = "\n".join(lines)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        return text, digest

    @property
    def digest(self) -> str:
        return self._digest

    def list_summaries(self) -> tuple[SkillSummary, ...]:
        return tuple(
            SkillSummary(
                name=self._by_name[n].name,
                description=self._by_name[n].description,
                user_invocable=self._by_name[n].user_invocable,
            )
            for n in self._sorted_names
        )

    def get(self, name: str) -> SkillEntry | None:
        return self._by_name.get(name.strip())

    def render_catalog_if_changed(self, previous_digest: str | None) -> tuple[str, str]:
        """Return `(catalog_text, digest)` in O(1); returns `("", digest)` when unchanged."""
        if not self._catalog_text or previous_digest == self._digest:
            return "", self._digest
        return self._catalog_text, self._digest


class _LoadSkillInput(BaseModel):
    name: str = Field(..., min_length=1, description="Exact skill name from <available_skills>.")


def create_load_skill_tool(registry: SkillRegistry) -> BaseTool:
    """Create the lazy `load_skill` tool returning full instructions on demand."""

    def _run(name: str) -> str:
        skill = registry.get(name)
        if skill is None or not skill.model_invocable:
            return f"Skill '{name}' is not available."
        return f"<skill_content name=\"{skill.name}\">\n{skill.instructions}\n</skill_content>"

    return StructuredTool.from_function(
        func=_run,
        name="load_skill",
        description="Load full instructions for a skill listed in <available_skills>.",
        args_schema=_LoadSkillInput,
    )
