"""Orchestrator-owned skill catalog and progressive disclosure registry."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field


class SkillEntry(BaseModel):
    """A domain workflow exposed to the orchestrator on demand."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., min_length=1, max_length=500)
    instructions: str = Field(..., min_length=1, max_length=16_000)
    model_invocable: bool = True
    user_invocable: bool = True


class SkillSummary(BaseModel):
    """Public skill metadata exposed without instruction bodies."""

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
    """O(1) lookup and cached catalog digest for progressive skill disclosure."""

    def __init__(self, skills: Sequence[SkillEntry] = DEFAULT_SKILLS) -> None:
        self._by_name: dict[str, SkillEntry] = {skill.name: skill for skill in skills}
        self._sorted_names: tuple[str, ...] = tuple(sorted(self._by_name))
        self._catalog_text, self._digest = self._precompute_catalog()

    def _precompute_catalog(self) -> tuple[str, str]:
        invocable = [
            self._by_name[name] for name in self._sorted_names if self._by_name[name].model_invocable
        ]
        if not invocable:
            return "", ""
        lines = ["<available_skills>"]
        for skill in invocable:
            lines.append(f"- {skill.name}: {skill.description[:500].replace(chr(10), ' ').strip()}")
        lines.append("</available_skills>")
        text = "\n".join(lines)
        return text, hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    @property
    def digest(self) -> str:
        return self._digest

    def list_summaries(self) -> tuple[SkillSummary, ...]:
        return tuple(
            SkillSummary(
                name=self._by_name[name].name,
                description=self._by_name[name].description,
                user_invocable=self._by_name[name].user_invocable,
            )
            for name in self._sorted_names
        )

    def get(self, name: str) -> SkillEntry | None:
        return self._by_name.get(name.strip())

    def render_catalog_if_changed(self, previous_digest: str | None) -> tuple[str, str]:
        if not self._catalog_text or previous_digest == self._digest:
            return "", self._digest
        return self._catalog_text, self._digest


__all__ = ["DEFAULT_SKILLS", "SkillEntry", "SkillRegistry", "SkillSummary"]
