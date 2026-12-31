"""O(1) intent-based Dynamic Tool Binder (Strategy + Memoized Registry) for `editor_agent`."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from ai.agent_runtime.workflow.plan import bind_planner_tools
from ai.agents.editor.capabilities.tools.contracts import (
    EditorToolRegistry,
    EditorToolSpec,
)
from ai.shared.llm.factory import ChatRunnable

_FIX_COMPILE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:fix|patch|compile|error|errors|lint|syntax|undefined|missing|broken)\b"
    r"|\bbị\s+lỗi\b|\bsửa\s+lỗi\b|\bvá\b|\bbiên\s+dịch\b)",
    re.IGNORECASE,
)
_TABLE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:table|tabular|booktabs|csv|results\s+table)\b|\bbảng\b)",
    re.IGNORECASE,
)
_CITATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:cite|citation|citations|bibtex|bib|references?|bibliography)\b"
    r"|\btrích\s+dẫn\b|\btài\s+liệu\s+tham\s+khảo\b)",
    re.IGNORECASE,
)
_GITHUB_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:github|push|commit|pull\s+request|repo|branch)\b)",
    re.IGNORECASE,
)
_REVIEW_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:review|comment|comments|suggestion|audit|outline|word\s+count)\b"
    r"|\bnhận\s+xét\b|\bđánh\s+giá\b|\bđếm\s+từ\b)",
    re.IGNORECASE,
)
_PAGE_CREATE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:create\s+page|new\s+page|search\s+pages)\b|\btạo\s+trang\b)",
    re.IGNORECASE,
)

_PROFILE_TOOLS: Final[dict[str, frozenset[str]]] = {
    "fix_compile": frozenset(
        {"propose_edit", "read_file", "list_files", "compile_page", "lint_pages"}
    ),
    "author_table": frozenset({"insert_results_table", "propose_edit", "read_file", "list_files"}),
    "citations": frozenset(
        {
            "propose_edit",
            "read_file",
            "inspect_citations",
            "scan_citation_gaps",
            "validate_citations",
            "resolve_citation",
            "add_bibtex_entries",
            "sync_library_citations",
        }
    ),
    "github_sync": frozenset(
        {"get_github_status", "list_github_files", "push_to_github", "read_file", "list_files"}
    ),
    "review": frozenset(
        {
            "create_review_suggestion",
            "list_review_comments",
            "propose_edit",
            "read_file",
            "audit_page_structure",
            "get_outline_and_symbols",
            "get_word_count",
        }
    ),
}


@dataclass(frozen=True)
class BoundToolProfile:
    """Cached `(planner_llm, native_tools_bound, catalog_text)` for one tool subset."""

    name: str
    planner_llm: ChatRunnable
    native_tools_bound: bool
    catalog_text: str


def select_editor_tool_profile(query: str) -> str:
    """Classify the turn into one focused tool profile in O(1), or `'general'` if multi-intent."""
    text = query.strip()
    if not text or _PAGE_CREATE_RE.search(text):
        return "general"
    matched: list[str] = []
    if _FIX_COMPILE_RE.search(text):
        matched.append("fix_compile")
    if _TABLE_RE.search(text):
        matched.append("author_table")
    if _CITATION_RE.search(text):
        matched.append("citations")
    if _GITHUB_RE.search(text):
        matched.append("github_sync")
    if _REVIEW_RE.search(text):
        matched.append("review")
    return matched[0] if len(matched) == 1 else "general"


class DynamicEditorToolBinder:
    """Binds only the O(k) tool subset matching the turn intent, memoized per profile."""

    def __init__(self, llm: ChatRunnable, registry: EditorToolRegistry) -> None:
        self._llm = llm
        self._registry = registry
        self._all_specs = registry.specs
        self._cache: dict[str, BoundToolProfile] = {}
        self._general = self._build_profile("general", self._all_specs)
        self._cache["general"] = self._general

    def _build_profile(self, name: str, specs: Sequence[EditorToolSpec]) -> BoundToolProfile:
        subset_registry = (
            self._registry if len(specs) == len(self._all_specs) else EditorToolRegistry(specs)
        )
        planner_llm, native_tools_bound = bind_planner_tools(
            self._llm, subset_registry.to_openai_tools()
        )
        return BoundToolProfile(
            name=name,
            planner_llm=planner_llm,
            native_tools_bound=native_tools_bound,
            catalog_text=subset_registry.format_catalog(),
        )

    def resolve(self, query: str) -> BoundToolProfile:
        """Return the memoized `BoundToolProfile` for `query` in O(1)."""
        profile_name = select_editor_tool_profile(query)
        cached = self._cache.get(profile_name)
        if cached is not None:
            return cached
        allowed = _PROFILE_TOOLS.get(profile_name)
        if not allowed:
            return self._general
        filtered = tuple(spec for spec in self._all_specs if spec.name in allowed)
        if not filtered:
            return self._general
        bound = self._build_profile(profile_name, filtered)
        self._cache[profile_name] = bound
        return bound


__all__ = ["BoundToolProfile", "DynamicEditorToolBinder", "select_editor_tool_profile"]
