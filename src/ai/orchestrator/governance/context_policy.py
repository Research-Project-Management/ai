"""Routing policy derived from the normalized request-context projection."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ai.shared.contracts.sources import parse_attached_sources


def render_context_policy(request_context: Mapping[str, Any] | None) -> str:
    """Render policy guidance separately from factual context rendering."""
    if not request_context:
        return ""
    rules: list[str] = []
    attached = parse_attached_sources(request_context.get("attached_sources"))
    document_ids = request_context.get("document_ids")
    has_documents = bool(attached or (isinstance(document_ids, (list, tuple)) and document_ids))
    if has_documents:
        rules.append(
            "Attached space evidence: use `rag_agent` for indexed/uploaded content and "
            "`library_agent` for metadata, citations, notes, or tags. Resolve deictic references "
            "only against the currently attached sources."
        )
    project_id = str(request_context.get("project_id") or "").strip()
    if project_id:
        rules.append(
            "Active project ownership: route Kanban, members, milestones, and analytics to "
            "`project_agent`; route Pages, articles, and files to `editor_agent`."
        )
    else:
        rules.append(
            "Personal scope ownership: route work-item and project operations to `project_agent`; "
            "do not create project work in direct mode."
        )
    if request_context.get("page_id") or request_context.get("active_file_path"):
        rules.append(
            "Editor ownership: route LaTeX, document, citation, compile, and file operations to "
            "`editor_agent`; use prerequisite evidence agents before dependent edits."
        )
    experiments = request_context.get("experiments")
    active_module = str(request_context.get("active_module") or "").strip().lower()
    if active_module in {"experiment", "experiments"} or isinstance(experiments, Mapping):
        rules.append(
            "Experiment ownership: route runs, metrics, statistical analysis, reproducibility, "
            "and experiment assets to `experiment_agent`."
        )
    external = any(
        request_context.get(key)
        for key in (
            "allowed_domains",
            "blocked_domains",
            "target_urls",
            "external_sources",
            "search_mode",
        )
    )
    if external and has_documents:
        rules.append(
            "Dual evidence scope: use `rag_agent` and `web_search_agent` in parallel for factual "
            "or multi-hop questions so internal and external evidence are cross-checked."
        )
    elif external:
        rules.append(
            "External evidence scope: use `web_search_agent` for factual or entity lookup."
        )
    return "## Context Policy\n" + "\n".join(f"- {rule}" for rule in rules)


__all__ = ["render_context_policy"]
