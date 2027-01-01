"""Business ownership rules derived from the canonical turn context."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ai.shared.contracts.identity.space import read_space_identity
from ai.shared.contracts.sources import parse_attached_sources


def render_ownership_policy(context: Mapping[str, Any] | None) -> str:
    """Render the single business ownership policy used by the Supervisor.

    This module owns the mapping from active business scope/capability to the
    responsible specialist. Prompting only renders the result; it does not
    decide ownership.
    """

    if not context:
        return ""

    rules: list[str] = []
    attached = parse_attached_sources(context.get("attached_sources"))
    document_ids = context.get("document_ids")
    has_documents = bool(attached or (isinstance(document_ids, (list, tuple)) and document_ids))
    if has_documents:
        rules.append(
            "Attached space evidence: use `rag_agent` for indexed/uploaded content and "
            "`library_agent` for metadata, citations, notes, or tags. Resolve deictic references "
            "only against the currently attached sources."
        )

    identity = read_space_identity(context)
    if identity is not None and identity.space_type == "project":
        rules.append(
            "Active project ownership: route Kanban, members, milestones, and analytics to "
            "`project_agent`; route Pages, articles, and files to `editor_agent`."
        )
    elif identity is not None and identity.space_type == "personal":
        rules.append(
            "Personal Space ownership: route work-item and project operations to `project_agent`; "
            "do not create project work in answer mode."
        )
    else:
        rules.append("No verified Space scope is available; do not execute scoped mutations.")

    if context.get("page_id") or context.get("active_file_path"):
        rules.append(
            "Editor ownership: route LaTeX, document, citation, compile, and file operations to "
            "`editor_agent`; use prerequisite evidence agents before dependent edits."
        )

    active_module = str(context.get("active_module") or "").strip().lower()
    if active_module == "projects":
        rules.append(
            "Active Projects view: use `project_agent` for work items, milestones, members, "
            "and project analytics. A request about a paper, run, or page belongs to its "
            "specialist even when the user is viewing Projects."
        )
    elif active_module == "library":
        rules.append(
            "Active Library view: use `library_agent` for items, metadata, notes, "
            "collections, and citations. Send document full-text reading to `rag_agent`; "
            "a requested project, experiment, or page action belongs to its specialist."
        )
    elif active_module == "writing":
        rules.append(
            "Active Writing view: use `editor_agent` for pages, LaTeX, citations, and "
            "proposed edits. Retrieve cited evidence before dependent writing; a requested "
            "project or experiment action belongs to its specialist."
        )
    elif active_module == "experiments" or isinstance(context.get("experiments"), Mapping):
        rules.append(
            "Experiment ownership: route runs, metrics, statistical analysis, reproducibility, "
            "and experiment assets to `experiment_agent`. A requested paper, project, or page "
            "action belongs to its specialist."
        )

    external = any(
        context.get(key)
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
        rules.append("External evidence scope: use `web_search_agent` for factual or entity lookup.")

    return "## Business Ownership\n" + "\n".join(f"- {rule}" for rule in rules)


__all__ = ["render_ownership_policy"]
