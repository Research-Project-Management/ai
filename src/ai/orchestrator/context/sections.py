"""Request-context prompt section renderers for the Supervisor prompt."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ai.shared.contracts.sources import AttachedSource, parse_attached_sources

ContextSectionRenderer = Callable[[Mapping[str, Any]], list[str]]


def format_attached_source_line(src: AttachedSource) -> str:
    """Format one attached Library or uploaded source entry for the Supervisor prompt."""
    label = src.title or src.item_id or src.effective_source_id or "Untitled"
    if src.kind in ("library", "paper"):
        if src.indexed:
            status = "full-text indexed"
        elif src.has_pdf or src.file_id:
            status = "PDF auto-indexable"
        else:
            status = "metadata/notes only"
        item_ref = src.item_id or "none"
        sid_ref = src.effective_source_id or "none"
        return f'  - [library] "{label}" (item_id={item_ref}, status={status}, source_id={sid_ref})'
    sid_ref = src.effective_source_id or "none"
    return f'  - [upload] "{label}" (source_id={sid_ref})'


def _as_seq(value: Any) -> Sequence[Any] | None:
    if isinstance(value, Sequence) and not isinstance(value, str | bytes) and value:
        return value
    return None


def render_attached_sources(request_context: Mapping[str, Any]) -> list[str]:
    """Render attached Library papers, uploaded PDFs, and extra workspace document IDs."""
    lines: list[str] = []
    attached = parse_attached_sources(request_context.get("attached_sources"))
    if attached:
        lines.append("- Attached context sources:")
        lines.extend(format_attached_source_line(src) for src in attached)
        lines.append(
            "  Routing: Optional resources—delegate only when needed: `rag_agent` for "
            "`full-text indexed`/`PDF auto-indexable`/uploads; `library_agent` (pass `item_id`) "
            "for `metadata/notes only` (`get_item`), citations, notes, or tags; read first with "
            '`"needs_followup": true` before downstream `project_agent`/`editor_agent` actions. '
            "When the user deictically refers to the current attached document or file, resolve "
            "it strictly to the attached source(s) above—never carry over unrelated document "
            "topics from earlier conversation turns."
        )

    covered_ids = {
        value
        for src in attached
        for value in (src.effective_source_id, src.item_id, src.file_id)
        if value
    }
    doc_ids = _as_seq(request_context.get("document_ids"))
    if doc_ids is not None:
        extra_docs = [s for d in doc_ids if (s := str(d).strip()) and s not in covered_ids]
        if extra_docs:
            joined = ", ".join(extra_docs)
            lines.append(
                f"- Attached space document_ids: [{joined}] "
                "(delegate factual, domain, or document questions to `rag_agent` so attached "
                "workspace evidence is verified; skip only for casual greetings/chit-chat)"
            )
    return lines


def render_project_context(request_context: Mapping[str, Any]) -> list[str]:
    """Render active project ID (or Personal scope) and Kanban/Page delegation guidance."""
    project_id = str(request_context.get("project_id") or "").strip()
    if not project_id:
        return [
            (
                "- Active scope: Personal (no project_id selected). Flux work items belong to a "
                "Project: ALWAYS delegate task/work-item/project requests to `project_agent` "
                "(it can read personal tasks via `get_my_work_items` or call `list_projects` to "
                "ask which Project to target)—NEVER answer task-creation requests in `direct` mode."
            )
        ]
    return [
        (
            f"- Active project_id: {project_id} "
            "(Kanban/tasks/members/analytics -> `project_agent`; new Pages/articles -> "
            '`editor_agent`; use `"needs_followup": true` when chaining with `rag_agent`/`editor_agent`.)'
        )
    ]


def render_editor_context(request_context: Mapping[str, Any]) -> list[str]:
    """Render active LaTeX editor file, cursor, selection, and compile-error cues."""
    lines: list[str] = []
    page_id = str(request_context.get("page_id") or "").strip()
    filename = str(
        request_context.get("active_file_path") or request_context.get("filename") or ""
    ).strip()
    has_file_content = bool(str(request_context.get("file_content") or "").strip())
    has_selection = bool(str(request_context.get("selection") or "").strip())
    has_compile_errors = bool(request_context.get("compile_errors"))

    if page_id:
        lines.append(f"- Active space page_id: {page_id}")
    if filename or has_file_content or has_selection or has_compile_errors or page_id:
        editor_cues: list[str] = []
        if filename:
            editor_cues.append(f"file={filename}")
        if request_context.get("cursor_line") is not None:
            editor_cues.append(f"cursor_line={request_context['cursor_line']}")
        if has_selection:
            editor_cues.append("has_selection=true")
        if has_compile_errors:
            editor_cues.append("has_compile_errors=true")
        cue_summary = ", ".join(editor_cues) if editor_cues else "active page"
        lines.append(
            f"- Active LaTeX editor context ({cue_summary}): "
            "Route LaTeX edits, compile fixes, drafting, explanation, structure/citation audits, "
            "review comments, and `.tex`/`.bib` checks to `editor_agent`. Run prerequisite PDF/ref "
            "lookups (`rag_agent`/`library_agent`/`web_search_agent`) or gap scans (`editor_agent` "
            'first) with `"needs_followup": true`.'
        )
    return lines


def render_experiments_context(request_context: Mapping[str, Any]) -> list[str]:
    """Render active Experiments workspace module, group, and run selection cues."""
    active_mod = str(request_context.get("active_module") or "").strip().lower()
    exp_raw = request_context.get("experiments")
    exp_map = exp_raw if isinstance(exp_raw, Mapping) else {}
    cues: list[str] = []
    if exp_map.get("active_view"):
        cues.append(f"view={exp_map['active_view']}")
    if exp_map.get("selected_group_id"):
        cues.append(f"selected_group_id={exp_map['selected_group_id']}")
    if exp_map.get("active_run_id"):
        cues.append(f"active_run_id={exp_map['active_run_id']}")
    sel_runs = _as_seq(exp_map.get("selected_run_ids"))
    if sel_runs is not None:
        cues.append(f"selected_run_ids={list(sel_runs)[:8]}")
    if active_mod not in {"experiment", "experiments"} and not cues:
        return []
    cue_summary = ", ".join(cues) if cues else "active_module=experiments"
    return [
        (
            f"- Active Experiments workspace context ({cue_summary}): "
            "Route experiment group tracking, run queries/logs/metrics, multi-seed Welford/TOST/"
            "Rliable statistical comparisons, LaTeX results table/figure/macro exports & page "
            "sync, versioned artifacts, protocols, sweeps, and reproducibility capsules to "
            '`experiment_agent` (use `"needs_followup": true` when chaining with `editor_agent`, '
            "`library_agent`, `rag_agent`, or `project_agent`)."
        )
    ]


def render_external_scope(request_context: Mapping[str, Any]) -> list[str]:
    """Render domain filters, target URLs, client sources, and search mode cues."""
    allowed = _as_seq(
        request_context.get("allowed_domains") or request_context.get("include_domains")
    )
    blocked = _as_seq(
        request_context.get("blocked_domains") or request_context.get("exclude_domains")
    )
    target_urls = _as_seq(request_context.get("target_urls") or request_context.get("urls"))
    ext_sources = _as_seq(
        request_context.get("external_sources") or request_context.get("client_sources")
    )
    search_mode = str(request_context.get("search_mode") or "").strip()

    ext_signals: list[str] = []
    if allowed is not None:
        ext_signals.append(f"allowed_domains={list(allowed)}")
    if blocked is not None:
        ext_signals.append(f"blocked_domains={list(blocked)}")
    if target_urls is not None:
        ext_signals.append(f"target_urls={list(target_urls)}")
    if ext_sources is not None:
        ext_signals.append(f"external_sources={len(ext_sources)}")
    if search_mode:
        ext_signals.append(f"search_mode={search_mode}")

    if not ext_signals:
        return []
    has_workspace_docs = bool(
        parse_attached_sources(request_context.get("attached_sources"))
        or _as_seq(request_context.get("document_ids"))
    )
    if has_workspace_docs:
        return [
            (
                f"- External search/fetch scope ({'; '.join(ext_signals)}): "
                "Dual internal + external evidence scope is active—for factual, entity, or "
                "multi-hop questions, dispatch BOTH `rag_agent` and `web_search_agent` in "
                "parallel so workspace documents and external sources are cross-checked "
                "(NEVER answer factual questions from memory in `direct` mode)."
            )
        ]
    return [
        (
            f"- External search/fetch scope ({'; '.join(ext_signals)}): "
            "Delegate factual or entity questions to `web_search_agent` rather than answering "
            "from memory in `direct` mode."
        )
    ]


def render_space_memory(request_context: Mapping[str, Any]) -> list[str]:
    """Render persistent per-space user preferences sorted by key for KV-cache stability."""
    ws_memory = request_context.get("workspace_memory")
    if not (isinstance(ws_memory, Mapping) and ws_memory):
        return []
    mem_parts: list[str] = []
    for k, v in sorted(ws_memory.items(), key=lambda kv: str(kv[0]))[:12]:
        if isinstance(v, Mapping):
            ordered = {sk: v[sk] for sk in sorted(v, key=str)}
            mem_parts.append(f"{k}={ordered}")
        elif isinstance(v, str) and v.strip():
            mem_parts.append(f"{k}={v.strip()}")
    if not mem_parts:
        return []
    return [f"- Persistent space preferences: {'; '.join(mem_parts)}"]


DEFAULT_CONTEXT_SECTIONS: tuple[ContextSectionRenderer, ...] = (
    render_attached_sources,
    render_project_context,
    render_editor_context,
    render_experiments_context,
    render_external_scope,
    render_space_memory,
)


def render_request_context(
    request_context: Mapping[str, Any] | None,
    *,
    sections: Sequence[ContextSectionRenderer] = DEFAULT_CONTEXT_SECTIONS,
) -> str:
    """Format active request context into the Supervisor `## Active Request Context` block."""
    if not request_context:
        return ""
    lines: list[str] = []
    for section in sections:
        lines.extend(section(request_context))
    if not lines:
        return ""
    return "## Active Request Context\n" + "\n".join(lines) + "\n\n"


__all__ = [
    "DEFAULT_CONTEXT_SECTIONS",
    "ContextSectionRenderer",
    "format_attached_source_line",
    "render_attached_sources",
    "render_editor_context",
    "render_experiments_context",
    "render_external_scope",
    "render_project_context",
    "render_request_context",
    "render_space_memory",
]
