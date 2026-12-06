"""Data source resolvers for `insert_experiment_table` (Flux Runs, Page VFS, and GitHub)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ai.agents.editor.gateway.contracts import (
    EditorExperimentRunsGateway,
    EditorGatewayError,
    EditorGitHubGateway,
)
from ai.agents.editor.github.client import HttpGitHubArtifactClient, _detect_format
from ai.agents.editor.github.contracts import (
    GitHubArtifactContent,
    GitHubArtifactError,
    GitHubArtifactGateway,
)
from ai.agents.editor.tabular.builder import escape_latex_text, render_latex_booktabs
from ai.agents.editor.tabular.contracts import TableStyleOptions, TabularMatrix
from ai.agents.editor.tabular.parser import TabularDataParser
from ai.agents.editor.tools.contracts import CachedFile, EditorToolRuntime
from ai.agents.editor.tools.file_ops import resolve_and_cache_file


@dataclass(frozen=True)
class ResolvedTablePayload:
    """Normalized table LaTeX, patch metadata, and provenance across all table data sources."""

    table_latex: str
    title: str
    rationale: str
    provenance_dst: str
    rows_count: int
    metrics_count: int
    artifact: dict[str, str] | None = None
    artifacts: list[dict[str, str]] = field(default_factory=list)
    extra_data: dict[str, Any] = field(default_factory=dict)


def _count_header_metrics(latex: str, explicit_keys: Sequence[str]) -> int:
    clean = [k.strip() for k in explicit_keys if k.strip()]
    if clean:
        return len(clean)
    for line in latex.splitlines():
        if " & " in line and line.rstrip().endswith("\\\\"):
            return max(0, line.count("&"))
    return 0


async def resolve_runs_table_payload(
    runtime: EditorToolRuntime,
    *,
    run_ids: Sequence[str],
    metric_keys: Sequence[str],
    caption: str,
    label: str,
) -> tuple[ResolvedTablePayload | None, str | None]:
    """Export Flux Experiment Runs directly via Backend `/experiment-runs/export-latex`."""
    if not isinstance(runtime.gateway, EditorExperimentRunsGateway):
        return None, "Experiment Run LaTeX export is unavailable on the active Editor gateway."
    try:
        raw = await runtime.gateway.export_experiment_runs_latex(
            runtime.scope,
            run_ids=run_ids,
            metric_keys=metric_keys,
            style="booktabs",
            caption=caption,
            label=label,
            highlight_best=True,
        )
    except EditorGatewayError as exc:
        # Surface Backend Experiment Runs export failure cleanly to the planner.
        return None, f"Failed to export Experiment Runs LaTeX table: {exc.detail}"

    latex = str(raw.get("latex") or "").strip() if isinstance(raw, dict) else ""
    if not latex:
        return None, "Experiment Runs export returned empty LaTeX table output."
    run_count_raw = raw.get("runCount") if isinstance(raw, dict) else None
    rows_count = int(run_count_raw) if isinstance(run_count_raw, int) else len(run_ids)
    joined = ",".join(run_ids)
    return (
        ResolvedTablePayload(
            table_latex=latex,
            title=f"Insert experiment table from {len(run_ids)} Flux run(s) ({label})",
            rationale=f"Exported booktabs table from Flux Experiment Runs ({', '.join(run_ids[:4])})",
            provenance_dst=f"experiment-runs:{runtime.scope.space_id}:{joined}",
            rows_count=rows_count,
            metrics_count=_count_header_metrics(latex, metric_keys),
            extra_data={"run_ids": list(run_ids)},
        ),
        None,
    )


async def _get_linked_repo(runtime: EditorToolRuntime) -> tuple[str, str] | None:
    if not isinstance(runtime.gateway, EditorGitHubGateway):
        return None
    try:
        status = await runtime.gateway.get_github_link(runtime.scope)
    except EditorGatewayError:
        # Link lookup probe failed; treat page as unlinked so VFS or explicit repo can run.
        return None
    link = status.get("link") if isinstance(status, dict) else None
    if not isinstance(link, dict):
        return None
    repo_name = str(link.get("repoFullName") or "").strip()
    if not repo_name:
        return None
    branch = str(link.get("branch") or "").strip() or "main"
    return repo_name, branch


async def _fetch_linked_github_artifacts(
    runtime: EditorToolRuntime,
    *,
    paths: Sequence[str],
    ref: str | None,
) -> tuple[list[GitHubArtifactContent] | None, str | None]:
    if not isinstance(runtime.gateway, EditorGitHubGateway):
        return None, "GitHub link gateway is unavailable."
    artifacts: list[GitHubArtifactContent] = []
    for file_path in paths:
        try:
            raw = await runtime.gateway.read_github_file(
                runtime.scope,
                path=file_path,
                ref=ref,
            )
        except EditorGatewayError as exc:
            # Surface Backend OAuth/404 file read failure cleanly to the tool caller.
            return None, f"Failed to read linked GitHub file '{file_path}': {exc.detail}"
        content = str(raw.get("content") or "")
        repo = str(raw.get("repoFullName") or "").strip()
        resolved_path = str(raw.get("path") or file_path).strip()
        commit_sha = str(raw.get("commitSha") or raw.get("branch") or "main").strip()
        url = str(raw.get("url") or "").strip()
        if not content or not repo:
            return None, f"Linked GitHub file '{file_path}' returned empty content."
        artifacts.append(
            GitHubArtifactContent(
                repo=repo,
                path=resolved_path,
                ref=str(raw.get("branch") or ref or "main"),
                commit_sha=commit_sha,
                content=content,
                format=_detect_format(resolved_path, content),
                url=url,
            )
        )
    return artifacts, None


async def _try_load_vfs_files(
    runtime: EditorToolRuntime,
    paths: Sequence[str],
) -> list[CachedFile] | None:
    loaded: list[CachedFile] = []
    for path in paths:
        try:
            cached, err = await resolve_and_cache_file(runtime, file_path=path)
        except EditorGatewayError:
            # Optional Pages VFS probe when no GitHub repo is linked; return None on VFS miss.
            return None
        if err or cached is None or not cached.content.strip():
            return None
        loaded.append(cached)
    return loaded


def _parse_pooled_matrix(
    sources: Sequence[tuple[str, Any]],
    *,
    precision: int,
) -> tuple[TabularMatrix | None, str | None]:
    parser = TabularDataParser(precision=precision)
    try:
        matrix = parser.parse_sources(sources)
    except ValueError as exc:
        # Catch malformed JSON/CSV syntax errors and surface a readable tool error.
        return None, f"Failed to parse tabular data: {exc}"
    if not matrix.rows or not matrix.headers:
        return None, "Failed to parse any tabular rows/headers from the specified file(s)."
    return matrix, None


def _render_github_payload(
    artifacts: Sequence[GitHubArtifactContent],
    matrix: TabularMatrix,
    *,
    caption: str,
    label: str,
    precision: int,
) -> ResolvedTablePayload:
    first = artifacts[0]
    safe_repo = escape_latex_text(first.repo)
    safe_sha = escape_latex_text(first.commit_sha[:7])
    notes = (
        f"Generated from GitHub repository \\texttt{{{safe_repo}}} at commit \\texttt{{{safe_sha}}}."
        if len(artifacts) == 1
        else (
            f"Pooled across {len(artifacts)} files from GitHub repository "
            f"\\texttt{{{safe_repo}}} at commit \\texttt{{{safe_sha}}}."
        )
    )
    latex = render_latex_booktabs(
        matrix,
        TableStyleOptions(caption=caption, label=label, precision=precision, notes=notes),
    )
    artifact_dicts = [
        {"repo": a.repo, "path": a.path, "commit_sha": a.commit_sha, "url": a.url}
        for a in artifacts
    ]
    joined_paths = ", ".join(a.path for a in artifacts)
    return ResolvedTablePayload(
        table_latex=latex,
        title=f"Insert experiment table from {first.repo} ({label})",
        rationale=(
            f"Automated table synthesis from {first.repo}/{joined_paths} "
            f"at commit {first.commit_sha[:7]}"
        ),
        provenance_dst=f"github:{first.repo}@{first.commit_sha}:{','.join(a.path for a in artifacts)}",
        rows_count=len(matrix.rows),
        metrics_count=len(matrix.headers) - 1,
        artifact=artifact_dicts[0],
        artifacts=artifact_dicts,
    )


async def resolve_file_table_payload(
    runtime: EditorToolRuntime,
    *,
    paths: Sequence[str],
    repo: str | None,
    ref: str | None,
    caption: str,
    label: str,
    precision: int,
    artifact_client: GitHubArtifactGateway | None,
) -> tuple[ResolvedTablePayload | None, str | None]:
    """Load single or multi-seed CSV/TSV/JSON files from Linked GitHub, Page VFS, or public GitHub."""
    requested_repo = (repo or "").strip()
    requested_ref = (ref or "").strip() or None
    use_default_client = artifact_client is None or isinstance(
        artifact_client, HttpGitHubArtifactClient
    )
    linked = await _get_linked_repo(runtime) if use_default_client else None

    if linked is not None and (not requested_repo or linked[0].lower() == requested_repo.lower()):
        artifacts, linked_err = await _fetch_linked_github_artifacts(
            runtime, paths=paths, ref=requested_ref
        )
        if artifacts is not None and not linked_err:
            matrix, parse_err = _parse_pooled_matrix(
                [(a.content, a.format) for a in artifacts], precision=precision
            )
            if parse_err or matrix is None:
                return None, parse_err
            return (
                _render_github_payload(
                    artifacts, matrix, caption=caption, label=label, precision=precision
                ),
                None,
            )
        if requested_repo or await _try_load_vfs_files(runtime, paths) is None:
            return None, linked_err or "Failed to load linked GitHub experiment files."
        linked = None

    if not requested_repo and linked is None:
        vfs_files = await _try_load_vfs_files(runtime, paths)
        if vfs_files is not None:
            sources = [
                (vf.content, _detect_format(vf.file_path, vf.content)) for vf in vfs_files
            ]
            matrix, parse_err = _parse_pooled_matrix(sources, precision=precision)
            if parse_err or matrix is None:
                return None, parse_err
            vfs_paths = [vf.file_path for vf in vfs_files]
            safe_paths = escape_latex_text(", ".join(vfs_paths))
            notes = f"Generated from page data file \\texttt{{{safe_paths}}}."
            latex = render_latex_booktabs(
                matrix,
                TableStyleOptions(caption=caption, label=label, precision=precision, notes=notes),
            )
            joined = ",".join(vfs_paths)
            return (
                ResolvedTablePayload(
                    table_latex=latex,
                    title=f"Insert experiment table from {vfs_paths[0]} ({label})",
                    rationale=f"Automated table synthesis from Page VFS file(s): {', '.join(vfs_paths)}",
                    provenance_dst=f"page-vfs:{runtime.scope.page_id or 'active'}:{joined}",
                    rows_count=len(matrix.rows),
                    metrics_count=len(matrix.headers) - 1,
                    extra_data={"source": {"type": "page_vfs", "paths": vfs_paths}},
                ),
                None,
            )
        return (
            None,
            "This page is not linked to a GitHub repository and the data file was not found in "
            "Page files. Link a repository in Editor Settings -> GitHub, upload the CSV/TSV/JSON "
            "into Page files, pass `run_ids`, or specify `repo` ('owner/repo').",
        )

    resolved_repo = requested_repo or (linked[0] if linked else "")
    resolved_ref = requested_ref or (linked[1] if linked else "main")
    client = artifact_client or HttpGitHubArtifactClient()
    gh_artifacts: list[GitHubArtifactContent] = []
    for file_path in paths:
        try:
            art = await client.fetch_artifact(
                repo=resolved_repo,
                path=file_path,
                ref=resolved_ref,
            )
        except GitHubArtifactError as exc:
            # Convert upstream GitHub fetch error into a structured tool failure string.
            return None, f"Failed to fetch GitHub artifact '{file_path}': {exc.message}"
        gh_artifacts.append(art)

    matrix, parse_err = _parse_pooled_matrix(
        [(a.content, a.format) for a in gh_artifacts], precision=precision
    )
    if parse_err or matrix is None:
        return None, parse_err
    return (
        _render_github_payload(
            gh_artifacts, matrix, caption=caption, label=label, precision=precision
        ),
        None,
    )
