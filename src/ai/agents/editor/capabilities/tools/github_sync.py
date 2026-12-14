"""GitHub repository sync status (read) and HITL-gated commit/push (write) tools."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ai.agents.editor.adapters.gateway.contracts import EditorGitHubGateway
from ai.agents.editor.capabilities.tools.contracts import (
    EditorToolResult,
    EditorToolRuntime,
    EditorToolSpec,
)


class GetGitHubStatusArgs(BaseModel):
    """No arguments required; inspects the active page's GitHub link status."""


class ListGitHubFilesArgs(BaseModel):
    branch: str | None = Field(
        default=None,
        description="Optional branch override; omit to use the linked repository's configured branch.",
    )


class PushToGitHubArgs(BaseModel):
    commit_message: str = Field(
        ...,
        min_length=1,
        max_length=300,
        description="Concise, meaningful Git commit message describing the saved changes.",
    )
    branch: str | None = Field(
        default=None,
        description=(
            "Target Git branch (defaults to the linked repository's configured branch if omitted)."
        ),
    )
    repo_full_name: str | None = Field(
        default=None,
        description=(
            "Linked GitHub repository (`owner/repo`) from `get_github_status`, shown in the "
            "user confirmation card."
        ),
    )


async def handle_get_github_status(
    runtime: EditorToolRuntime,
    args: GetGitHubStatusArgs,
) -> EditorToolResult:
    del args
    if not isinstance(runtime.gateway, EditorGitHubGateway):
        return EditorToolResult(
            tool="get_github_status",
            status="error",
            error="GitHub integration is not available in the active editor gateway.",
        )

    status_data = await runtime.gateway.get_github_link(runtime.scope)
    return EditorToolResult(tool="get_github_status", status="ok", data=status_data)


async def handle_list_github_files(
    runtime: EditorToolRuntime,
    args: ListGitHubFilesArgs,
) -> EditorToolResult:
    if not isinstance(runtime.gateway, EditorGitHubGateway):
        return EditorToolResult(
            tool="list_github_files",
            status="error",
            error="GitHub integration is not available in the active editor gateway.",
        )

    listing = await runtime.gateway.list_github_files(runtime.scope, branch=args.branch)
    return EditorToolResult(tool="list_github_files", status="ok", data=listing)


async def handle_push_to_github(
    runtime: EditorToolRuntime,
    args: PushToGitHubArgs,
) -> EditorToolResult:
    if not isinstance(runtime.gateway, EditorGitHubGateway):
        return EditorToolResult(
            tool="push_to_github",
            status="error",
            error="GitHub integration is not available in the active editor gateway.",
        )

    result = await runtime.gateway.push_to_github(
        runtime.scope,
        commit_message=args.commit_message,
        branch=args.branch,
    )
    return EditorToolResult(tool="push_to_github", status="ok", data=result)


def _confirm_push_to_github(args: dict[str, Any]) -> str:
    repo = str(args.get("repo_full_name") or "").strip()
    branch = str(args.get("branch") or "").strip()
    msg = str(args.get("commit_message") or "").strip()
    target = repo if repo else "linked GitHub repository"
    if branch:
        target = f"{target} ({branch})"
    return f'Push saved page files to `{target}` with commit message: "{msg}"'


def build_github_sync_tools() -> tuple[EditorToolSpec, ...]:
    """Build read-only GitHub link status tool and HITL-gated commit/push tool."""
    return (
        EditorToolSpec(
            name="get_github_status",
            description=(
                "Read-only: check whether the active page is linked to a GitHub repository "
                "(returns connection status, `repoFullName`, `branch`, and `lastSyncedAt`)."
            ),
            args_schema=GetGitHubStatusArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_get_github_status,
        ),
        EditorToolSpec(
            name="list_github_files",
            description=(
                "Read-only: list all files in the GitHub repository linked to the active page "
                "(supports private repos via user's connected GitHub OAuth). Use this to discover "
                "experiment result files (e.g., .csv, .tsv, .json) before calling "
                "`insert_results_table`."
            ),
            args_schema=ListGitHubFilesArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_list_github_files,
        ),
        EditorToolSpec(
            name="push_to_github",
            description=(
                "HITL-gated write: commit and push the active page's saved files to its linked "
                "GitHub repository. ALWAYS requires explicit user approval."
            ),
            args_schema=PushToGitHubArgs,
            risk_tier="write",
            idempotent=False,
            handler=handle_push_to_github,
            describe_confirmation=_confirm_push_to_github,
        ),
    )
