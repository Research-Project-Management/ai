"""External entrypoint for `editor_agent`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.agents.editor.capabilities.tools.application import EditorApplication
from ai.agents.editor.manifest import AGENT_CAPABILITIES, AGENT_DESCRIPTION, AGENT_NAME
from ai.agents.editor.workflow.contracts import EditorAgentConfig
from ai.agents.editor.workflow.graph import build_editor_subgraph
from ai.shared.agent_runtime.entrypoint import build_tool_agent_entrypoint
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.hooks import ToolHook
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.factory import ChatRunnable
from ai.shared.workflow.turn import extract_peer_findings


def _extract_provenance_artifacts(observations: Sequence[Any]) -> list[dict[str, str]]:
    """Collect verified GitHub experiment artifact provenance from successful table insertions."""
    items: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for obs in observations:
        if not isinstance(obs, dict):
            continue
        if obs.get("tool") != "insert_results_table" or obs.get("status") != "ok":
            continue
        data = obs.get("data")
        if not isinstance(data, dict):
            continue
        raw_entries: list[Any] = []
        if isinstance(data.get("artifacts"), list):
            raw_entries.extend(data["artifacts"])
        elif isinstance(data.get("artifact"), dict):
            raw_entries.append(data["artifact"])
        for artifact in raw_entries:
            if not isinstance(artifact, dict):
                continue
            repo = str(artifact.get("repo") or "").strip()
            path = str(artifact.get("path") or "").strip()
            commit_sha = str(artifact.get("commit_sha") or "").strip()
            url = str(artifact.get("url") or "").strip()
            if not (repo and path and commit_sha and url):
                continue
            key = (repo, path, commit_sha)
            if key in seen:
                continue
            seen.add(key)
            items.append(
                {
                    "repo": repo,
                    "path": path,
                    "commit_sha": commit_sha,
                    "url": url,
                }
            )
    return items


def build_editor_agent_definition(
    llm: ChatRunnable,
    app: EditorApplication,
    *,
    config: EditorAgentConfig | None = None,
    hooks: Sequence[ToolHook] = (),
) -> AgentDefinition:
    """Build the pluggable `editor_agent` definition with anchor-verified LaTeX patching."""
    cfg = config or EditorAgentConfig()
    subgraph = build_editor_subgraph(
        llm,
        app,
        config=cfg,
        hooks=hooks,
    )

    def _extra_state(
        state: WorkflowState, context: dict[str, Any], configurable: dict[str, Any]
    ) -> dict[str, Any]:
        page_id = str(
            configurable.get("page_id")
            or context.get("page_id")
            or state.get("page_id")
            or ""
        ).strip()
        raw_ctx = {
            **context,
            **({"page_id": page_id} if page_id else {}),
        }
        return {
            "peer_findings": extract_peer_findings(
                state, exclude_agent="editor_agent", include_citations=True
            ),
            "page_id": page_id,
            "raw_editor_context": raw_ctx,
            "patches": [],
        }

    def _extra_artifacts(result: Mapping[str, Any]) -> dict[str, Any]:
        provenance = _extract_provenance_artifacts(result.get("observations") or ())
        page_id = str(result.get("page_id") or "").strip()
        return {
            "editor_patches": list(result.get("patches") or ()),
            **({"page_id": page_id} if page_id else {}),
            **({"provenance": provenance} if provenance else {}),
        }

    return build_tool_agent_entrypoint(
        name=AGENT_NAME,
        description=AGENT_DESCRIPTION,
        capabilities=AGENT_CAPABILITIES,
        timeout_seconds=cfg.timeout_seconds,
        workflow=subgraph,
        empty_query_message="Yêu cầu chỉnh sửa LaTeX đang trống.",
        build_extra_state=_extra_state,
        build_extra_artifacts=_extra_artifacts,
    )
