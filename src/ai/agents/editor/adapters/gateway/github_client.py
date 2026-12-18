"""Linked GitHub repository status, file listing, file reading, and push REST client."""

from __future__ import annotations

from typing import Any

from ai.agents.editor.adapters.gateway.contracts import EditorGatewayError, EditorScope
from ai.agents.editor.adapters.gateway.scope_routes import (
    encoded_page_id,
    require_page_id,
)
from ai.shared.gateway.transport import BackendTransport


class EditorGitHubSyncClient:
    """Client handling `/api/v1/integrations/github/pages/...` OAuth sync endpoints."""

    def __init__(self, transport: BackendTransport) -> None:
        self._transport = transport

    async def get_github_link(self, scope: EditorScope) -> dict[str, Any]:
        page_id = encoded_page_id(scope)
        raw = await self._transport.request(
            "GET",
            f"/api/v1/integrations/github/pages/{page_id}",
        )
        return raw if isinstance(raw, dict) else {"result": raw}

    async def list_github_files(
        self,
        scope: EditorScope,
        *,
        branch: str | None = None,
    ) -> dict[str, Any]:
        page_id = encoded_page_id(scope)
        params: dict[str, Any] = {}
        if branch and branch.strip():
            params["branch"] = branch.strip()
        raw = await self._transport.request(
            "GET",
            f"/api/v1/integrations/github/pages/{page_id}/files",
            params=params or None,
        )
        return raw if isinstance(raw, dict) else {"result": raw}

    async def read_github_file(
        self,
        scope: EditorScope,
        *,
        path: str,
        ref: str | None = None,
    ) -> dict[str, Any]:
        page_id = encoded_page_id(scope)
        clean_path = path.strip().lstrip("/")
        if not clean_path:
            raise EditorGatewayError(400, "read_github_file requires a non-empty path")
        params: dict[str, Any] = {"path": clean_path}
        if ref and ref.strip():
            params["ref"] = ref.strip()
        raw = await self._transport.request(
            "GET",
            f"/api/v1/integrations/github/pages/{page_id}/file",
            params=params,
        )
        return raw if isinstance(raw, dict) else {"result": raw}

    async def push_to_github(
        self,
        scope: EditorScope,
        *,
        commit_message: str,
        branch: str | None = None,
    ) -> dict[str, Any]:
        raw_page_id = require_page_id(scope)
        clean_msg = commit_message.strip()
        if not clean_msg:
            raise EditorGatewayError(400, "push_to_github requires a non-empty commit_message")
        body: dict[str, Any] = {
            "pageId": raw_page_id,
            "commitMessage": clean_msg,
        }
        if branch and branch.strip():
            body["branch"] = branch.strip()
        raw = await self._transport.request(
            "POST",
            "/api/v1/integrations/github/pages/push",
            json_body=body,
        )
        return raw if isinstance(raw, dict) else {"result": raw}


__all__ = ["EditorGitHubSyncClient"]
