"""Routing policy enforcing `editor_agent` for active-editor edit and GitHub sync turns."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Final

from ai.orchestrator.contracts import AgentName, AgentTaskAssignment, RoutingDecision
from ai.orchestrator.policies.contracts import PolicyContext
from ai.orchestrator.policies.web_scope import has_external_web_scope

_ACTIVE_EDITOR_MUTATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:apply|insert|replace|rewrite|polish|fix|patch|edit|append|integrate|update|push|commit|github)\b"
    r"|(?<!cách\s)áp\s*dụng|sửa\s*(?:nội\s*dung|vào|bài|đoạn|câu|dòng|lỗi|lại|giúp|đi)|chỉnh\s*sửa"
    r"|chèn\s*vào|thay\s*thế|cập\s*nhật\s*(?:vào|bài|nội\s*dung|tài\s*liệu)"
    r"|viết\s*(?:tiếp|thêm)\s*vào|viết\s*lại"
    r"|xóa\s*(?:đoạn|câu|dòng|phần|nội\s*dung)"
    r"|thêm\s*(?:đoạn|phần|câu|vào|bảng)|rút\s*gọn"
    r"|đưa\s*(?:nội\s*dung|đoạn\s*này|nó\s+vào|vào))",
    re.IGNORECASE,
)
_CONCEPTUAL_QUESTION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:how\s+(?:do|can|to|would|should)\s+(?:i|we|you)|what\s+(?:is|are|does)"
    r"|why\s+(?:is|are|do|does)|explain)\b"
    r"|tại\s*sao|vì\s*sao|là\s*gì|cách\s*áp\s*dụng|giải\s*thích(?:\s+cho|\s+về|\s+ý\s*nghĩa)?)",
    re.IGNORECASE,
)
_EXPLICIT_DOC_EDIT_TARGET_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:in|into|to)\s+(?:the\s+)?(?:document|page|file|paper|section|abstract|\w+\.tex)\b"
    r"|vào\s*(?:bài|file|tài\s*liệu|trang|phần)|trong\s*(?:bài|file|\w+\.tex))",
    re.IGNORECASE,
)


def _has_active_editor_context(request_context: Mapping[str, Any] | None) -> bool:
    if not isinstance(request_context, Mapping):
        return False
    return any(
        bool(str(request_context.get(key) or "").strip())
        for key in ("page_id", "active_file_id", "active_file_path", "file_content", "selection")
    )


class ActiveEditorEditPolicy:
    """Enforces `editor_agent` when user asks to edit/insert into an active page (round 1 or post-RAG)."""

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision:
        mistaken_web_only = (
            decision.mode == "delegate"
            and bool(decision.targets)
            and all(t.agent == AgentName.WEB_SEARCH for t in decision.targets)
            and not has_external_web_scope(ctx.request_context)
        )
        if (
            (ctx.intent_hint or "").strip() == "direct"
            or (decision.mode not in ("direct", "synthesize") and not mistaken_web_only)
            or AgentName.EDITOR not in ctx.registry.names
            or not _has_active_editor_context(ctx.request_context)
            or any(out.agent == AgentName.EDITOR for out in ctx.prior_outputs)
        ):
            return decision
        query = (ctx.query or "").strip()
        if not query or not _ACTIVE_EDITOR_MUTATION_RE.search(query):
            return decision
        if _CONCEPTUAL_QUESTION_RE.search(query) and not _EXPLICIT_DOC_EDIT_TARGET_RE.search(query):
            return decision
        return RoutingDecision(
            mode="delegate",
            targets=(AgentTaskAssignment(agent=AgentName.EDITOR, instruction=query),),
            needs_followup=False,
            reasoning="enforced editor_agent for active-editor edit/apply intent",
        )
