"""Release gate for answers that must be backed by an evidence scope."""

from __future__ import annotations

from typing import Any

ABSTENTION_MESSAGE = (
    "Kết luận: Chưa đủ bằng chứng để trả lời chắc chắn.\n"
    "Thiếu: nguồn tài liệu phù hợp.\n"
    "Tiếp theo: thêm tài liệu hoặc mở rộng phạm vi tìm kiếm."
)


def release_answer(
    *,
    required: bool,
    scope: str | None,
    route: str,
    content: str,
    citations: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], bool]:
    """Return releasable `(content, citations, grounded)` output."""
    if not required:
        return content, citations, True
    expected_route = "web_search_agent" if scope == "web" else "rag_agent"
    has_evidence = any(
        isinstance(item, dict)
        and any(str(item.get(key) or "").strip() for key in ("source_id", "url", "title"))
        for item in citations
    )
    if route != expected_route or not has_evidence:
        return ABSTENTION_MESSAGE, [], False
    return content, citations, True


__all__ = ["ABSTENTION_MESSAGE", "release_answer"]
