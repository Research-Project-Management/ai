"""Helpers for reading the canonical `/chat` wire body (`{"response": AIResponse}`)."""

from __future__ import annotations

from typing import Any


def chat_view(body: Any) -> Any:
    """Flatten a ChatResponse wire body so assertions can read envelope fields directly.

    Bodies without a `response` envelope (health, thread APIs, errors) pass through unchanged.
    Envelope fields never override keys already present on the body.
    """
    if not isinstance(body, dict):
        return body
    envelope = body.get("response")
    if not isinstance(envelope, dict) or "status" not in envelope:
        return body
    blocks = envelope.get("blocks") or []
    content = "\n\n".join(
        str(block.get("content", "")) for block in blocks if isinstance(block, dict)
    ) or envelope.get("summary", "")
    view: dict[str, Any] = {
        "content": content,
        "route": envelope.get("route", "direct"),
        "status": envelope.get("status"),
        "outcome": envelope.get("outcome", "completed"),
        "citations": envelope.get("citations", []),
        "artifacts": envelope.get("artifacts", {}),
        "interrupts": envelope.get("interrupts", []),
        "usage": envelope.get("usage", {}),
        "stateless": envelope.get("stateless", False),
        "trace_id": (envelope.get("provenance") or {}).get("trace_id", ""),
    }
    return {**view, **body}
