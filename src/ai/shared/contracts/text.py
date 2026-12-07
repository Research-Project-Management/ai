"""Pure text retention and head/tail pruning contracts."""

from __future__ import annotations

from typing import Final

PRUNE_MARKER: Final[str] = "\n\n[... middle pruned ({omitted} chars omitted) ...]\n\n"


def prune_head_tail(
    text: str,
    *,
    threshold_chars: int = 8_192,
    head_chars: int = 4_096,
    tail_chars: int = 1_024,
    spill_id: str | None = None,
) -> tuple[str, int]:
    """Return `(retained_text, omitted_chars)` keeping head and tail slices."""
    total = len(text)
    if total <= threshold_chars:
        return text, 0
    omitted = max(1, total - head_chars - tail_chars)
    if spill_id:
        marker = (
            f"\n\n[... omitted {omitted} of {total} chars; full result stored as "
            f"spill_id={spill_id} ...]\n\n"
        )
    else:
        marker = PRUNE_MARKER.format(omitted=omitted)
    retained = text[:head_chars] + marker + text[-tail_chars:]
    if len(retained) >= total:
        return text, 0
    return retained, omitted


__all__ = ["PRUNE_MARKER", "prune_head_tail"]
