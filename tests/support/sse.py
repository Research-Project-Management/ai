"""Server-sent-events helpers shared by API and agent tests."""

from __future__ import annotations

import json
from typing import Any


def parse_sse(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse an SSE body into ordered `(event_name, data)` pairs.

    Blocks without an `event:` line are ignored; a missing `data:` line yields `{}`.
    """
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        name = ""
        data: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:].strip()
            elif line.startswith("data: "):
                data = json.loads(line[6:].strip())
        if name:
            events.append((name, data))
    return events
