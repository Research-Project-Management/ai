"""Post-execution observation harvesting for shared tool-agent runtime."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ai.shared.contracts.harness import (
    NESTED_ENTITY_CONTAINER_TO_ID_KEY,
    VERIFIED_ENTITY_ID_KEYS,
)

_AMBIGUITY_MARKERS = ("ambiguous", "multiple ", "specify exact id", "which project")


@dataclass(frozen=True, slots=True)
class ToolBatchHarvest:
    """Structured post-execution signals harvested from a specialist's tool observations."""

    verified_entities: dict[str, list[str]]
    todos: list[dict[str, Any]]
    unresolved_questions: tuple[str, ...]
    all_tools_failed: bool


def _record_entity_id(
    bucket: dict[str, list[str]],
    seen: set[tuple[str, str]],
    key: str,
    raw_val: object,
) -> None:
    if not isinstance(raw_val, str):
        return
    val = raw_val.strip()
    if not val or len(seen) >= 24:
        return
    pair = (key, val)
    if pair not in seen:
        seen.add(pair)
        bucket.setdefault(key, []).append(val)


def _walk_observation_data(
    node: object,
    bucket: dict[str, list[str]],
    seen: set[tuple[str, str]],
    *,
    depth: int = 0,
) -> None:
    if depth > 4 or len(seen) >= 24:
        return
    if isinstance(node, Mapping):
        for k, v in node.items():
            key = str(k)
            if key in VERIFIED_ENTITY_ID_KEYS:
                if isinstance(v, str):
                    _record_entity_id(bucket, seen, key, v)
                elif isinstance(v, list | tuple):
                    for elem in v[:8]:
                        _record_entity_id(bucket, seen, key, elem)
            elif key in NESTED_ENTITY_CONTAINER_TO_ID_KEY and isinstance(v, Mapping):
                _record_entity_id(bucket, seen, NESTED_ENTITY_CONTAINER_TO_ID_KEY[key], v.get("id"))
                _walk_observation_data(v, bucket, seen, depth=depth + 1)
            elif isinstance(v, Mapping | list | tuple):
                _walk_observation_data(v, bucket, seen, depth=depth + 1)
    elif isinstance(node, list | tuple):
        for item in node[:10]:
            _walk_observation_data(item, bucket, seen, depth=depth + 1)


def harvest_tool_observations(observations: Sequence[Mapping[str, Any]]) -> ToolBatchHarvest:
    """Harvest verified entity IDs, latest checklist todos, and total-failure/ambiguity signals."""
    entities: dict[str, list[str]] = {}
    seen_ids: set[tuple[str, str]] = set()
    latest_todos: list[dict[str, Any]] = []
    ambiguity_questions: list[str] = []
    ok_count = 0
    error_count = 0
    rejected_count = 0

    for obs in observations:
        if not isinstance(obs, Mapping):
            continue
        status = str(obs.get("status") or "")
        tool_name = str(obs.get("tool") or "")
        data = obs.get("data")
        if status == "ok":
            ok_count += 1
            if tool_name == "todo_write" and isinstance(data, Mapping):
                raw_todos = data.get("todos")
                if isinstance(raw_todos, list):
                    latest_todos = [dict(t) for t in raw_todos if isinstance(t, Mapping)]
            else:
                _walk_observation_data(data, entities, seen_ids)
        elif status == "rejected":
            rejected_count += 1
        elif status == "error":
            error_count += 1
            err_text = str(obs.get("error") or "").strip()
            low_err = err_text.lower()
            if (
                err_text
                and any(m in low_err for m in _AMBIGUITY_MARKERS)
                and err_text not in ambiguity_questions
                and len(ambiguity_questions) < 3
            ):
                ambiguity_questions.append(err_text)

    all_failed = error_count > 0 and ok_count == 0 and rejected_count == 0
    unresolved = tuple(ambiguity_questions) if all_failed and ambiguity_questions else ()
    return ToolBatchHarvest(
        verified_entities=entities,
        todos=latest_todos,
        unresolved_questions=unresolved,
        all_tools_failed=all_failed,
    )
