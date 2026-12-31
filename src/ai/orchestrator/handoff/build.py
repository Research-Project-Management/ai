"""Build bounded Blackboard records from specialist results."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from ai.shared.contracts.agents.handoff import BlackboardEntry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.harness import (
    BLACKBOARD_ENTITY_ID_KEYS,
    ArtifactVisibility,
)
from ai.shared.contracts.routing.delegation import DelegationRequest
from ai.shared.contracts.text import prune_head_tail

_MAX_SUMMARY_CHARS = 3000
_MAX_QUESTION_CHARS = 220
_MAX_BLACKBOARD_IDS = 32
_MAX_WALK_DEPTH = 5


def _clip(text: str, limit: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    if limit >= 200:
        head = max(80, int((limit - 72) * 0.7))
        tail = max(40, limit - 72 - head)
        retained, omitted = prune_head_tail(
            clean, threshold_chars=limit, head_chars=head, tail_chars=tail
        )
        if omitted > 0 and len(retained) <= limit:
            return retained
    return clean[: max(1, limit - 1)].rstrip() + "…"


def _add_id(
    bucket: dict[str, list[str]], seen: set[tuple[str, str]], key: str, value: object
) -> None:
    if not isinstance(value, str) or len(seen) >= _MAX_BLACKBOARD_IDS:
        return
    clean = value.strip()
    pair = (key, clean)
    if clean and pair not in seen:
        seen.add(pair)
        bucket[key].append(clean)


def _walk_ids(
    node: Any,
    bucket: dict[str, list[str]],
    seen: set[tuple[str, str]],
    *,
    depth: int = 0,
) -> None:
    if depth > _MAX_WALK_DEPTH or len(seen) >= _MAX_BLACKBOARD_IDS:
        return
    if isinstance(node, dict):
        for key, value in node.items():
            if key in BLACKBOARD_ENTITY_ID_KEYS:
                if isinstance(value, str):
                    _add_id(bucket, seen, key, value)
                elif isinstance(value, list | tuple):
                    for item in value:
                        _add_id(bucket, seen, key, item)
            elif isinstance(value, dict | list | tuple):
                _walk_ids(value, bucket, seen, depth=depth + 1)
    elif isinstance(node, list | tuple):
        for item in node:
            _walk_ids(item, bucket, seen, depth=depth + 1)


def build_entries(
    outputs: Sequence[AgentResult],
    *,
    round_index: int,
    air_gapped_agents: frozenset[str] = frozenset(),
    start_offset: int = 0,
) -> list[BlackboardEntry]:
    """Convert new specialist results into bounded round handoff records."""
    entries: list[BlackboardEntry] = []
    for index, output in enumerate(outputs[start_offset:], start=start_offset + 1):
        ids: dict[str, list[str]] = defaultdict(list)
        seen: set[tuple[str, str]] = set()
        citation_ids: list[str] = []
        if output.status != "error":
            for citation in output.citations:
                source_id = citation.source_id.strip()
                if source_id:
                    citation_ids.append(source_id)
                    _add_id(ids, seen, "source_id", source_id)
            _walk_ids(output.artifacts, ids, seen)

        questions: list[str] = []
        raw_questions = output.artifacts.get("unresolved_questions")
        if isinstance(raw_questions, list | tuple):
            for item in raw_questions:
                question = _clip(str(item or "").strip(), _MAX_QUESTION_CHARS)
                if question and len(questions) < 4:
                    questions.append(question)
        abstained = bool(output.artifacts.get("abstained"))
        delegation_requests: list[DelegationRequest] = []
        raw_requests = output.artifacts.get("delegation_requests")
        if isinstance(raw_requests, list | tuple):
            for raw_request in raw_requests[:4]:
                if not isinstance(raw_request, dict):
                    continue
                try:
                    delegation_requests.append(DelegationRequest.model_validate(raw_request))
                except ValueError:
                    # An invalid agent proposal is discarded at the handoff boundary;
                    # supervisor policy must never receive an untyped routing command.
                    continue
        if not questions and abstained:
            missing = _clip(str(output.artifacts.get("missing_info") or "").strip(), _MAX_QUESTION_CHARS)
            if missing:
                questions.append(missing)

        visibility: ArtifactVisibility = (
            "public_safe" if output.agent in air_gapped_agents else "space_private"
        )
        summary = (
            f"[ERROR] {(output.error_detail.message if output.error_detail else output.error) or 'Specialist failed'}"
            if output.status == "error"
            else _clip(output.content.strip(), _MAX_SUMMARY_CHARS)
        )
        producer = f"{output.agent}[{output.task_id}]" if output.task_id else output.agent
        entries.append(
            BlackboardEntry(
                entry_id=f"bb_r{max(1, round_index)}_{index}_{output.agent}",
                producer=producer,
                task_id=output.task_id,
                round_index=max(1, round_index),
                visibility=visibility,
                summary=summary,
                verified_ids={key: tuple(values) for key, values in ids.items() if values},
                citation_ids=tuple(dict.fromkeys(citation_ids)),
                unresolved_questions=tuple(questions),
                abstained=abstained,
                delegation_requests=tuple(delegation_requests),
            )
        )
    return entries


__all__ = ["build_entries"]
