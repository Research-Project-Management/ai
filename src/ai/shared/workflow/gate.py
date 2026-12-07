"""Shared policy gate: validate planned calls, enforce HITL policy, and collect approvals."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError

from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.hitl import (
    is_blocked_by_policy,
    parse_hitl_approval,
    requires_confirmation,
    resolve_hitl_policy,
)
from ai.shared.workflow.guard import (
    CALL_SIG_KEY,
    call_signature,
    check_repeat,
)
from ai.shared.workflow.registry import ToolSpec

ConfirmationBuilder = Callable[[Any, str, dict[str, Any]], dict[str, Any]]

_ENTITY_ID_FIELDS = frozenset(
    {
        "item_id",
        "item_ids",
        "primary_item_id",
        "duplicate_item_ids",
        "link_item_ids",
        "unlink_item_id",
        "page_id",
        "work_item_id",
        "document_id",
        "file_id",
        "collection_id",
    }
)


_KNOWN_ID_KEYS = _ENTITY_ID_FIELDS | {"id", "source_id", "project_id"}


def extract_known_entity_ids(
    observations: Sequence[Mapping[str, Any]],
    context: Mapping[str, Any] | None = None,
) -> frozenset[str]:
    """Collect verified entity IDs seen in prior observations or request context in O(N)."""
    found: set[str] = set()

    def _walk(node: object) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                if k in _KNOWN_ID_KEYS and isinstance(v, str) and v.strip():
                    found.add(v.strip())
                elif isinstance(v, Mapping | list | tuple):
                    _walk(v)
        elif isinstance(node, list | tuple):
            for item in node:
                _walk(item)

    _walk(observations)
    if context is not None:
        _walk(context)
    return frozenset(found)


def _find_hallucinated_id(
    validated_args: Mapping[str, Any],
    known_ids: frozenset[str],
) -> tuple[str, str] | None:
    for field_name in _ENTITY_ID_FIELDS:
        raw = validated_args.get(field_name)
        if isinstance(raw, str):
            val = raw.strip()
            if val and val not in known_ids:
                return field_name, val
        elif isinstance(raw, list | tuple):
            for elem in raw:
                if isinstance(elem, str):
                    val = elem.strip()
                    if val and val not in known_ids:
                        return field_name, val
    return None


def build_confirmation_payload(
    *,
    interrupt_id: str,
    spec: Any,
    validated_args: dict[str, Any],
) -> dict[str, Any]:
    """Build the standard LangGraph HITL confirmation interrupt payload."""
    return {
        "id": interrupt_id,
        "tool": spec.name,
        "description": spec.format_confirmation(validated_args),
        "args": validated_args,
        "allowed_decisions": ["approve", "reject"],
    }


@dataclass(frozen=True, slots=True)
class _GateDecision:
    approved_call: dict[str, Any] | None = None
    denied_tool: str = ""
    denied_args: Mapping[str, Any] | None = None
    denied_entry: dict[str, Any] | None = None
    rejected: bool = False


def _denied(
    tool: str,
    args: Mapping[str, Any],
    *,
    error: str,
    status: str = "error",
    include_args: bool = False,
    rejected: bool = False,
) -> _GateDecision:
    entry: dict[str, Any] = {"tool": tool, "status": status, "error": error}
    if include_args:
        entry["args"] = args
    return _GateDecision(
        denied_tool=tool,
        denied_args=args,
        denied_entry=entry,
        rejected=rejected,
    )


def _resolve_call_risk_tier(spec: Any, validated_args: Mapping[str, Any]) -> str:
    resolver = getattr(spec, "effective_risk_tier", None)
    if callable(resolver):
        return str(resolver(validated_args))
    return str(spec.risk_tier)


def _evaluate_planned_call(
    call: Mapping[str, Any],
    *,
    idx: int,
    get_spec: Callable[[str], Any],
    effective_policy: str,
    step: int,
    id_prefix: str,
    build_confirmation: ConfirmationBuilder,
    known_entity_ids: frozenset[str] | None,
) -> _GateDecision:
    tool_name = str(call.get("tool") or "").strip()
    raw_args_val = call.get("args")
    raw_args: dict[str, Any] = raw_args_val if isinstance(raw_args_val, dict) else {}
    spec: ToolSpec | None = get_spec(tool_name)
    if spec is None:
        return _denied(
            tool_name or "unknown",
            raw_args,
            error=f"Unknown tool '{tool_name}'. Use only tools from Available Tools.",
        )

    try:
        validated = spec.args_schema.model_validate(raw_args)
    except ValidationError as exc:
        # Surface schema validation errors as a denied observation so the planner can retry.
        return _denied(
            spec.name,
            raw_args,
            error=f"Invalid arguments: {exc.errors()[0].get('msg', str(exc))}",
        )

    validated_dict = validated.model_dump()
    effective_tier = _resolve_call_risk_tier(spec, validated_dict)
    if is_blocked_by_policy(effective_tier, effective_policy):
        return _denied(
            spec.name,
            raw_args,
            error=f"Tool '{spec.name}' is blocked under active readonly policy.",
        )

    if known_entity_ids is not None and effective_tier != "read":
        bad_id = _find_hallucinated_id(validated_dict, known_entity_ids)
        if bad_id is not None:
            field_name, bad_val = bad_id
            return _denied(
                spec.name,
                validated_dict,
                error=(
                    f"Unverified entity ID '{bad_val}' for '{field_name}'. "
                    "List or read the entity first to obtain its exact ID."
                ),
            )

    if requires_confirmation(effective_tier, effective_policy):
        interrupt_id = f"{id_prefix}-{step}-{idx}-{spec.name}"
        decision = interrupt(build_confirmation(spec, interrupt_id, validated_dict))
        if not parse_hitl_approval(decision, interrupt_id=interrupt_id):
            return _denied(
                spec.name,
                validated_dict,
                status="rejected",
                include_args=True,
                rejected=True,
                error="Action was rejected by the user during confirmation.",
            )

    return _GateDecision(approved_call={"tool": spec.name, "args": validated_dict})


def run_policy_gate(
    *,
    pending: Sequence[Mapping[str, Any]],
    observations: Sequence[dict[str, Any]],
    get_spec: Callable[[str], Any],
    policy: str,
    step: int,
    id_prefix: str,
    build_confirmation: ConfirmationBuilder,
    known_entity_ids: frozenset[str] | None = None,
    autonomy_level: str | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the `policy_gate` state delta for one batch of planned calls.

    `build_confirmation(spec, interrupt_id, validated_args)` renders the HITL payload, so each
    agent keeps its own confirmation wording while sharing validation and approval flow.
    """
    profile = HarnessProfile.from_config(config)
    effective_known_ids = known_entity_ids if profile.provenance_gate else None
    effective_policy = resolve_hitl_policy(policy, autonomy_level)
    approved: list[dict[str, Any]] = []
    new_observations: list[dict[str, Any]] = []
    has_rejection = False

    for idx, call in enumerate(pending):
        outcome = _evaluate_planned_call(
            call,
            idx=idx,
            get_spec=get_spec,
            effective_policy=effective_policy,
            step=step,
            id_prefix=id_prefix,
            build_confirmation=build_confirmation,
            known_entity_ids=effective_known_ids,
        )
        if outcome.approved_call is not None:
            approved.append(outcome.approved_call)
            continue
        if outcome.rejected:
            has_rejection = True
        if outcome.denied_entry is not None and outcome.denied_args is not None:
            entry = dict(outcome.denied_entry)
            prior = [*observations, *new_observations]
            entry[CALL_SIG_KEY] = call_signature(outcome.denied_tool, outcome.denied_args)
            advisory = (
                check_repeat(
                    tool=outcome.denied_tool,
                    args=outcome.denied_args,
                    prior_observations=prior,
                )
                if profile.execution_governor
                else None
            )
            if advisory is not None:
                entry["advisory"] = advisory
            new_observations.append(entry)

    return {
        "pending_calls": [],
        "approved_calls": approved,
        "observations": [*observations, *new_observations],
        "done": len(approved) == 0 and has_rejection,
    }


__all__ = [
    "ConfirmationBuilder",
    "ToolSpec",
    "build_confirmation_payload",
    "run_policy_gate",
]
