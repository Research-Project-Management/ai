"""Application facade for `library_agent` encapsulating gateway and scope construction."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal, cast

from ai.agents.library.adapters.gateway.contracts import (
    LibraryGateway,
    LibraryGatewayError,
    LibraryScope,
)
from ai.agents.library.capabilities.tools.contracts import (
    LibraryToolRegistry,
    LibraryToolSpec,
    ToolResult,
)
from ai.agents.library.capabilities.tools.registry import build_default_tool_registry
from ai.agents.library.domain.lifecycle import (
    InvalidLibraryTransition,
    LibraryItemState,
    advance_item_state,
)
from ai.shared.resilience.mutations import ensure_turn_mutation_recorded


def _coerce_space_type(raw_space_type: Any) -> Literal["personal", "project"]:
    if raw_space_type == "personal":
        return "personal"
    if raw_space_type == "project":
        return "project"
    raise ValueError("AI Library requires a verified space_type")


class LibraryApplication:
    """Ring-1 application boundary mediating between `library.workflow` and `library.gateway`."""

    gateway_error: type[Exception] = LibraryGatewayError

    def __init__(
        self,
        *,
        gateway: LibraryGateway,
        tool_registry: LibraryToolRegistry | None = None,
    ) -> None:
        self.gateway = gateway
        self.tool_registry: LibraryToolRegistry = tool_registry or build_default_tool_registry()

    def build_scope(self, state: Mapping[str, Any]) -> LibraryScope:
        """Project workflow state into an immutable `LibraryScope`."""
        return LibraryScope(
            space_id=str(state.get("space_id") or ""),
            user_id=str(state.get("user_id") or ""),
            space_type=_coerce_space_type(state.get("space_type")),
        )

    async def invoke_tool(
        self,
        spec: LibraryToolSpec,
        state: Mapping[str, Any],
        validated_args: Any,
    ) -> ToolResult:
        """Execute a validated library tool specification against the configured gateway."""
        scope = self.build_scope(state)
        precondition_error = await self._validate_domain_preconditions(
            spec.name, scope, validated_args
        )
        if precondition_error is not None:
            return ToolResult(tool=spec.name, status="rejected", error=precondition_error)
        result = await spec.handler(self.gateway, scope, validated_args)
        if result.status == "ok" and spec.risk_tier != "read":
            ensure_turn_mutation_recorded(
                tool=spec.name,
                agent="library",
                entity_id=spec.name,
                label=spec.name,
            )
        if result.status != "ok" or not getattr(
            self.gateway, "supports_postcondition_verification", False
        ):
            return result
        verified, error = await self._verify_postcondition(spec.name, scope, validated_args)
        if verified:
            return result
        return result.model_copy(update={"status": "error", "error": error})

    async def _validate_domain_preconditions(
        self, tool_name: str, scope: LibraryScope, args: Any
    ) -> str | None:
        """Apply Library domain transitions before a state-changing gateway call."""
        transitions: dict[str, tuple[tuple[str, str], ...]] = {
            "trash_items": tuple((item_id, "trashed") for item_id in getattr(args, "item_ids", ())),
            "restore_items": tuple(
                (item_id, "restored") for item_id in getattr(args, "item_ids", ())
            ),
            "merge_duplicates": tuple(
                [(item_id, "merged") for item_id in getattr(args, "duplicate_item_ids", ())]
            ),
        }
        requested = transitions.get(tool_name, ())
        if not requested or not getattr(self.gateway, "supports_postcondition_verification", False):
            return None
        state_reader = getattr(self.gateway.read, "get_item_state", None)
        if not callable(state_reader):
            return "Library mutation requires item-state verification"
        read_state = cast(Callable[[LibraryScope, str], Awaitable[dict[str, Any]]], state_reader)
        for item_id, target in requested:
            normalized_id = str(item_id).strip()
            if not normalized_id:
                return f"{tool_name} contains an empty item id"
            current_payload = await read_state(scope, normalized_id)
            current = (
                current_payload.get("state")
                or current_payload.get("lifecycleState")
                or current_payload.get("lifecycle_state")
            )
            try:
                advance_item_state(
                    str(current) if current is not None else None,
                    cast(LibraryItemState, target),
                )
            except InvalidLibraryTransition as exc:
                # Convert the domain rejection into a stable tool-level response.
                return str(exc)
        return None

    async def _verify_postcondition(
        self, tool_name: str, scope: LibraryScope, args: Any
    ) -> tuple[bool, str | None]:
        """Verify mutations where the Backend exposes a stable read model."""
        if tool_name != "organize_item":
            # Import and merge are asynchronous/aggregate operations. Their
            # response contract is the accepted/queued postcondition.
            return True, None
        item_id = str(getattr(args, "item_id", "") or "").strip()
        if not item_id:
            return False, "organize_item postcondition lacks item_id"
        state_reader = getattr(self.gateway.read, "get_item_state", None)
        if not callable(state_reader):
            return False, "Backend does not expose item-state verification"
        read_state = cast(Callable[[LibraryScope, str], Awaitable[dict[str, Any]]], state_reader)
        current = await read_state(scope, item_id)
        expected_status = getattr(args, "read_status", None)
        if expected_status is not None:
            actual_status = str(current.get("readStatus") or current.get("read_status") or "")
            if actual_status != expected_status:
                return (
                    False,
                    f"read status verification failed: expected {expected_status}, got {actual_status}",
                )
        expected_starred = getattr(args, "is_starred", None)
        if expected_starred is not None and bool(current.get("isStarred")) != expected_starred:
            return False, "starred-state verification failed"
        return True, None


__all__ = ["LibraryApplication"]
