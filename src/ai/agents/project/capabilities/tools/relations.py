"""Work-item dependency relations and custom project states tools."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ai.agents.project.capabilities.tools.contracts import (
    ProjectToolResult,
    ProjectToolRuntime,
    ProjectToolSpec,
)
from ai.shared.gateway.transport import encode_seg
from ai.shared.resilience.mutations import (
    MutationRecord,
    is_turn_journal_bound,
    record_irreversible_mutation,
    record_turn_mutation,
)

RelationType = Literal[
    "blocks",
    "blocked_by",
    "relates_to",
    "duplicate_of",
    "duplicated_by",
    "implements",
    "finish_to_start",
    "start_to_start",
    "finish_to_finish",
    "start_to_finish",
]


class ListWorkItemRelationsArgs(BaseModel):
    work_item_id: str = Field(..., min_length=1, description="Work item ID or identifier.")


class AddWorkItemRelationArgs(BaseModel):
    work_item_id: str = Field(..., min_length=1, description="Source work item ID or identifier.")
    target_work_item_id: str = Field(
        ..., min_length=1, description="Target work item ID or identifier."
    )
    relation_type: RelationType = Field(
        ...,
        description="Relation type (e.g. 'blocks', 'blocked_by', 'relates_to', 'duplicate_of').",
    )


class RemoveWorkItemRelationArgs(BaseModel):
    work_item_id: str = Field(..., min_length=1, description="Source work item ID or identifier.")
    target_work_item_id: str = Field(
        ..., min_length=1, description="Target work item ID or identifier."
    )


class ListProjectStatesArgs(BaseModel):
    space_id: str | None = Field(
        default=None, description="Target project ID (defaults to active project)."
    )


async def handle_list_work_item_relations(
    runtime: ProjectToolRuntime, args: ListWorkItemRelationsArgs
) -> ProjectToolResult:
    relations = await runtime.gateway.planning.list_work_item_relations(args.work_item_id)
    return ProjectToolResult(
        tool="list_work_item_relations",
        status="ok",
        data={"work_item_id": args.work_item_id, "count": len(relations), "relations": relations},
    )


async def handle_add_work_item_relation(
    runtime: ProjectToolRuntime, args: AddWorkItemRelationArgs
) -> ProjectToolResult:
    result = await runtime.gateway.planning.add_work_item_relation(
        args.work_item_id,
        target_work_item_id=args.target_work_item_id,
        relation_type=args.relation_type,
    )
    record_turn_mutation(
        MutationRecord(
            tool="add_work_item_relation",
            agent="project",
            operation="link",
            entity_type="work_item_relation",
            entity_id=f"{args.work_item_id}:{args.target_work_item_id}",
            label=f"{args.work_item_id} -> {args.target_work_item_id}",
            undo_method="DELETE",
            undo_path=(
                f"/api/v1/work-items/{encode_seg(args.work_item_id)}/relations/"
                f"{encode_seg(args.target_work_item_id)}"
            ),
        )
    )
    return ProjectToolResult(tool="add_work_item_relation", status="ok", data={"result": result})


async def handle_remove_work_item_relation(
    runtime: ProjectToolRuntime, args: RemoveWorkItemRelationArgs
) -> ProjectToolResult:
    previous_type: str | None = None
    if is_turn_journal_bound():
        relations = await runtime.gateway.planning.list_work_item_relations(args.work_item_id)
        for relation in relations:
            target_id = str(
                relation.get("targetWorkItemId")
                or relation.get("target_work_item_id")
                or relation.get("targetId")
                or ""
            )
            if target_id == args.target_work_item_id:
                previous_type = str(relation.get("type") or relation.get("relationType") or "")
                break
    result = await runtime.gateway.planning.remove_work_item_relation(
        args.work_item_id, args.target_work_item_id
    )
    if previous_type:
        record_turn_mutation(
            MutationRecord(
                tool="remove_work_item_relation",
                agent="project",
                operation="unlink",
                entity_type="work_item_relation",
                entity_id=f"{args.work_item_id}:{args.target_work_item_id}",
                label=f"{args.work_item_id} -> {args.target_work_item_id}",
                undo_method="POST",
                undo_path=(
                    f"/api/v1/work-items/{encode_seg(args.work_item_id)}/relations"
                ),
                undo_body={
                    "targetWorkItemId": args.target_work_item_id,
                    "type": previous_type,
                },
            )
        )
    else:
        record_irreversible_mutation(
            tool="remove_work_item_relation",
            entity_type="work_item_relation",
            entity_id=f"{args.work_item_id}:{args.target_work_item_id}",
            label=f"{args.work_item_id} -> {args.target_work_item_id}",
            agent="project",
        )
    return ProjectToolResult(tool="remove_work_item_relation", status="ok", data={"result": result})


async def handle_list_project_states(
    runtime: ProjectToolRuntime, args: ListProjectStatesArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_space_id(args.space_id)
    if err or not pid:
        return ProjectToolResult(tool="list_project_states", status="error", error=err)
    states = await runtime.gateway.planning.list_project_states(pid)
    return ProjectToolResult(
        tool="list_project_states",
        status="ok",
        data={"space_id": pid, "count": len(states), "states": states},
    )


def _confirm_add_relation(args: dict[str, Any]) -> str:
    return (
        f"Link `{args.get('work_item_id') or ''}` {args.get('relation_type') or 'relates_to'} "
        f"`{args.get('target_work_item_id') or ''}`"
    )


def _confirm_remove_relation(args: dict[str, Any]) -> str:
    return (
        f"Remove relation between `{args.get('work_item_id') or ''}` "
        f"and `{args.get('target_work_item_id') or ''}`"
    )


def build_relation_and_state_tools() -> tuple[ProjectToolSpec, ...]:
    """Build work-item relation and custom project state commands."""
    return (
        ProjectToolSpec(
            name="list_work_item_relations",
            description=(
                "List all dependencies and blockers (blocks, blocked_by, relates_to) "
                "for a work item."
            ),
            args_schema=ListWorkItemRelationsArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_list_work_item_relations,
        ),
        ProjectToolSpec(
            name="add_work_item_relation",
            description=(
                "Add a bidirectional relation (e.g. blocks, relates_to, duplicate_of) "
                "between two work items."
            ),
            args_schema=AddWorkItemRelationArgs,
            risk_tier="write",
            undo_policy="reversible",
            idempotent=True,
            handler=handle_add_work_item_relation,
            describe_confirmation=_confirm_add_relation,
        ),
        ProjectToolSpec(
            name="remove_work_item_relation",
            description="Remove an existing relation between two work items.",
            args_schema=RemoveWorkItemRelationArgs,
            risk_tier="write",
            undo_policy="conditional",
            idempotent=True,
            handler=handle_remove_work_item_relation,
            describe_confirmation=_confirm_remove_relation,
        ),
        ProjectToolSpec(
            name="list_project_states",
            description=(
                "List all custom lifecycle states configured for a project in sequence order."
            ),
            args_schema=ListProjectStatesArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_list_project_states,
        ),
    )
