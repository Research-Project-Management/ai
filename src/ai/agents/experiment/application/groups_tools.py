"""Experiment group & cross-module link tools (`list_experiments`, `manage_experiment`, `manage_experiment_links`)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal
from urllib.parse import urlencode

from pydantic import BaseModel, Field

from ai.agents.experiment.application.contracts import (
    ExperimentRiskTier,
    ExperimentToolResult,
    ExperimentToolRuntime,
    ExperimentToolSpec,
)
from ai.agents.experiment.domain.models import AcmDomain, ConclusionStatus
from ai.agents.experiment.domain.resolution import build_space_resource_path
from ai.shared.resilience.mutations import (
    MutationRecord,
    is_turn_journal_bound,
    record_patch_undo,
    record_turn_mutation,
)


class ListExperimentsArgs(BaseModel):
    experiment_id: str | None = Field(
        default=None,
        description="Optional experiment UUID, code (e.g. 'EXP-01'), or name to inspect in detail.",
    )
    include_deleted: bool = Field(
        default=False, description="Include soft-deleted experiments in the listing."
    )
    paper_ref_id: str | None = Field(
        default=None, description="Optional Library paper reference ID filter."
    )
    include_impact: bool = Field(
        default=False,
        description="Include downstream run/sync impact counts when inspecting a single experiment.",
    )


class ManageExperimentArgs(BaseModel):
    action: Literal["create", "update", "soft_delete", "restore"] = Field(
        ..., description="Lifecycle mutation to perform on an experiment group."
    )
    experiment_id: str | None = Field(
        default=None,
        description="Target experiment UUID, code, or name (required for update/soft_delete/restore).",
    )
    code: str | None = Field(
        default=None, description="Short experiment code such as 'EXP-01' (required on create)."
    )
    name: str | None = Field(
        default=None, description="Human-readable experiment group title (required on create)."
    )
    domain: AcmDomain | None = Field(
        default=None, description="ACM research domain ('ai-ml', 'systems', 'networks', etc.)."
    )
    hypothesis: str | None = Field(
        default=None, description="Falsifiable scientific hypothesis statement."
    )
    conclusion_status: ConclusionStatus | None = Field(
        default=None, description="Conclusion verdict ('open', 'validated', 'refuted', 'inconclusive')."
    )
    conclusion_summary: str | None = Field(
        default=None, description="Concise empirical conclusion summary."
    )
    paper_ref_id: str | None = Field(
        default=None, description="Optional linked Library paper reference ID."
    )
    protocol_id: str | None = Field(
        default=None, description="Optional linked experimental Protocol ID."
    )


class ManageExperimentLinksArgs(BaseModel):
    action: Literal[
        "search_papers",
        "search_work_items",
        "list_work_item_links",
        "link_work_item",
        "unlink_work_item",
    ] = Field(..., description="Cross-module link query or mutation.")
    search: str | None = Field(
        default=None, description="Keyword query when searching library papers or work items."
    )
    work_item_id: str | None = Field(
        default=None, description="Project work item UUID for list/link/unlink actions."
    )
    experiment_id: str | None = Field(
        default=None, description="Experiment UUID, code, or name to link/filter."
    )
    run_id: str | None = Field(
        default=None, description="Optional run UUID or name when linking a specific run."
    )
    title: str | None = Field(
        default=None, description="Display title for a newly created work item link."
    )


async def _handle_list_experiments(
    runtime: ExperimentToolRuntime, args: ListExperimentsArgs
) -> ExperimentToolResult:
    if args.experiment_id:
        exp_id, err = await runtime.resolve_experiment_id(args.experiment_id)
        if not exp_id:
            return ExperimentToolResult(tool="list_experiments", status="error", error=err)
        exp = await runtime.gateway.groups.get_experiment(runtime.space_id, exp_id)
        runtime.upsert_experiment(exp)
        payload: dict[str, Any] = {"experiment": exp.model_dump(mode="json")}
        if args.include_impact:
            payload["impact"] = await runtime.gateway.groups.get_experiment_impact(
                runtime.space_id, exp.id
            )
        cite = runtime.make_citation(
            source_id=f"experiment:{exp.id}",
            title=f"{exp.code or 'EXP'} — {exp.name}",
            snippet=f"Domain={exp.domain}, conclusion={exp.conclusion_status}. {exp.hypothesis}",
        )
        return ExperimentToolResult(tool="list_experiments", data=payload, citations=(cite,))

    items = await runtime.gateway.groups.list_experiments(
        runtime.space_id,
        include_deleted=args.include_deleted,
        paper_ref_id=args.paper_ref_id,
    )
    if not args.include_deleted and not args.paper_ref_id:
        runtime.experiments = list(items)
    citations = tuple(
        runtime.make_citation(
            source_id=f"experiment:{exp.id}",
            title=f"{exp.code or 'EXP'} — {exp.name}",
            snippet=f"Domain={exp.domain}, status={exp.conclusion_status}, runs={exp.run_count}.",
        )
        for exp in items[:5]
    )
    return ExperimentToolResult(
        tool="list_experiments",
        data={
            "space_id": runtime.space_id,
            "scope_type": runtime.scope.scope_type,
            "count": len(items),
            "experiments": [e.model_dump(mode="json") for e in items],
        },
        citations=citations,
    )


def _manage_experiment_risk(args: Mapping[str, Any]) -> ExperimentRiskTier:
    return "destructive" if args.get("action") == "soft_delete" else "write"


def _describe_manage_experiment_confirmation(args: dict[str, Any]) -> str:
    action = args.get("action", "modify")
    target = args.get("experiment_id") or args.get("name") or "selected experiment"
    return f"Confirm `{action}` on experiment `{target}`"


def _build_experiment_body(args: ManageExperimentArgs) -> dict[str, Any]:
    mapping = {
        "code": args.code,
        "name": args.name,
        "domain": args.domain,
        "hypothesis": args.hypothesis,
        "conclusionStatus": args.conclusion_status,
        "conclusionSummary": args.conclusion_summary,
        "paperRefId": args.paper_ref_id,
        "protocolId": args.protocol_id,
    }
    return {k: v for k, v in mapping.items() if v is not None}


async def _handle_manage_experiment(
    runtime: ExperimentToolRuntime, args: ManageExperimentArgs
) -> ExperimentToolResult:
    if args.action == "create":
        if not (args.code and args.code.strip()) or not (args.name and args.name.strip()):
            return ExperimentToolResult(
                tool="manage_experiment",
                status="error",
                error="`code` and `name` are required when creating an experiment.",
            )
        created = await runtime.gateway.groups.create_experiment(
            runtime.space_id, _build_experiment_body(args)
        )
        runtime.upsert_experiment(created)
        record_turn_mutation(
            MutationRecord(
                tool="manage_experiment",
                entity_type="experiment",
                entity_id=created.id,
                label=f"Created experiment {created.code or created.name}",
                agent="experiment",
                undo_method="DELETE",
                undo_path=build_space_resource_path(runtime.space_id, "experiments", created.id),
            )
        )
        return ExperimentToolResult(
            tool="manage_experiment",
            data={"action": "create", "experiment": created.model_dump(mode="json")},
        )

    exp_id, err = await runtime.resolve_experiment_id(args.experiment_id)
    if not exp_id:
        return ExperimentToolResult(tool="manage_experiment", status="error", error=err)

    if args.action == "update":
        body = _build_experiment_body(args)
        if not body:
            return ExperimentToolResult(
                tool="manage_experiment",
                status="error",
                error="Provide at least one field to update on the experiment.",
            )
        before = (
            await runtime.gateway.groups.get_experiment(runtime.space_id, exp_id)
            if is_turn_journal_bound()
            else None
        )
        updated = await runtime.gateway.groups.update_experiment(runtime.space_id, exp_id, body)
        runtime.upsert_experiment(updated)
        if before is not None:
            snapshot_map = {
                "code": before.code,
                "name": before.name,
                "domain": before.domain,
                "hypothesis": before.hypothesis,
                "conclusionStatus": before.conclusion_status,
                "conclusionSummary": before.conclusion_summary,
                "paperRefId": before.paper_ref_id,
                "protocolId": before.protocol_id,
            }
            undo_state = {k: snapshot_map[k] for k in body if k in snapshot_map}
            record_patch_undo(
                tool="manage_experiment",
                entity_type="experiment",
                entity_id=exp_id,
                label=f"Updated experiment {updated.code or updated.name}",
                path=build_space_resource_path(runtime.space_id, "experiments", exp_id),
                before_state=undo_state,
            )
        return ExperimentToolResult(
            tool="manage_experiment",
            data={"action": "update", "experiment": updated.model_dump(mode="json")},
        )

    if args.action == "soft_delete":
        impact = await runtime.gateway.groups.get_experiment_impact(runtime.space_id, exp_id)
        deleted = await runtime.gateway.groups.soft_delete_experiment(runtime.space_id, exp_id)
        runtime.experiments = [e for e in runtime.experiments if e.id != exp_id]
        record_turn_mutation(
            MutationRecord(
                tool="manage_experiment",
                entity_type="experiment",
                entity_id=exp_id,
                label=f"Soft-deleted experiment {exp_id}",
                agent="experiment",
                undo_method="POST",
                undo_path=build_space_resource_path(
                    runtime.space_id, "experiments", exp_id, "restore"
                ),
            )
        )
        return ExperimentToolResult(
            tool="manage_experiment",
            data={"action": "soft_delete", "experiment_id": exp_id, "impact": impact, **deleted},
        )

    restored = await runtime.gateway.groups.restore_experiment(runtime.space_id, exp_id)
    runtime.upsert_experiment(restored)
    return ExperimentToolResult(
        tool="manage_experiment",
        data={"action": "restore", "experiment": restored.model_dump(mode="json")},
    )


def _links_risk_tier(args: Mapping[str, Any]) -> ExperimentRiskTier:
    if args.get("action") in {"link_work_item", "unlink_work_item"}:
        return "write"
    return "read"


async def _handle_manage_links(
    runtime: ExperimentToolRuntime, args: ManageExperimentLinksArgs
) -> ExperimentToolResult:
    if args.action == "search_papers":
        papers = await runtime.gateway.groups.search_library_papers(
            runtime.space_id, search=args.search
        )
        return ExperimentToolResult(
            tool="manage_experiment_links",
            data={"action": "search_papers", "count": len(papers), "papers": papers},
        )

    if runtime.scope.scope_type == "personal":
        return ExperimentToolResult(
            tool="manage_experiment_links",
            status="error",
            error=(
                "Work item links are available only in Project Space; Personal Space supports "
                "Library paper references (`paper_ref_id`) without project work items."
            ),
        )

    if args.action == "search_work_items":
        items = await runtime.gateway.groups.search_work_items(runtime.space_id, search=args.search)
        return ExperimentToolResult(
            tool="manage_experiment_links",
            data={"action": "search_work_items", "count": len(items), "work_items": items},
        )

    exp_id: str | None = None
    if args.experiment_id:
        exp_id, err = await runtime.resolve_experiment_id(args.experiment_id)
        if not exp_id:
            return ExperimentToolResult(tool="manage_experiment_links", status="error", error=err)

    run_id: str | None = None
    if args.run_id:
        run_id, r_err = await runtime.resolve_run_id(args.run_id)
        if not run_id:
            return ExperimentToolResult(
                tool="manage_experiment_links", status="error", error=r_err
            )

    entity_id = run_id or exp_id
    if args.action == "list_work_item_links":
        links = await runtime.gateway.groups.list_work_item_links(
            runtime.space_id, work_item_id=args.work_item_id, entity_id=entity_id
        )
        return ExperimentToolResult(
            tool="manage_experiment_links",
            data={
                "action": "list_work_item_links",
                "count": len(links),
                "links": [lk.model_dump(mode="json") for lk in links],
            },
        )

    if not args.work_item_id or not entity_id:
        return ExperimentToolResult(
            tool="manage_experiment_links",
            status="error",
            error="`work_item_id` and either `experiment_id` or `run_id` are required.",
        )

    base_links_path = build_space_resource_path(runtime.space_id, "experiments", "work-item-links")
    if args.action == "link_work_item":
        payload = {
            "workItemId": args.work_item_id,
            "entityId": entity_id,
            "experimentId": exp_id,
            "runId": run_id,
            "title": (args.title or f"Experiment link {entity_id}").strip(),
        }
        created = await runtime.gateway.groups.create_work_item_link(runtime.space_id, payload)
        qs = urlencode({"workItemId": args.work_item_id, "entityId": entity_id})
        record_turn_mutation(
            MutationRecord(
                tool="manage_experiment_links",
                entity_type="experiment_work_item_link",
                entity_id=f"{args.work_item_id}:{entity_id}",
                label=f"Linked work item {args.work_item_id} to {entity_id}",
                agent="experiment",
                undo_method="DELETE",
                undo_path=f"{base_links_path}?{qs}",
            )
        )
        return ExperimentToolResult(
            tool="manage_experiment_links",
            data={"action": "link_work_item", "link": created.model_dump(mode="json")},
        )

    removed = await runtime.gateway.groups.delete_work_item_link(
        runtime.space_id, work_item_id=args.work_item_id, entity_id=entity_id
    )
    record_turn_mutation(
        MutationRecord(
            tool="manage_experiment_links",
            entity_type="experiment_work_item_link",
            entity_id=f"{args.work_item_id}:{entity_id}",
            label=f"Unlinked work item {args.work_item_id} from {entity_id}",
            agent="experiment",
            undo_method="POST",
            undo_path=base_links_path,
            undo_body={
                "workItemId": args.work_item_id,
                "entityId": entity_id,
                "experimentId": exp_id,
                "runId": run_id,
                "title": (args.title or f"Restored link {entity_id}").strip(),
            },
        )
    )
    return ExperimentToolResult(
        tool="manage_experiment_links",
        data={"action": "unlink_work_item", **removed},
    )


def build_groups_tools() -> tuple[ExperimentToolSpec, ...]:
    """Return the 3 consolidated experiment group & cross-module link tools."""
    return (
        ExperimentToolSpec(
            name="list_experiments",
            description=(
                "List experiment groups in the current Personal/Project space or inspect a single "
                "experiment group (hypothesis, ACM domain, conclusion, linked paper/protocol, impact)."
            ),
            args_schema=ListExperimentsArgs,
            risk_tier="read",
            idempotent=True,
            handler=_handle_list_experiments,
        ),
        ExperimentToolSpec(
            name="manage_experiment",
            description=(
                "Create, update, soft-delete (with impact preflight and HITL confirmation), or "
                "restore an experiment group."
            ),
            args_schema=ManageExperimentArgs,
            risk_tier="write",
            idempotent=False,
            handler=_handle_manage_experiment,
            resolve_risk_tier=_manage_experiment_risk,
            describe_confirmation=_describe_manage_experiment_confirmation,
        ),
        ExperimentToolSpec(
            name="manage_experiment_links",
            description=(
                "Search Library papers or Project work items and list, create, or remove "
                "experiment/run work-item links."
            ),
            args_schema=ManageExperimentLinksArgs,
            risk_tier="write",
            idempotent=False,
            handler=_handle_manage_links,
            resolve_risk_tier=_links_risk_tier,
        ),
    )
