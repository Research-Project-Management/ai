"""Artifact lifecycle & run-lineage tool (`manage_artifacts_and_lineage`, Ring 1 — Application)."""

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
from ai.agents.experiment.domain.models import ArtifactKind, ArtifactRole, ArtifactStage
from ai.agents.experiment.domain.resolution import build_space_resource_path
from ai.shared.resilience.mutations import (
    MutationRecord,
    is_turn_journal_bound,
    record_patch_undo,
    record_turn_mutation,
)


class ManageArtifactsArgs(BaseModel):
    action: Literal[
        "list",
        "inspect",
        "create",
        "promote_stage",
        "soft_delete",
        "link_run",
        "unlink_run",
    ] = Field(..., description="Artifact or run-lineage action.")
    artifact_id: str | None = Field(default=None, description="Target artifact UUID.")
    kind: ArtifactKind | None = Field(
        default=None, description="Artifact kind ('dataset', 'checkpoint', 'notebook', 'output')."
    )
    name: str | None = Field(default=None, description="Artifact name (required on create).")
    version: str | None = Field(default=None, description="Version tag such as 'v1'.")
    format: str | None = Field(
        default=None, description="Format such as 'parquet' or 'safetensors'."
    )
    stage: ArtifactStage | None = Field(
        default=None, description="Lifecycle stage ('staging', 'production', 'archived')."
    )
    sha256: str | None = Field(default=None, description="Optional CAS SHA-256 digest.")
    size_bytes: int | None = Field(default=None, ge=0, description="Optional artifact byte size.")
    file_node_id: str | None = Field(
        default=None, description="Optional workspace file node ID."
    )
    description: str | None = Field(default=None, description="Artifact description.")
    metadata: dict[str, Any] | None = Field(default=None, description="Optional metadata dict.")
    run_id: str | None = Field(
        default=None, description="Run UUID or name for lineage link/unlink."
    )
    role: ArtifactRole | None = Field(
        default=None, description="Lineage direction ('input' or 'output')."
    )


def _artifacts_risk(args: Mapping[str, Any]) -> ExperimentRiskTier:
    action = args.get("action")
    if action in {"list", "inspect"}:
        return "read"
    if action == "soft_delete":
        return "destructive"
    return "write"


async def _handle_artifacts(
    runtime: ExperimentToolRuntime, args: ManageArtifactsArgs
) -> ExperimentToolResult:
    if args.action == "list":
        items = await runtime.gateway.artifacts.list_artifacts(runtime.space_id, kind=args.kind)
        return ExperimentToolResult(
            tool="manage_artifacts_and_lineage",
            data={"count": len(items), "artifacts": [a.model_dump(mode="json") for a in items]},
        )

    if args.action == "create":
        if not (args.name and args.name.strip()) or not args.kind:
            return ExperimentToolResult(
                tool="manage_artifacts_and_lineage",
                status="error",
                error="`name` and `kind` are required when creating an artifact.",
            )
        body = {
            k: v
            for k, v in {
                "kind": args.kind,
                "name": args.name.strip(),
                "version": args.version,
                "format": args.format,
                "stage": args.stage,
                "sha256": args.sha256,
                "sizeBytes": args.size_bytes,
                "fileNodeId": args.file_node_id,
                "description": args.description,
                "metadata": args.metadata,
            }.items()
            if v is not None
        }
        created = await runtime.gateway.artifacts.create_artifact(runtime.space_id, body)
        record_turn_mutation(
            MutationRecord(
                tool="manage_artifacts_and_lineage",
                entity_type="experiment_artifact",
                entity_id=created.id,
                label=f"Created artifact {created.name}",
                agent="experiment",
                undo_method="DELETE",
                undo_path=build_space_resource_path(
                    runtime.space_id, "experiment-artifacts", created.id
                ),
            )
        )
        return ExperimentToolResult(
            tool="manage_artifacts_and_lineage",
            data={"action": "create", "artifact": created.model_dump(mode="json")},
        )

    if not (args.artifact_id and args.artifact_id.strip()):
        return ExperimentToolResult(
            tool="manage_artifacts_and_lineage",
            status="error",
            error="`artifact_id` is required for this action.",
        )
    art_id = args.artifact_id.strip()

    if args.action == "inspect":
        detail = await runtime.gateway.artifacts.get_artifact(runtime.space_id, art_id)
        return ExperimentToolResult(
            tool="manage_artifacts_and_lineage",
            data={"artifact": detail},
        )

    if args.action == "promote_stage":
        if not args.stage:
            return ExperimentToolResult(
                tool="manage_artifacts_and_lineage",
                status="error",
                error="`stage` ('staging' | 'production' | 'archived') is required.",
            )
        before_stage: str | None = None
        if is_turn_journal_bound():
            prior = await runtime.gateway.artifacts.get_artifact(runtime.space_id, art_id)
            raw_stage = prior.get("stage")
            before_stage = str(raw_stage) if isinstance(raw_stage, str) and raw_stage else None
        updated = await runtime.gateway.artifacts.update_artifact_stage(
            runtime.space_id, art_id, stage=args.stage
        )
        if before_stage and before_stage != args.stage:
            record_patch_undo(
                tool="manage_artifacts_and_lineage",
                entity_type="experiment_artifact",
                entity_id=art_id,
                label=f"Promoted artifact {updated.name} to {args.stage}",
                path=build_space_resource_path(
                    runtime.space_id, "experiment-artifacts", art_id, "stage"
                ),
                before_state={"stage": before_stage},
            )
        return ExperimentToolResult(
            tool="manage_artifacts_and_lineage",
            data={"action": "promote_stage", "artifact": updated.model_dump(mode="json")},
        )

    if args.action == "soft_delete":
        deleted = await runtime.gateway.artifacts.soft_delete_artifact(runtime.space_id, art_id)
        return ExperimentToolResult(
            tool="manage_artifacts_and_lineage",
            data={"action": "soft_delete", "artifact_id": art_id, **deleted},
        )

    run_id, r_err = await runtime.resolve_run_id(args.run_id)
    if not run_id or not args.role:
        return ExperimentToolResult(
            tool="manage_artifacts_and_lineage",
            status="error",
            error=r_err or "`run_id` and `role` ('input' | 'output') are required.",
        )
    links_path = build_space_resource_path(
        runtime.space_id, "experiment-artifacts", art_id, "links"
    )
    if args.action == "link_run":
        linked = await runtime.gateway.artifacts.link_artifact_to_run(
            runtime.space_id, art_id, run_id=run_id, role=args.role
        )
        qs = urlencode({"runId": run_id, "role": args.role})
        record_turn_mutation(
            MutationRecord(
                tool="manage_artifacts_and_lineage",
                entity_type="artifact_lineage",
                entity_id=f"{art_id}:{run_id}:{args.role}",
                label=f"Linked artifact {art_id} ({args.role}) to run {run_id}",
                agent="experiment",
                undo_method="DELETE",
                undo_path=f"{links_path}?{qs}",
            )
        )
        return ExperimentToolResult(
            tool="manage_artifacts_and_lineage",
            data={"action": "link_run", "artifact_id": art_id, "run_id": run_id, **linked},
        )

    unlinked = await runtime.gateway.artifacts.unlink_artifact_from_run(
        runtime.space_id, art_id, run_id=run_id, role=args.role
    )
    record_turn_mutation(
        MutationRecord(
            tool="manage_artifacts_and_lineage",
            entity_type="artifact_lineage",
            entity_id=f"{art_id}:{run_id}:{args.role}",
            label=f"Unlinked artifact {art_id} ({args.role}) from run {run_id}",
            agent="experiment",
            undo_method="POST",
            undo_path=links_path,
            undo_body={"runId": run_id, "role": args.role},
        )
    )
    return ExperimentToolResult(
        tool="manage_artifacts_and_lineage",
        data={"action": "unlink_run", "artifact_id": art_id, "run_id": run_id, **unlinked},
    )


def build_artifacts_tools() -> tuple[ExperimentToolSpec, ...]:
    """Return the versioned CAS artifact & run-lineage tool."""
    return (
        ExperimentToolSpec(
            name="manage_artifacts_and_lineage",
            description=(
                "List, inspect, register, promote lifecycle stage (`staging`/`production`/`archived`), "
                "soft-delete, or link/unlink (`input`/`output`) versioned artifacts to runs."
            ),
            args_schema=ManageArtifactsArgs,
            risk_tier="write",
            idempotent=False,
            handler=_handle_artifacts,
            resolve_risk_tier=_artifacts_risk,
        ),
    )
