"""Reproducibility capsule and governance audit-log tools (Ring 1 — Application)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field

from ai.agents.experiment.capabilities.application.contracts import (
    ExperimentRiskTier,
    ExperimentToolResult,
    ExperimentToolRuntime,
    ExperimentToolSpec,
)
from ai.agents.experiment.domain.resolution import build_space_resource_path
from ai.shared.resilience.mutations import (
    MutationRecord,
    record_irreversible_mutation,
    record_turn_mutation,
)


class ManageCapsulesArgs(BaseModel):
    action: Literal["list", "inspect_bundle", "create", "attest", "delete", "audit_logs"] = Field(
        ..., description="Reproducibility capsule or governance audit-log action."
    )
    capsule_id: str | None = Field(default=None, description="Capsule UUID.")
    run_id: str | None = Field(
        default=None, description="Source run UUID or name (defaults to active run on create)."
    )
    name: str | None = Field(default=None, description="Capsule title (required on create).")
    docker_digest: str | None = Field(default=None, description="OCI image SHA-256 digest.")
    base_image: str | None = Field(default=None, description="Container base image tag.")
    python_version: str | None = Field(default=None, description="Python runtime version.")
    cuda_version: str | None = Field(default=None, description="CUDA toolkit version.")
    repro_command: str | None = Field(default=None, description="Exact reproduction CLI command.")
    git_diff_patch: str | None = Field(default=None, description="Optional uncommitted git patch.")
    env_lock_text: str | None = Field(default=None, description="Optional lockfile snapshot.")
    freeze_source_run: bool = Field(
        default=False,
        description="Irreversibly freeze the source run upon capsule creation (triggers HITL).",
    )
    observed_metrics: dict[str, float] | None = Field(
        default=None, description="Observed reproduction metrics for `attest`."
    )
    checksums_passed: bool | None = Field(
        default=None, description="Whether artifact SHA-256 checksums matched during `attest`."
    )
    tolerance: float | None = Field(
        default=None, description="Relative metric tolerance for `attest` verification."
    )
    verifier_host: str | None = Field(
        default=None, description="Host identifier performing `attest`."
    )
    entity_id: str | None = Field(
        default=None, description="Optional entity ID filter for `audit_logs`."
    )
    limit: int = Field(default=30, ge=1, le=200, description="Max audit log entries.")


def _capsules_risk(args: Mapping[str, Any]) -> ExperimentRiskTier:
    action = args.get("action")
    if action in {"list", "inspect_bundle", "audit_logs"}:
        return "read"
    if action in {"attest", "delete"}:
        return "destructive"
    if action == "create" and bool(args.get("freeze_source_run")):
        return "destructive"
    return "write"


def _describe_capsule_confirmation(args: dict[str, Any]) -> str:
    action = args.get("action", "govern")
    if action == "create" and args.get("freeze_source_run"):
        return (
            f"Confirm creating reproducibility capsule `{args.get('name', '')}` and "
            "irreversibly FREEZING its source run"
        )
    return f"Confirm `{action}` on reproducibility capsule `{args.get('capsule_id', '')}`"


async def _handle_capsules(
    runtime: ExperimentToolRuntime, args: ManageCapsulesArgs
) -> ExperimentToolResult:
    if args.action == "audit_logs":
        logs = await runtime.gateway.governance.list_audit_logs(
            runtime.space_id, entity_id=args.entity_id, limit=args.limit
        )
        return ExperimentToolResult(
            tool="manage_reproducibility_capsules",
            data={"action": "audit_logs", "count": len(logs), "audit_logs": logs},
        )

    if args.action == "list":
        run_id: str | None = None
        if args.run_id:
            run_id, r_err = await runtime.resolve_run_id(args.run_id)
            if not run_id:
                return ExperimentToolResult(
                    tool="manage_reproducibility_capsules", status="error", error=r_err
                )
        capsules = await runtime.gateway.governance.list_capsules(runtime.space_id, run_id=run_id)
        return ExperimentToolResult(
            tool="manage_reproducibility_capsules",
            data={
                "count": len(capsules),
                "capsules": [c.model_dump(mode="json") for c in capsules],
            },
        )

    if args.action == "create":
        run_id, r_err = await runtime.resolve_run_id(args.run_id)
        if not run_id:
            return ExperimentToolResult(
                tool="manage_reproducibility_capsules", status="error", error=r_err
            )
        if not (args.name and args.name.strip()):
            return ExperimentToolResult(
                tool="manage_reproducibility_capsules",
                status="error",
                error="`name` is required when creating a reproducibility capsule.",
            )
        body = {
            k: v
            for k, v in {
                "runId": run_id,
                "name": args.name.strip(),
                "dockerDigest": args.docker_digest,
                "baseImage": args.base_image,
                "pythonVersion": args.python_version,
                "cudaVersion": args.cuda_version,
                "reproCommand": args.repro_command,
                "gitDiffPatch": args.git_diff_patch,
                "envLockText": args.env_lock_text,
                "freezeSourceRun": args.freeze_source_run,
            }.items()
            if v is not None
        }
        created = await runtime.gateway.governance.create_capsule(runtime.space_id, body)
        if not args.freeze_source_run:
            record_turn_mutation(
                MutationRecord(
                    tool="manage_reproducibility_capsules",
                    entity_type="reproducibility_capsule",
                    entity_id=created.id,
                    label=f"Created capsule {created.name}",
                    agent="experiment",
                    undo_method="DELETE",
                    undo_path=build_space_resource_path(
                        runtime.space_id, "experiment-governance", "capsules", created.id
                    ),
                )
            )
        else:
            record_irreversible_mutation(
                tool="manage_reproducibility_capsules",
                entity_type="reproducibility_capsule",
                entity_id=created.id,
                label=f"Created capsule {created.name} and froze source run {run_id}",
                agent="experiment",
            )
        return ExperimentToolResult(
            tool="manage_reproducibility_capsules",
            data={"action": "create", "capsule": created.model_dump(mode="json")},
        )

    if not (args.capsule_id and args.capsule_id.strip()):
        return ExperimentToolResult(
            tool="manage_reproducibility_capsules",
            status="error",
            error="`capsule_id` is required.",
        )
    cap_id = args.capsule_id.strip()

    if args.action == "inspect_bundle":
        bundle = await runtime.gateway.governance.get_capsule_bundle(runtime.space_id, cap_id)
        return ExperimentToolResult(
            tool="manage_reproducibility_capsules",
            data={"action": "inspect_bundle", "capsule_id": cap_id, "bundle": bundle},
        )

    if args.action == "attest":
        if not args.observed_metrics:
            return ExperimentToolResult(
                tool="manage_reproducibility_capsules",
                status="error",
                error="`observed_metrics` is required when attesting a capsule reproduction.",
            )
        body = {
            k: v
            for k, v in {
                "observedMetrics": dict(args.observed_metrics),
                "checksumsPassed": args.checksums_passed,
                "tolerance": args.tolerance,
                "verifierHost": args.verifier_host,
            }.items()
            if v is not None
        }
        attested = await runtime.gateway.governance.attest_capsule(runtime.space_id, cap_id, body)
        record_irreversible_mutation(
            tool="manage_reproducibility_capsules",
            entity_type="reproducibility_capsule",
            entity_id=cap_id,
            label=f"Attested reproducibility capsule {cap_id}",
            agent="experiment",
        )
        return ExperimentToolResult(
            tool="manage_reproducibility_capsules",
            data={"action": "attest", "capsule_id": cap_id, "attestation": attested},
        )

    deleted = await runtime.gateway.governance.delete_capsule(runtime.space_id, cap_id)
    return ExperimentToolResult(
        tool="manage_reproducibility_capsules",
        data={"action": "delete", "capsule_id": cap_id, **deleted},
    )


def build_capsule_tools() -> tuple[ExperimentToolSpec, ...]:
    """Return reproducibility capsule and governance audit-log tools."""
    return (
        ExperimentToolSpec(
            name="manage_reproducibility_capsules",
            description=(
                "List capsules, inspect RO-Crate/manifest `bundle`, create reproducibility capsules, "
                "attest independent reproductions (HITL-gated), delete capsules, or query `audit_logs`."
            ),
            args_schema=ManageCapsulesArgs,
            risk_tier="write",
            idempotent=False,
            handler=_handle_capsules,
            resolve_risk_tier=_capsules_risk,
            describe_confirmation=_describe_capsule_confirmation,
        ),
    )
