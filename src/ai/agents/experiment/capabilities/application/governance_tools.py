"""Governance tools: protocols, HPO sweeps, and reproducibility capsules (Ring 1 — Application)."""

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
from ai.agents.experiment.domain.models import MetricDirection, SweepMethod, SweepStatus
from ai.agents.experiment.domain.resolution import (
    build_space_resource_path,
    resolve_protocol_ref,
    resolve_sweep_ref,
)
from ai.shared.resilience.mutations import (
    MutationRecord,
    is_turn_journal_bound,
    record_irreversible_mutation,
    record_patch_undo,
    record_turn_mutation,
)


class ProtocolStepInput(BaseModel):
    order: int = Field(default=1, ge=1)
    title: str = Field(..., min_length=1)
    instruction: str = ""
    verification: str | None = None
    completed: bool = False


class ManageProtocolsArgs(BaseModel):
    action: Literal["list", "create", "update_steps", "delete"] = Field(
        ..., description="Protocol query or mutation."
    )
    protocol_id: str | None = Field(
        default=None, description="Protocol UUID, code (e.g. 'PROT-01'), or title."
    )
    code: str | None = Field(default=None, description="Protocol code (required on create).")
    title: str | None = Field(default=None, description="Protocol title (required on create).")
    version: str | None = Field(default=None, description="Protocol version string (e.g. '1.0').")
    doi: str | None = Field(default=None, description="Optional external protocol DOI.")
    abstract: str | None = Field(default=None, description="Protocol summary/abstract.")
    steps: list[ProtocolStepInput] = Field(
        default_factory=list, description="Ordered protocol verification steps."
    )


class ManageSweepsArgs(BaseModel):
    action: Literal["list", "create", "ask_trial", "analysis", "update", "delete"] = Field(
        ..., description="Hyperparameter sweep operation."
    )
    sweep_id: str | None = Field(default=None, description="Sweep UUID or name.")
    experiment_id: str | None = Field(
        default=None, description="Experiment UUID, code, or name (defaults to active experiment)."
    )
    name: str | None = Field(default=None, description="Sweep name (required on create).")
    method: SweepMethod | None = Field(
        default=None, description="Search strategy ('grid', 'random', 'bayesian', 'manual')."
    )
    status: SweepStatus | None = Field(
        default=None, description="Sweep lifecycle state ('active', 'paused', 'completed')."
    )
    objective_key: str | None = Field(
        default=None, description="Primary metric key to optimize (required on create)."
    )
    objective_direction: MetricDirection | None = Field(
        default=None, description="Optimization goal ('maximize' or 'minimize')."
    )
    max_trials: int | None = Field(default=None, ge=1, description="Maximum trials budget.")
    search_space: dict[str, Any] | None = Field(
        default=None, description="Parameter search space specification dictionary."
    )
    run_name: str | None = Field(default=None, description="Optional run name for `ask_trial`.")
    device: str | None = Field(default=None, description="Optional device label for `ask_trial`.")
    tags: list[str] = Field(default_factory=list, description="Optional tags for `ask_trial`.")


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


def _protocols_risk(args: Mapping[str, Any]) -> ExperimentRiskTier:
    action = args.get("action")
    if action == "list":
        return "read"
    if action == "delete":
        return "destructive"
    return "write"


async def _handle_protocols(
    runtime: ExperimentToolRuntime, args: ManageProtocolsArgs
) -> ExperimentToolResult:
    protocols = await runtime.gateway.governance.list_protocols(runtime.space_id)
    if args.action == "list":
        return ExperimentToolResult(
            tool="manage_protocols",
            data={
                "count": len(protocols),
                "protocols": [p.model_dump(mode="json") for p in protocols],
            },
        )

    if args.action == "create":
        if not (args.code and args.code.strip()) or not (args.title and args.title.strip()):
            return ExperimentToolResult(
                tool="manage_protocols",
                status="error",
                error="`code` and `title` are required when creating a protocol.",
            )
        body = {
            k: v
            for k, v in {
                "code": args.code.strip(),
                "title": args.title.strip(),
                "version": args.version,
                "doi": args.doi,
                "abstract": args.abstract,
                "steps": [s.model_dump(mode="json") for s in args.steps] if args.steps else None,
            }.items()
            if v is not None
        }
        created = await runtime.gateway.governance.create_protocol(runtime.space_id, body)
        record_turn_mutation(
            MutationRecord(
                tool="manage_protocols",
                entity_type="experiment_protocol",
                entity_id=created.id,
                label=f"Created protocol {created.code or created.title}",
                agent="experiment",
                undo_method="DELETE",
                undo_path=build_space_resource_path(
                    runtime.space_id, "experiment-governance", "protocols", created.id
                ),
            )
        )
        return ExperimentToolResult(
            tool="manage_protocols",
            data={"action": "create", "protocol": created.model_dump(mode="json")},
        )

    if not (args.protocol_id and args.protocol_id.strip()):
        return ExperimentToolResult(
            tool="manage_protocols",
            status="error",
            error="`protocol_id` (UUID, code, or title) is required.",
        )
    matched = resolve_protocol_ref(args.protocol_id, protocols)
    if matched.ambiguous:
        return ExperimentToolResult(tool="manage_protocols", status="error", error=matched.error)
    prot_obj = matched.match
    prot_id = prot_obj.id if prot_obj is not None else args.protocol_id.strip()

    if args.action == "update_steps":
        step_dicts = [s.model_dump(mode="json") for s in args.steps]
        updated = await runtime.gateway.governance.update_protocol_steps(
            runtime.space_id, prot_id, step_dicts
        )
        if prot_obj is not None and is_turn_journal_bound():
            record_patch_undo(
                tool="manage_protocols",
                entity_type="experiment_protocol",
                entity_id=prot_id,
                label=f"Updated steps on protocol {updated.code or updated.title}",
                path=build_space_resource_path(
                    runtime.space_id, "experiment-governance", "protocols", prot_id, "steps"
                ),
                before_state={"steps": [s.model_dump(mode="json") for s in prot_obj.steps]},
            )
        return ExperimentToolResult(
            tool="manage_protocols",
            data={"action": "update_steps", "protocol": updated.model_dump(mode="json")},
        )

    deleted = await runtime.gateway.governance.delete_protocol(runtime.space_id, prot_id)
    return ExperimentToolResult(
        tool="manage_protocols",
        data={"action": "delete", "protocol_id": prot_id, **deleted},
    )


def _sweeps_risk(args: Mapping[str, Any]) -> ExperimentRiskTier:
    action = args.get("action")
    if action in {"list", "analysis"}:
        return "read"
    if action == "delete":
        return "destructive"
    return "write"


async def _handle_sweeps(
    runtime: ExperimentToolRuntime, args: ManageSweepsArgs
) -> ExperimentToolResult:
    exp_id: str | None = None
    if args.experiment_id:
        exp_id, err = await runtime.resolve_experiment_id(args.experiment_id)
        if not exp_id:
            return ExperimentToolResult(tool="manage_sweeps", status="error", error=err)

    if args.action == "list":
        sweeps = await runtime.gateway.governance.list_sweeps(
            runtime.space_id, experiment_id=exp_id
        )
        return ExperimentToolResult(
            tool="manage_sweeps",
            data={"count": len(sweeps), "sweeps": [s.model_dump(mode="json") for s in sweeps]},
        )

    if args.action == "create":
        target_exp, e_err = await runtime.resolve_experiment_id(args.experiment_id)
        if not target_exp:
            return ExperimentToolResult(tool="manage_sweeps", status="error", error=e_err)
        if not (args.name and args.name.strip()) or not (
            args.objective_key and args.objective_key.strip()
        ):
            return ExperimentToolResult(
                tool="manage_sweeps",
                status="error",
                error="`name` and `objective_key` are required when creating a sweep.",
            )
        body = {
            k: v
            for k, v in {
                "experimentId": target_exp,
                "name": args.name.strip(),
                "method": args.method or "bayesian",
                "objectiveKey": args.objective_key.strip(),
                "objectiveDirection": args.objective_direction or "minimize",
                "maxTrials": args.max_trials,
                "searchSpace": args.search_space,
            }.items()
            if v is not None
        }
        created = await runtime.gateway.governance.create_sweep(runtime.space_id, body)
        record_turn_mutation(
            MutationRecord(
                tool="manage_sweeps",
                entity_type="experiment_sweep",
                entity_id=created.id,
                label=f"Created sweep {created.name}",
                agent="experiment",
                undo_method="DELETE",
                undo_path=build_space_resource_path(
                    runtime.space_id, "experiment-governance", "sweeps", created.id
                ),
            )
        )
        return ExperimentToolResult(
            tool="manage_sweeps",
            data={"action": "create", "sweep": created.model_dump(mode="json")},
        )

    if not (args.sweep_id and args.sweep_id.strip()):
        return ExperimentToolResult(
            tool="manage_sweeps", status="error", error="`sweep_id` (UUID or name) is required."
        )
    sweeps = await runtime.gateway.governance.list_sweeps(runtime.space_id, experiment_id=exp_id)
    matched = resolve_sweep_ref(args.sweep_id, sweeps)
    if matched.ambiguous:
        return ExperimentToolResult(tool="manage_sweeps", status="error", error=matched.error)
    sweep_obj = matched.match
    sweep_id = sweep_obj.id if sweep_obj is not None else args.sweep_id.strip()

    if args.action == "analysis":
        analysis = await runtime.gateway.governance.get_sweep_analysis(runtime.space_id, sweep_id)
        cite = runtime.make_citation(
            source_id=f"sweep:{sweep_id}",
            title=f"Sweep Analysis ({sweep_obj.name if sweep_obj else sweep_id})",
            snippet="Hyperparameter importance and trial convergence statistics.",
        )
        return ExperimentToolResult(
            tool="manage_sweeps",
            data={"action": "analysis", "sweep_id": sweep_id, "analysis": analysis},
            citations=(cite,),
        )

    if args.action == "ask_trial":
        trial_body = {
            k: v
            for k, v in {
                "runName": args.run_name,
                "device": args.device,
                "tags": args.tags or None,
            }.items()
            if v is not None
        }
        suggestion = await runtime.gateway.governance.ask_sweep_trial(
            runtime.space_id, sweep_id, trial_body
        )
        return ExperimentToolResult(
            tool="manage_sweeps",
            data={"action": "ask_trial", "sweep_id": sweep_id, "trial": suggestion},
        )

    if args.action == "update":
        patch = {
            k: v
            for k, v in {
                "name": args.name,
                "status": args.status,
                "maxTrials": args.max_trials,
            }.items()
            if v is not None
        }
        if not patch:
            return ExperimentToolResult(
                tool="manage_sweeps",
                status="error",
                error="Provide at least one of `name`, `status`, or `max_trials` to update.",
            )
        updated = await runtime.gateway.governance.update_sweep(runtime.space_id, sweep_id, patch)
        if sweep_obj is not None and is_turn_journal_bound():
            snap = {
                "name": sweep_obj.name,
                "status": sweep_obj.status,
                "maxTrials": sweep_obj.max_trials,
            }
            record_patch_undo(
                tool="manage_sweeps",
                entity_type="experiment_sweep",
                entity_id=sweep_id,
                label=f"Updated sweep {updated.name}",
                path=build_space_resource_path(
                    runtime.space_id, "experiment-governance", "sweeps", sweep_id
                ),
                before_state={k: snap[k] for k in patch if k in snap},
            )
        return ExperimentToolResult(
            tool="manage_sweeps",
            data={"action": "update", "sweep": updated.model_dump(mode="json")},
        )

    deleted = await runtime.gateway.governance.delete_sweep(runtime.space_id, sweep_id)
    return ExperimentToolResult(
        tool="manage_sweeps",
        data={"action": "delete", "sweep_id": sweep_id, **deleted},
    )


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


def build_governance_tools() -> tuple[ExperimentToolSpec, ...]:
    """Return the 3 governance tools (protocols, HPO sweeps, reproducibility capsules)."""
    return (
        ExperimentToolSpec(
            name="manage_protocols",
            description=("List, create, update step checklists, or delete experimental protocols."),
            args_schema=ManageProtocolsArgs,
            risk_tier="write",
            idempotent=False,
            handler=_handle_protocols,
            resolve_risk_tier=_protocols_risk,
        ),
        ExperimentToolSpec(
            name="manage_sweeps",
            description=(
                "List, create, suggest next trial (`ask_trial`), inspect parameter-importance "
                "`analysis`, pause/complete, or delete hyperparameter sweeps."
            ),
            args_schema=ManageSweepsArgs,
            risk_tier="write",
            idempotent=False,
            handler=_handle_sweeps,
            resolve_risk_tier=_sweeps_risk,
        ),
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
