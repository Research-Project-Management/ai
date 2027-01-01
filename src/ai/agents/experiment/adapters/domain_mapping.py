"""Translate the backend wire contract into the canonical experiment domain contract."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_FIELD_NAMES: dict[str, str] = {
    "conclusionStatus": "conclusion_status",
    "paperRefId": "paper_ref_id",
    "protocolId": "protocol_id",
    "runCount": "run_count",
    "deletedAt": "deleted_at",
    "updatedAt": "updated_at",
    "experimentId": "experiment_id",
    "sweepId": "sweep_id",
    "isBaseline": "is_baseline",
    "isSota": "is_sota",
    "isFrozen": "is_frozen",
    "frozenAt": "frozen_at",
    "durationMs": "duration_ms",
    "summaryMetrics": "summary_metrics",
    "gitCommit": "git_commit",
    "createdAt": "created_at",
    "sizeBytes": "size_bytes",
    "sha256": "sha256",
    "fileNodeId": "file_node_id",
    "objectiveKey": "objective_key",
    "objectiveDirection": "objective_direction",
    "maxTrials": "max_trials",
    "trialCount": "trial_count",
    "searchSpace": "search_space",
    "runId": "run_id",
    "dockerDigest": "docker_digest",
    "baseImage": "base_image",
    "pythonVersion": "python_version",
    "cudaVersion": "cuda_version",
    "reproCommand": "repro_command",
    "attestedAt": "attested_at",
    "attestationStatus": "attestation_status",
    "workItemId": "work_item_id",
    "entityId": "entity_id",
}


def map_domain_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Map known backend field names once, at the adapter boundary.

    Domain models intentionally reject unknown fields. An unlisted wire field therefore
    fails loudly instead of becoming a hidden compatibility path.
    """

    return {_FIELD_NAMES.get(key, key): value for key, value in payload.items()}


__all__ = ["map_domain_fields"]
