"""Tests for persisted workflow contract registration."""

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from ai.shared.contracts.governance import GovernanceAuditEvent
from ai.shared.contracts.workflow.runtime import RuntimeSnapshot
from ai.shared.persistence.checkpointer import _ALLOWED_MSGPACK_MODULES


def test_governance_audit_event_is_checkpoint_serializable() -> None:
    serializer = JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_MODULES)
    event = GovernanceAuditEvent(
        run_id="run-1",
        phase="execution",
        status="allow",
        policy_ids=("coordination",),
        reason="coordination status: ready",
    )

    type_tag, payload = serializer.dumps_typed(event)

    assert type_tag == "msgpack"
    assert payload


def test_runtime_snapshot_round_trips_through_checkpoint_serializer() -> None:
    serializer = JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_MODULES)
    snapshot = RuntimeSnapshot.start("run-1").transition("planning", round_index=1)

    encoded = serializer.dumps_typed(snapshot)
    restored = serializer.loads_typed(encoded)

    assert restored == snapshot
