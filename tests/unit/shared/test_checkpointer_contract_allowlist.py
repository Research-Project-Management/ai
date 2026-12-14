"""Tests for persisted workflow contract registration."""

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from ai.shared.contracts.governance import GovernanceAuditEvent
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
