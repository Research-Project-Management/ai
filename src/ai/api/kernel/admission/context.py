"""Request and run context binding for scoped execution."""

import uuid
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import Request
from pydantic import SecretStr

from ai.api.kernel.admission.security import extract_bearer_token
from ai.api.kernel.schemas import ChatRequest, ResumeRequest
from ai.shared.contracts.audit import RunAuditStore
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.space_identity import SpaceContext
from ai.shared.llm.override import LLMOverride, bind_llm_override
from ai.shared.resilience.audit_context import bind_run_audit
from ai.shared.resilience.logging import bind_log_context
from ai.shared.resilience.metrics import ToolExecutionMetrics
from ai.shared.resilience.mutations import JournalStore, bind_turn_journal
from ai.shared.resilience.tool_runner import bind_tool_metrics


@contextmanager
def bind_run_context(
    *,
    delegation_token: str = "",
    llm_override: LLMOverride | None = None,
    tool_metrics: ToolExecutionMetrics | None = None,
    mutation_journal: JournalStore | None = None,
    audit_store: RunAuditStore | None = None,
    space_id: str = "",
    trace_id: str = "",
) -> Iterator[None]:
    """Bind per-run auth, model, telemetry, journal, and logging context."""
    with (
        bind_delegation_token(delegation_token),
        bind_llm_override(llm_override),
        bind_tool_metrics(tool_metrics),
        bind_turn_journal(mutation_journal, space_id=space_id, trace_id=trace_id),
        bind_run_audit(audit_store, space_id=space_id, trace_id=trace_id),
        bind_log_context(trace_id=trace_id, space_id=space_id),
    ):
        yield


def build_space_context(
    payload: ChatRequest | ResumeRequest,
    raw_request: Request,
    x_trace_id: str | None = None,
) -> SpaceContext:
    """Build the verified space-scoped context for a request."""
    token = extract_bearer_token(raw_request)
    trace_id = (x_trace_id or "").strip() or uuid.uuid4().hex[:12]
    chat_id = payload.chat_id.strip() if payload.chat_id else ""
    return SpaceContext(
        space_id=payload.space_id,
        space_type=payload.space_type,
        chat_id=chat_id or f"stateless-{uuid.uuid4().hex[:12]}",
        page_id=payload.page_id,
        document_ids=tuple(payload.document_ids),
        delegation_token=SecretStr(token),
        trace_id=trace_id,
    )
