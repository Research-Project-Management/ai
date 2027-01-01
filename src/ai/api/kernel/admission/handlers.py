"""Application-wide exception translation for unclassified failures."""

import logging
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ai.shared.contracts.errors import sanitize_error_message
from ai.shared.output.response import assemble_error_response

logger = logging.getLogger(__name__)


async def handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
    """Return the canonical safe envelope while preserving the full server log context."""
    trace_id = (request.headers.get("X-Trace-Id") or uuid4().hex).strip()
    logger.exception(
        "Unhandled AI service exception (trace_id=%s, path=%s)",
        trace_id,
        request.url.path,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    response = assemble_error_response(
        code="internal_failure",
        message=sanitize_error_message(exc),
        trace_id=trace_id,
        retryable=False,
        action="none",
    )
    return JSONResponse(status_code=500, content=response.model_dump(mode="json"))


def register_exception_handlers(app: FastAPI) -> None:
    """Register only the catch-all handler; typed HTTP errors keep their domain response."""
    app.add_exception_handler(Exception, handle_unexpected_exception)


__all__ = ["handle_unexpected_exception", "register_exception_handlers"]
