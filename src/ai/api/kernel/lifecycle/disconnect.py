"""Synchronous HTTP disconnect control for an active graph run."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import Request

from ai.orchestrator.runtime import PreparedRun, RuntimePipeline
from ai.shared.resilience.timeout.propagation import attach_budget

logger = logging.getLogger(__name__)


class ClientDisconnected(Exception):
    """The synchronous HTTP consumer left before its graph run completed."""


async def invoke_until_disconnect(
    pipeline: RuntimePipeline,
    raw_request: Request,
    prepared: PreparedRun,
    timeout_seconds: float,
) -> Any:
    """Cancel a synchronous graph run when its only HTTP consumer leaves."""
    run = asyncio.create_task(
        pipeline.invoke(
            prepared.graph,
            prepared.graph_input,
            attach_budget(prepared.run_config, timeout_seconds),
            timeout_seconds=timeout_seconds,
            run_id=prepared.space.trace_id,
        )
    )

    async def watch_disconnect() -> None:
        while True:
            message = await raw_request.receive()
            if message["type"] == "http.disconnect":
                return

    watcher = asyncio.create_task(watch_disconnect())
    try:
        done, _ = await asyncio.wait((run, watcher), return_when=asyncio.FIRST_COMPLETED)
        if run in done:
            return await run
        await watcher
        logger.info("Sync client disconnected for trace=%s", prepared.space.trace_id)
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        raise ClientDisconnected
    except asyncio.CancelledError:
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)
        raise
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)


__all__ = ["ClientDisconnected", "invoke_until_disconnect"]
