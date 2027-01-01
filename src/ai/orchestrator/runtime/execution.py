"""Raw graph execution primitives shared by sync, stream, and background runs."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from ai.orchestrator.runtime.spec import RunSpec
from ai.shared.resilience.timeout.propagation import remaining_seconds

CANCEL_CHECK_INTERVAL_SECONDS = 0.05


class RuntimeExecutionCancelled(Exception):
    """Raised when a caller requests cooperative cancellation of graph execution."""


class RuntimeExecution:
    """Run the graph without knowing anything about HTTP or event formatting."""

    async def events(self, spec: RunSpec) -> AsyncIterator[Any]:
        """Yield raw LangGraph events under deadline and cancellation control."""
        event_stream = spec.graph.astream_events(
            spec.graph_input, config=spec.run_config, version="v2"
        )
        deadline = remaining_seconds(spec.run_config)

        async def wait_for_cancel() -> None:
            registry = spec.cancel_registry
            if registry is None or not spec.space_id:
                return
            while not await registry.is_cancelled(spec.space_id, spec.chat_id):
                await asyncio.sleep(CANCEL_CHECK_INTERVAL_SECONDS)

        async def next_raw_event() -> Any:
            return await event_stream.__anext__()

        async def iterate_with_cancel() -> AsyncIterator[Any]:
            next_event = asyncio.create_task(next_raw_event())
            cancel_waiter = asyncio.create_task(wait_for_cancel())
            try:
                while True:
                    done, _ = await asyncio.wait(
                        (next_event, cancel_waiter),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if cancel_waiter in done:
                        next_event.cancel()
                        await asyncio.gather(next_event, return_exceptions=True)
                        raise RuntimeExecutionCancelled
                    try:
                        event = next_event.result()
                    except StopAsyncIteration:
                        # Normal completion of the raw graph event stream.
                        return
                    yield event
                    next_event = asyncio.create_task(next_raw_event())
            finally:
                for task in (next_event, cancel_waiter):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(next_event, cancel_waiter, return_exceptions=True)

        if spec.cancel_registry is None or not spec.space_id:
            if deadline is None:
                async for event in event_stream:
                    yield event
            else:
                async with asyncio.timeout(deadline):
                    async for event in event_stream:
                        yield event
            return

        if deadline is None:
            async for event in iterate_with_cancel():
                yield event
        else:
            async with asyncio.timeout(deadline):
                async for event in iterate_with_cancel():
                    yield event


__all__ = [
    "CANCEL_CHECK_INTERVAL_SECONDS",
    "RuntimeExecution",
    "RuntimeExecutionCancelled",
]
