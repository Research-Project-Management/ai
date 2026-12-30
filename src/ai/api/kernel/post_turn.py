"""Post-turn lifecycle hooks: cross-agent corpus cache invalidation & leased background compaction."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.run_control import (
    LeaseUnavailableError,
    RunUsage,
    ThreadBusyError,
    ThreadLease,
    ThreadLeaseStore,
)
from ai.shared.contracts.session import ContextBudget, ContextCompactor, SessionSummary
from ai.shared.llm.catalog import resolve_context_window
from ai.shared.resilience.corpus import bump_corpus_version
from ai.shared.resilience.mutations import JournalStore
from ai.shared.resilience.task_tracker import BackgroundTaskTracker

logger = logging.getLogger(__name__)

_CORPUS_MUTATION_AGENTS = frozenset({"library", "editor"})
_CORPUS_MUTATION_TOOLS = frozenset({"sync_assets_to_page"})


async def invalidate_corpus_on_mutations(
    redis_client: Any | None,
    journal: JournalStore | None,
    *,
    space_id: str,
    trace_id: str,
) -> bool:
    """Bump the space RAG corpus epoch when Library/Editor/Page-sync mutations occurred in a turn."""
    if redis_client is None or journal is None or not space_id.strip() or not trace_id.strip():
        return False
    mutations = journal.list_mutations(space_id, trace_id)
    if not any(
        m.agent in _CORPUS_MUTATION_AGENTS or m.tool in _CORPUS_MUTATION_TOOLS for m in mutations
    ):
        return False
    return await bump_corpus_version(redis_client, space_id)


async def _run_background_compaction(
    *,
    compactor: ContextCompactor,
    graph: CompiledStateGraph,
    run_config: RunnableConfig,
    model_name: str,
    thread_leases: ThreadLeaseStore | None,
    space_id: str,
    chat_id: str,
) -> None:
    lease: ThreadLease | None = None
    try:
        if thread_leases is not None and space_id.strip() and chat_id.strip():
            try:
                lease = await thread_leases.acquire(space_id, chat_id)
            except (ThreadBusyError, LeaseUnavailableError):
                # Next turn already acquired the thread; its initializer will compact safely.
                return

        snapshot = await graph.aget_state(run_config)
        if snapshot.interrupts:
            return
        values = snapshot.values if isinstance(snapshot.values, dict) else {}
        raw_msgs = values.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            return
        messages = [m for m in raw_msgs if isinstance(m, BaseMessage)]
        if not messages:
            return
        raw_existing = values.get("session_summary")
        existing = raw_existing if isinstance(raw_existing, SessionSummary) else None
        active_model = str(values.get("model_id") or model_name or "")
        budget = ContextBudget.for_context_window(resolve_context_window(active_model))
        next_summary = await compactor.compact(
            messages,
            existing=existing,
            config=run_config,
            budget=budget,
            reason="post_turn",
        )
        if next_summary.summary is not None:
            existing_usage = values.get("usage")
            base_usage = existing_usage if isinstance(existing_usage, RunUsage) else RunUsage()
            await graph.aupdate_state(
                run_config,
                {
                    "session_summary": next_summary.summary,
                    "usage": base_usage.merge(next_summary.usage),
                },
            )
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        logger.debug("Post-turn background compaction skipped: %s", exc)
    finally:
        if lease is not None:
            await lease.release()


def schedule_post_turn_compaction(
    *,
    tasks: BackgroundTaskTracker | None,
    compactor: ContextCompactor | None,
    graph: CompiledStateGraph,
    run_config: RunnableConfig,
    model_name: str = "",
    stateless: bool = False,
    thread_leases: ThreadLeaseStore | None = None,
    space_id: str = "",
    chat_id: str = "",
) -> None:
    """Spawn a tracked, lease-protected off-critical-path session compaction job after turn end."""
    if stateless or compactor is None or graph.checkpointer is None:
        return
    if not HarnessProfile.from_config(run_config).execution_governor:
        return
    coro = _run_background_compaction(
        compactor=compactor,
        graph=graph,
        run_config=run_config,
        model_name=model_name,
        thread_leases=thread_leases,
        space_id=space_id,
        chat_id=chat_id,
    )
    try:
        task = asyncio.create_task(coro)
    except RuntimeError:
        coro.close()
        return
    if tasks is not None:
        tasks.track(task)


__all__ = [
    "invalidate_corpus_on_mutations",
    "schedule_post_turn_compaction",
]
