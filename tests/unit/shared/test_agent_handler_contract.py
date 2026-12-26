from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.workflow.state import WorkflowState


async def _async_handler(
    state: WorkflowState, config: RunnableConfig
) -> dict[str, object]:
    return {"state": dict(state), "config": dict(config)}


def _sync_handler(
    state: WorkflowState, config: RunnableConfig
) -> dict[str, object]:
    return {"state": dict(state), "config": dict(config)}


class _AsyncRunnable:
    async def ainvoke(
        self, input: WorkflowState, *, config: RunnableConfig
    ) -> dict[str, object]:
        return {"input": dict(input), "config": dict(config)}


class _SyncRunnable:
    def ainvoke(
        self, input: WorkflowState, *, config: RunnableConfig
    ) -> dict[str, object]:
        return {"input": dict(input), "config": dict(config)}


def test_agent_definition_accepts_async_function_and_runnable() -> None:
    function_definition = AgentDefinition(
        name="async_worker", description="Async worker", handler=_async_handler
    )
    runnable_definition = AgentDefinition(
        name="async_runnable", description="Async runnable", handler=_AsyncRunnable()
    )

    assert function_definition.handler is _async_handler
    assert isinstance(runnable_definition.handler, _AsyncRunnable)


def test_agent_registry_is_the_immutable_catalog_source() -> None:
    definition = AgentDefinition(
        name="async_worker", description="Async worker", handler=_async_handler
    )
    registry = AgentRegistry([definition])

    assert registry.get("async_worker") is definition
    assert registry.names == frozenset({"async_worker"})
    assert registry.without(frozenset({"missing"})) is registry
    with pytest.raises(FrozenInstanceError):
        registry._definitions = ()
    with pytest.raises(TypeError):
        registry._by_name["other"] = definition


@pytest.mark.parametrize("handler", [_sync_handler, _SyncRunnable()])
def test_agent_definition_rejects_sync_handlers_at_registration(handler: object) -> None:
    with pytest.raises(ValidationError, match="Agent handler must implement async"):
        AgentDefinition(name="sync_worker", description="Sync worker", handler=handler)
