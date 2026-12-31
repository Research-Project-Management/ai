"""Overflow-resilient LLM invoker with 1-shot forced session compaction retry."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.errors import GraphBubbleUp

from ai.orchestrator.context.history.compact import is_context_overflow_error
from ai.orchestrator.pipeline.execution.runners.tools import invoke_model
from ai.shared.contracts.context_policy import ContextWindowPolicy
from ai.shared.contracts.history.session import ContextBudget, ContextCompactor, SessionSummary
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import is_unexpected_tool_call_error
from ai.shared.prompting.composer import build_prompt_message

logger = logging.getLogger(__name__)


class OverflowResilientInvoker:
    """Invokes a ChatRunnable with sliding-window projection and 1-shot overflow compaction retry."""

    def __init__(
        self,
        *,
        llm: ChatRunnable,
        context_policy: ContextWindowPolicy,
        compactor: ContextCompactor,
    ) -> None:
        self._llm = llm
        self._context_policy = context_policy
        self._compactor = compactor

    async def invoke(
        self,
        *,
        state: WorkflowState,
        config: RunnableConfig,
        system_prompt: str,
        call_cfg: RunnableConfig,
        budget: ContextBudget | None,
        tools: Sequence[BaseTool] = (),
        extra_messages: Sequence[BaseMessage] = (),
    ) -> tuple[AIMessage, RunUsage, SessionSummary | None]:
        """Invoke LLM once (optionally with tools) + 1-shot forced compaction retry on overflow."""
        messages = state.get("messages", [])
        summary = state.get("session_summary")
        windowed = self._context_policy.select_messages(messages, summary=summary, budget=budget)
        prompt_messages: list[BaseMessage] = [
            build_prompt_message(system_prompt),
            *windowed,
            *extra_messages,
        ]
        try:
            response, usage = await invoke_model(
                llm=self._llm,
                tools=tools,
                prompt_messages=prompt_messages,
                config=call_cfg,
            )
            return response, usage, None
        except GraphBubbleUp:
            raise
        except Exception as exc:
            if not tools and is_unexpected_tool_call_error(exc):
                retry_no_tool: list[BaseMessage] = [
                    build_prompt_message(
                        system_prompt,
                        suffix="CRITICAL: Respond in plain text only. Do NOT invoke any function or tool.",
                    ),
                    *windowed,
                    *extra_messages,
                ]
                response, usage = await invoke_model(
                    llm=self._llm,
                    tools=(),
                    prompt_messages=retry_no_tool,
                    config=call_cfg,
                )
                return response, usage, None
            if not is_context_overflow_error(exc):
                raise
            logger.warning(
                "Context overflow detected; forcing session compaction and retrying once"
            )
            forced = await self._compactor.compact(
                messages,
                existing=summary,
                config=config,
                budget=budget,
                force=True,
                reason="overflow",
            )
            if forced.summary is None:
                raise
            retry_windowed = self._context_policy.select_messages(
                messages, summary=forced.summary, budget=budget
            )
            retry_prompt: list[BaseMessage] = [
                build_prompt_message(system_prompt),
                *retry_windowed,
                *extra_messages,
            ]
            response, usage = await invoke_model(
                llm=self._llm,
                tools=tools,
                prompt_messages=retry_prompt,
                config=call_cfg,
            )
            return response, usage.merge(forced.usage), forced.summary


__all__ = ["OverflowResilientInvoker"]
