"""Exercise real specialist modules through the Orchestrator with deterministic doubles."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import cast

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from ai.agents.library.adapters.gateway.contracts import LibraryGateway
from ai.agents.library.module import build_library_module
from ai.agents.web_search.module import build_web_search_module
from ai.orchestrator.graph import build_root_graph
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.llm.factory import ChatRunnable
from ai.shared.workflow.plan import ToolAgentConfig


def _text(value: LanguageModelInput) -> str:
    if isinstance(value, list):
        return "\n".join(str(getattr(message, "content", message)) for message in value)
    return str(value)


async def _run() -> dict[str, object]:
    library_calls: list[str] = []
    web_calls: list[str] = []
    router_calls: list[str] = []

    def library_llm(value: LanguageModelInput) -> AIMessage:
        library_calls.append(_text(value))
        return AIMessage(content="Library agent produced controlled evidence.")

    def web_llm(value: LanguageModelInput) -> AIMessage:
        web_calls.append(_text(value))
        return AIMessage(content="Web search agent produced controlled evidence.")

    def router(value: LanguageModelInput) -> AIMessage:
        router_calls.append(_text(value))
        if len(router_calls) == 1:
            return AIMessage(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "targets": [
                            {"agent": "library_agent", "instruction": "Find relevant papers"},
                            {"agent": "web_search_agent", "instruction": "Cross-check public sources"},
                        ],
                        "needs_followup": False,
                    }
                )
            )
        return AIMessage(content=json.dumps({"mode": "synthesize"}))

    library = build_library_module(
        llm=cast(ChatRunnable, RunnableLambda(library_llm)),
        gateway=cast(LibraryGateway, object()),
        agent_config=ToolAgentConfig(max_steps=2),
    )
    web_search = build_web_search_module(
        llm=cast(ChatRunnable, RunnableLambda(web_llm)),
        allow_remote=False,
    )
    graph = build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content="Controlled synthesis of both agents.")),
        orchestrator_llm=RunnableLambda(router),
        registry=AgentRegistry([library.agent_definition, web_search.agent_definition]),
    )

    with bind_delegation_token("real-specialist-controlled"):
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="Find and cross-check papers about multi-agent systems.")]},
            config={"configurable": {"harness_profile": "bare"}},
        )

    outputs = result.get("agent_outputs", [])
    observed_agents = {output.agent for output in outputs}
    checks = {
        "library_module_invoked": bool(library_calls) and "library_agent" in observed_agents,
        "web_search_module_invoked": bool(web_calls) and "web_search_agent" in observed_agents,
        "agent_contracts_normalized": all(output.status == "ok" for output in outputs),
        "orchestrator_synthesized": result.get("final_response") == "Controlled synthesis of both agents.",
        "no_remote_web_access": not web_search_calls_contain_remote(web_calls),
    }
    return {
        "dataset": "flux-real-specialist-module-doubles",
        "scope": "real_agent_modules_controlled_provider",
        "passed": int(all(checks.values())),
        "cases": 1,
        "checks": checks,
        "observed_agents": sorted(observed_agents),
        "router_calls": len(router_calls),
        "library_llm_calls": len(library_calls),
        "web_llm_calls": len(web_calls),
        "route": result.get("route"),
        "note": "Real library/web-search modules; deterministic LLMs, disabled remote web, no live provider.",
    }


def web_search_calls_contain_remote(calls: list[str]) -> bool:
    return any("http://" in call or "https://" in call for call in calls)


def main() -> int:
    payload = asyncio.run(_run())
    output = Path("evals/research/orchestrator_real_specialist_probe_2026-12-14.json")
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["passed"] == payload["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
