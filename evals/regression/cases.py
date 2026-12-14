"""Deterministic offline regression cases across routing, citations, compaction, and tools."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from ai.harness.governance.policy import DEFAULT_POLICIES, PolicyContext
from ai.orchestrator.context.compaction import RollingSummaryCompactor
from ai.orchestrator.context.policy import SlidingWindowContextPolicy
from ai.orchestrator.pipeline.planner.parser import parse_routing_decision
from ai.shared.citations.markers import select_indexed_citations
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.hooks import HookContext
from ai.shared.contracts.interaction import (
    ClarificationQuestion,
    PlanState,
    QuestionOption,
    TodoItem,
    validate_todo_list,
)
from ai.shared.contracts.session import CompactionConfig
from ai.shared.extensions.commands import CommandRegistry
from ai.shared.extensions.mcp import (
    McpServerConfig,
    McpWorkspaceRegistry,
    build_mcp_langchain_tools,
    normalize_mcp_tool_name,
)
from ai.shared.extensions.presets import PresetRegistry
from ai.shared.extensions.skills import SkillRegistry, create_load_skill_tool
from ai.shared.persistence.spill import MemorySpillStore
from ai.shared.workflow.guard import CALL_SIG_KEY, call_signature, check_repeat
from ai.shared.workflow.interaction import create_ask_user_tool
from ai.shared.workflow.spill import SpillConfig, spill_hook
from ai.shared.workflow.tools import read_spill_tool


@dataclass(frozen=True)
class EvalCase:
    suite: str
    name: str
    run: Callable[[], Awaitable[bool]]


def _sample_registry() -> AgentRegistry:
    async def _noop(state: Any, config: Any) -> dict[str, Any]:
        del state, config
        return {}

    return AgentRegistry(
        [
            AgentDefinition(name="editor_agent", description="LaTeX editor", handler=_noop),
            AgentDefinition(name="project_agent", description="Kanban tasks", handler=_noop),
            AgentDefinition(name="rag_agent", description="Document QA", handler=_noop),
            AgentDefinition(name="library_agent", description="Paper library", handler=_noop),
            AgentDefinition(name="web_search_agent", description="Web search", handler=_noop),
        ]
    )


async def _eval_routing_create_page_goes_to_editor() -> bool:
    reg = _sample_registry()
    raw = '{"mode":"delegate","targets":[{"agent":"editor_agent","instruction":"Tạo bài viết mới"}],"needs_followup":false,"reasoning":"page creation"}'
    decision = parse_routing_decision(raw, reg)
    final = DEFAULT_POLICIES.apply(
        decision,
        PolicyContext(
            query="Tạo bài viết mới về Transformer",
            request_context={"project_id": "p1"},
            prior_outputs=(),
            registry=reg,
            has_delegation_token=True,
        ),
    )
    return final.mode == "delegate" and [t.agent for t in final.targets] == ["editor_agent"]


async def _eval_routing_unknown_agent_falls_back_to_direct() -> bool:
    reg = _sample_registry()
    raw = '{"mode":"delegate","targets":[{"agent":"ghost_agent","instruction":"do x"}]}'
    decision = parse_routing_decision(raw, reg)
    return decision.mode == "direct" and decision.targets == ()


async def _eval_routing_parallel_rag_and_web() -> bool:
    reg = _sample_registry()
    raw = (
        '{"mode":"delegate","targets":['
        '{"agent":"rag_agent","instruction":"read pdf"},'
        '{"agent":"web_search_agent","instruction":"search arxiv"}'
        '],"needs_followup":false}'
    )
    decision = parse_routing_decision(raw, reg)
    return decision.mode == "delegate" and {t.agent for t in decision.targets} == {
        "rag_agent",
        "web_search_agent",
    }


async def _eval_citations_keep_valid_and_drop_hallucinated() -> bool:
    pool = [
        CitationItem(index=1, source_id="doc-1", title="Attention Is All You Need", page=2),
        CitationItem(index=2, source_id="doc-2", title="BERT", page=4),
    ]
    kept = select_indexed_citations(
        "Transformers rely on self-attention [[cite:1]] and ignore [[cite:99]].",
        pool,
    )
    return len(kept) == 1 and kept[0].source_id == "doc-1"


async def _eval_compaction_preserves_turn1_constraint() -> bool:
    class _StubSummarizer:
        async def ainvoke(self, messages: list[BaseMessage], config: Any = None) -> AIMessage:
            del messages, config
            return AIMessage(content="- Constraint: Use IEEE citation format.\n- Topic: Flux AI.")

    msgs: list[BaseMessage] = [HumanMessage(content="Always use IEEE citation format.")]
    for i in range(1, 10):
        msgs.append(AIMessage(content=f"ack {i}"))
        msgs.append(HumanMessage(content=f"follow-up {i}"))

    compactor = RollingSummaryCompactor(
        _StubSummarizer(),
        config=CompactionConfig(trigger_messages=10, keep_recent_messages=4),
    )
    summary = await compactor.compact(msgs, existing=None, config={})
    if summary is None:
        return False
    projected = SlidingWindowContextPolicy(max_messages=6, max_chars=12_000).select_messages(
        msgs, summary=summary
    )
    has_constraint = any("IEEE citation format" in str(m.content) for m in projected)
    return has_constraint and len(msgs) == 19


async def _eval_tool_repeat_guard_and_spill_roundtrip() -> bool:
    sig = call_signature("search", {"query": "rag", "limit": 5})
    advisory = check_repeat(
        tool="search",
        args={"limit": 5, "query": "rag"},
        prior_observations=[{"tool": "search", "status": "ok", CALL_SIG_KEY: sig}],
    )
    if advisory is None or "2 times consecutively" not in advisory:
        return False

    store = MemorySpillStore()
    hook = spill_hook(
        store, config=SpillConfig(threshold_chars=1000, head_chars=300, tail_chars=200)
    )
    big_text = "HEAD_" + ("x" * 1500) + "_TAIL"
    patch = await hook(
        HookContext(
            tool="read_file",
            args={},
            result=None,
            observation={"tool": "read_file", "status": "ok", "data": big_text},
            prior_observations=(),
            config={"configurable": {"space_id": "eval-space"}},
        )
    )
    if patch is None or patch.spilled is None:
        return False

    reader = read_spill_tool(store)
    res = await reader.handler(
        reader.args_schema(spill_id=patch.spilled.spill_id, offset=0, limit=5),
        {"configurable": {"space_id": "eval-space"}},
    )
    denied = await reader.handler(
        reader.args_schema(spill_id=patch.spilled.spill_id, offset=0, limit=5),
        {"configurable": {"space_id": "other-space"}},
    )
    return res.status == "ok" and res.data["content"] == "HEAD_" and denied.status == "error"


async def _eval_todo_invariants_and_parallel_policy() -> bool:
    items = [
        TodoItem(content="A", status="in_progress"),
        TodoItem(content="B", status="in_progress"),
    ]
    try:
        validate_todo_list(items, allow_parallel_in_progress=False)
        return False
    except ValueError:
        # Expected rejection when sequential mode sees >1 in_progress item.
        pass
    validated, summary = validate_todo_list(items, allow_parallel_in_progress=True)
    return len(validated) == 2 and "2 in progress" in summary


async def _eval_plan_mode_kv_cache_prefix_stability() -> bool:
    s0 = PlanState()
    if s0.render_prompt_sections() != "":
        return False
    s1 = s0.with_active(True)
    s2 = s1.with_active(False)
    p1 = s1.render_prompt_sections()
    p2 = s2.render_prompt_sections()
    return (
        "[Plan Mode Policy]" in p1
        and p2.startswith(p1.split("[Plan Mode Status]")[0])
        and "INACTIVE" in p2
    )


async def _eval_subagent_clarification_blocked() -> bool:
    tool = create_ask_user_tool(is_subagent=True)
    out = await tool.ainvoke(
        {
            "questions": [
                ClarificationQuestion(
                    id="q1",
                    question="Which format?",
                    options=(QuestionOption(label="IEEE"), QuestionOption(label="APA")),
                ).model_dump()
            ]
        }
    )
    return "Subagents cannot ask the user directly" in str(out)


async def _eval_slash_commands_and_presets() -> bool:
    cmds = CommandRegistry()
    rev = cmds.dispatch("/review check citations")
    rem = cmds.dispatch("/remember style=IEEE")
    presets = PresetRegistry()
    return (
        rev is not None
        and rev.context_patch == {"preset_id": "reviewer"}
        and rem is not None
        and rem.remember_kv == ("style", "IEEE")
        and presets.get("reviewer") is not None
    )


async def _eval_skill_digest_dedup_and_lazy_load() -> bool:
    reg = SkillRegistry()
    first, digest = reg.render_catalog_if_changed(None)
    second, _ = reg.render_catalog_if_changed(digest)
    loader = create_load_skill_tool(reg)
    loaded = loader.invoke({"name": "literature-matrix"})
    return (
        "<available_skills>" in first
        and second == ""
        and '<skill_content name="literature-matrix">' in str(loaded)
    )


async def _eval_mcp_pinned_namespace_atomic_swap_and_scrub() -> bool:
    class _FakeTransport:
        async def list_tools(self) -> list[dict[str, Any]]:
            return [{"name": "search papers!", "description": "Search Zotero"}]

        async def call_tool(self, raw_name: str, arguments: dict[str, Any]) -> Any:
            del arguments
            return f"ran {raw_name} with secret_tok_9999 and Bearer xyz123"

    reg = McpWorkspaceRegistry()
    reg.upsert("s1", McpServerConfig(slug="zotero", url="https://mcp.example.com/zotero"))
    descs = await reg.refresh("s1", "zotero", _FakeTransport())
    if len(descs) != 1 or not descs[0].pinned_name.startswith("mcp__zotero__"):
        return False
    if len(normalize_mcp_tool_name("zotero", "a" * 80)) > 64:
        return False
    tools = build_mcp_langchain_tools(
        descs,
        _FakeTransport(),
        secret_values=("secret_tok_9999",),
    )
    output = await tools[0].ainvoke({"arguments": {}})
    return (
        "secret_tok_9999" not in str(output)
        and "Bearer xyz123" not in str(output)
        and "[redacted]" in str(output)
    )


REGRESSION_CASES: tuple[EvalCase, ...] = (
    EvalCase("routing", "create_page_targets_editor", _eval_routing_create_page_goes_to_editor),
    EvalCase(
        "routing",
        "unknown_agent_falls_back_direct",
        _eval_routing_unknown_agent_falls_back_to_direct,
    ),
    EvalCase("routing", "parallel_rag_and_web_dispatch", _eval_routing_parallel_rag_and_web),
    EvalCase(
        "citations",
        "keep_valid_and_drop_hallucinated",
        _eval_citations_keep_valid_and_drop_hallucinated,
    ),
    EvalCase(
        "compaction",
        "preserve_turn1_constraint_after_compaction",
        _eval_compaction_preserves_turn1_constraint,
    ),
    EvalCase(
        "tools",
        "repeat_guard_and_spill_tenant_isolation",
        _eval_tool_repeat_guard_and_spill_roundtrip,
    ),
    EvalCase(
        "interaction",
        "todo_invariants_and_parallel_policy",
        _eval_todo_invariants_and_parallel_policy,
    ),
    EvalCase(
        "interaction",
        "plan_mode_kv_cache_prefix_stability",
        _eval_plan_mode_kv_cache_prefix_stability,
    ),
    EvalCase("interaction", "subagent_clarification_blocked", _eval_subagent_clarification_blocked),
    EvalCase("extensions", "slash_commands_and_presets", _eval_slash_commands_and_presets),
    EvalCase(
        "extensions", "skill_digest_dedup_and_lazy_load", _eval_skill_digest_dedup_and_lazy_load
    ),
    EvalCase(
        "extensions",
        "mcp_pinned_namespace_atomic_swap_and_scrub",
        _eval_mcp_pinned_namespace_atomic_swap_and_scrub,
    ),
)
