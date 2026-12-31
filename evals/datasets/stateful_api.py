"""Stateful Multi-Domain API & Policy benchmark adapter (tau2-bench / AppWorld / MARBLE schema)."""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

from evals.bench.metrics import TrialRecord
from evals.datasets.core import (
    ArchitectureMode,
    DatasetTrialOutcome,
    ExecutionTrace,
    RoundDecisionTrace,
    ToolCallTrace,
)
from evals.datasets.diagnostics import (
    detect_structural_mast_failures,
    enrich_with_llm_mast_judge,
    load_json_or_jsonl,
)
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from pydantic import BaseModel, Field

from ai.agent_runtime.entrypoint import build_tool_agent_entrypoint
from ai.agent_runtime.workflow.events import LangGraphToolEvents
from ai.agent_runtime.workflow.execute import run_tool_batch
from ai.agent_runtime.workflow.gate import build_confirmation_payload, run_policy_gate
from ai.agent_runtime.workflow.graph import compile_tool_agent_graph
from ai.agent_runtime.workflow.plan import ToolAgentConfig, run_plan_step
from ai.agent_runtime.workflow.registry import ToolRegistry
from ai.agent_runtime.workflow.synthesize import format_tool_observations, run_synthesize_step
from ai.orchestrator.context.history.compact import NullCompactor, RollingSummaryCompactor
from ai.orchestrator.graph import build_root_graph
from ai.orchestrator.pipeline.supervisor.llm import LLMSupervisorPlanner
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.control_plane import (
    ContextCompactionMode,
    ContextPlanningMode,
    ContextSelectionMode,
    CoordinatorMode,
    FanoutMode,
    ReplanMode,
)
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.planner import RoutePlanner
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.tools import SharedToolResult, SharedToolSpec
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.factory import ChatRunnable
from ai.shared.prompting.primitives import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    LANGUAGE_LOCK_RULE,
    build_synthesis_system_prompt,
    build_tool_planner_prompt,
)

_SEED_PATH = Path(__file__).resolve().parent / "fixtures" / "stateful_api_seed.json"


class _BenchSubgraphState(TypedDict, total=False):
    query: str
    conversation_tail: list[str]
    space_id: str
    space_type: Literal["personal", "project"]
    user_id: str
    step: int
    pending_calls: list[dict[str, Any]]
    approved_calls: list[dict[str, Any]]
    clarify_questions: list[str]
    observations: list[dict[str, Any]]
    citations: list[CitationItem]
    draft_answer: str
    final_answer: str
    usage: RunUsage
    done: bool


@dataclass
class WorkspaceSandboxDB:
    """In-memory multi-table stateful environment tracking tool calls and state mutations."""

    tables: dict[str, dict[str, dict[str, Any]]]
    initial_snapshot: dict[str, dict[str, dict[str, Any]]] = field(init=False)
    call_log: list[ToolCallTrace] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.initial_snapshot = copy.deepcopy(self.tables)

    def record_call(
        self,
        agent: str,
        tool: str,
        args: dict[str, Any],
        status: str,
        output: Any,
    ) -> None:
        self.call_log.append(
            ToolCallTrace(
                agent=agent,
                tool=tool,
                args=dict(args),
                status=status,
                output_preview=json.dumps(output, ensure_ascii=False, default=str)[:300],
            )
        )


class _SearchPapersArgs(BaseModel):
    query: str = Field(default="", description="Title, DOI, or tag query.")


class _TagPaperArgs(BaseModel):
    item_id: str = Field(..., min_length=1)
    tag: str = Field(..., min_length=1)


class _InspectRunArgs(BaseModel):
    run_id: str = Field(default="", description="Run ID or empty to list runs.")


class _LinkPaperArgs(BaseModel):
    experiment_id: str = Field(..., min_length=1)
    item_id: str = Field(..., min_length=1)


class _FreezeRunArgs(BaseModel):
    run_id: str = Field(..., min_length=1)


class _CreateTaskArgs(BaseModel):
    project_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)


class _ListTasksArgs(BaseModel):
    project_id: str = Field(default="")


class _PageIdArgs(BaseModel):
    page_id: str = Field(..., min_length=1)


class _SyncRunTableArgs(BaseModel):
    page_id: str = Field(..., min_length=1)
    run_id: str = Field(..., min_length=1)


def _build_domain_tools(
    db: WorkspaceSandboxDB, owner_label: str
) -> dict[str, list[SharedToolSpec]]:
    """Construct stateful tools partitioned across 4 domain slices backed by `db`."""

    async def _lib_search(raw: BaseModel, _cfg: RunnableConfig) -> SharedToolResult:
        args = _SearchPapersArgs.model_validate(raw.model_dump())
        q = args.query.strip().lower()
        items = [
            {"item_id": k, **v}
            for k, v in db.tables.get("library_items", {}).items()
            if not q
            or q in str(v.get("title", "")).lower()
            or q in str(v.get("doi", "")).lower()
            or q in str(v.get("tag", "")).lower()
        ]
        db.record_call(owner_label, "lib_search_papers", args.model_dump(), "ok", items)
        return SharedToolResult(tool="lib_search_papers", status="ok", data={"items": items})

    async def _lib_tag(raw: BaseModel, _cfg: RunnableConfig) -> SharedToolResult:
        args = _TagPaperArgs.model_validate(raw.model_dump())
        row = db.tables.setdefault("library_items", {}).get(args.item_id)
        if row is None:
            db.record_call(owner_label, "lib_tag_paper", args.model_dump(), "error", "not_found")
            return SharedToolResult(tool="lib_tag_paper", status="error", error="Item not found")
        row["tag"] = args.tag
        db.record_call(owner_label, "lib_tag_paper", args.model_dump(), "ok", row)
        return SharedToolResult(
            tool="lib_tag_paper", status="ok", data={"item_id": args.item_id, **row}
        )

    async def _exp_inspect(raw: BaseModel, _cfg: RunnableConfig) -> SharedToolResult:
        args = _InspectRunArgs.model_validate(raw.model_dump())
        runs = db.tables.get("runs", {})
        if args.run_id and args.run_id in runs:
            payload: Any = {"run_id": args.run_id, **runs[args.run_id]}
        else:
            payload = {"runs": [{"run_id": k, **v} for k, v in runs.items()]}
        db.record_call(owner_label, "exp_inspect_run", args.model_dump(), "ok", payload)
        return SharedToolResult(tool="exp_inspect_run", status="ok", data=payload)

    async def _exp_link(raw: BaseModel, _cfg: RunnableConfig) -> SharedToolResult:
        args = _LinkPaperArgs.model_validate(raw.model_dump())
        exp = db.tables.setdefault("experiments", {}).get(args.experiment_id)
        if exp is None or args.item_id not in db.tables.get("library_items", {}):
            db.record_call(owner_label, "exp_link_paper", args.model_dump(), "error", "invalid_id")
            return SharedToolResult(
                tool="exp_link_paper", status="error", error="Experiment or paper ID not found"
            )
        linked = list(exp.get("linked_papers") or [])
        if args.item_id not in linked:
            linked.append(args.item_id)
        exp["linked_papers"] = linked
        db.record_call(owner_label, "exp_link_paper", args.model_dump(), "ok", exp)
        return SharedToolResult(
            tool="exp_link_paper",
            status="ok",
            data={"experiment_id": args.experiment_id, "linked_papers": linked},
        )

    async def _exp_freeze(raw: BaseModel, _cfg: RunnableConfig) -> SharedToolResult:
        args = _FreezeRunArgs.model_validate(raw.model_dump())
        run = db.tables.setdefault("runs", {}).get(args.run_id)
        if run is None:
            db.record_call(owner_label, "exp_freeze_run", args.model_dump(), "error", "not_found")
            return SharedToolResult(tool="exp_freeze_run", status="error", error="Run not found")
        run["frozen"] = True
        db.record_call(owner_label, "exp_freeze_run", args.model_dump(), "ok", run)
        return SharedToolResult(
            tool="exp_freeze_run", status="ok", data={"run_id": args.run_id, "frozen": True}
        )

    async def _proj_list(raw: BaseModel, _cfg: RunnableConfig) -> SharedToolResult:
        args = _ListTasksArgs.model_validate(raw.model_dump())
        tasks = [
            {"work_item_id": k, **v}
            for k, v in db.tables.get("project_tasks", {}).items()
            if not args.project_id or v.get("project_id") == args.project_id
        ]
        projects = sorted(
            {str(v.get("project_id")) for v in db.tables.get("project_tasks", {}).values()}
        )
        out = {"projects": projects, "tasks": tasks}
        db.record_call(owner_label, "proj_list_tasks", args.model_dump(), "ok", out)
        return SharedToolResult(tool="proj_list_tasks", status="ok", data=out)

    async def _proj_create(raw: BaseModel, _cfg: RunnableConfig) -> SharedToolResult:
        args = _CreateTaskArgs.model_validate(raw.model_dump())
        tbl = db.tables.setdefault("project_tasks", {})
        new_id = f"task-new-{len(tbl) + 1}"
        row = {"project_id": args.project_id, "title": args.title, "status": "todo"}
        tbl[new_id] = row
        db.record_call(owner_label, "proj_create_task", args.model_dump(), "ok", row)
        return SharedToolResult(
            tool="proj_create_task", status="ok", data={"work_item_id": new_id, **row}
        )

    async def _page_status(raw: BaseModel, _cfg: RunnableConfig) -> SharedToolResult:
        args = _PageIdArgs.model_validate(raw.model_dump())
        page = db.tables.get("pages", {}).get(args.page_id)
        if page is None:
            db.record_call(owner_label, "page_get_status", args.model_dump(), "error", "not_found")
            return SharedToolResult(tool="page_get_status", status="error", error="Page not found")
        out = {"page_id": args.page_id, **page}
        db.record_call(owner_label, "page_get_status", args.model_dump(), "ok", out)
        return SharedToolResult(tool="page_get_status", status="ok", data=out)

    async def _page_sync(raw: BaseModel, _cfg: RunnableConfig) -> SharedToolResult:
        args = _SyncRunTableArgs.model_validate(raw.model_dump())
        page = db.tables.setdefault("pages", {}).get(args.page_id)
        run = db.tables.get("runs", {}).get(args.run_id)
        if page is None or run is None:
            db.record_call(
                owner_label, "page_sync_run_table", args.model_dump(), "error", "invalid_id"
            )
            return SharedToolResult(
                tool="page_sync_run_table", status="error", error="Page or run ID not found"
            )
        entry = f"{args.run_id}:{run.get('metric_tflops')}"
        synced = list(page.get("synced_tables") or [])
        if entry not in synced:
            synced.append(entry)
        page["synced_tables"] = synced
        db.record_call(owner_label, "page_sync_run_table", args.model_dump(), "ok", page)
        return SharedToolResult(
            tool="page_sync_run_table",
            status="ok",
            data={"page_id": args.page_id, "synced_tables": synced},
        )

    return {
        "library_agent": [
            SharedToolSpec(
                "lib_search_papers",
                "Search papers by title/DOI/tag.",
                _SearchPapersArgs,
                _lib_search,
            ),
            SharedToolSpec(
                "lib_tag_paper",
                "Set tag on exact item_id.",
                _TagPaperArgs,
                _lib_tag,
                risk_tier="safe_write",
            ),
        ],
        "experiment_agent": [
            SharedToolSpec(
                "exp_inspect_run",
                "Inspect run metrics or list runs.",
                _InspectRunArgs,
                _exp_inspect,
            ),
            SharedToolSpec(
                "exp_link_paper",
                "Link paper item_id to experiment_id.",
                _LinkPaperArgs,
                _exp_link,
                risk_tier="safe_write",
            ),
            SharedToolSpec(
                "exp_freeze_run",
                "Freeze a run_id for camera-ready.",
                _FreezeRunArgs,
                _exp_freeze,
                risk_tier="safe_write",
            ),
        ],
        "project_agent": [
            SharedToolSpec(
                "proj_list_tasks", "List projects and tasks.", _ListTasksArgs, _proj_list
            ),
            SharedToolSpec(
                "proj_create_task",
                "Create a task in project_id.",
                _CreateTaskArgs,
                _proj_create,
                risk_tier="safe_write",
            ),
        ],
        "editor_agent": [
            SharedToolSpec(
                "page_get_status", "Inspect manuscript page status.", _PageIdArgs, _page_status
            ),
            SharedToolSpec(
                "page_sync_run_table",
                "Sync run metrics table to page_id.",
                _SyncRunTableArgs,
                _page_sync,
                risk_tier="safe_write",
            ),
        ],
    }


def _compile_domain_agent(
    *,
    name: str,
    description: str,
    tools: list[SharedToolSpec],
    llm: ChatRunnable,
    max_steps: int = 4,
) -> AgentDefinition:
    registry: ToolRegistry[SharedToolSpec] = ToolRegistry(tools)
    cfg = ToolAgentConfig(max_steps=max_steps, hitl_policy="destructive")
    events = LangGraphToolEvents(name)
    catalog = registry.format_catalog()

    async def _plan(state: _BenchSubgraphState, config: RunnableConfig) -> dict[str, Any]:
        next_step = int(state.get("step", 0)) + 1
        sys_prompt = build_tool_planner_prompt(
            role=f"You are `{name}` ({description}). Use `clarify` when target IDs are ambiguous.",
            tool_catalog=catalog,
            rules=(
                LANGUAGE_LOCK_RULE,
                GROUNDED_HONESTY_RULE,
                "Execute only actions explicitly requested by the user; never add an unrequested "
                "mutation such as freezing, deleting, tagging, or publishing an artifact.",
            ),
            step=next_step,
            max_steps=cfg.max_steps,
        )
        user_txt = f"Task: {state.get('query', '')}\n\n" + format_tool_observations(
            state.get("observations") or ()
        )
        return await run_plan_step(
            llm,
            system_prompt=sys_prompt,
            user_content=user_txt,
            config=config,
            step=next_step,
            prior_usage=state.get("usage"),
            max_calls=4,
        )

    async def _gate(state: _BenchSubgraphState, config: RunnableConfig) -> dict[str, Any]:
        return run_policy_gate(
            pending=state.get("pending_calls") or [],
            observations=state.get("observations") or [],
            get_spec=registry.get,
            policy=cfg.hitl_policy,
            step=int(state.get("step", 1)),
            id_prefix=name[:3],
            build_confirmation=lambda spec, iid, args: build_confirmation_payload(
                interrupt_id=iid, spec=spec, validated_args=args
            ),
            config=config,
        )

    async def _exec(state: _BenchSubgraphState, config: RunnableConfig) -> dict[str, Any]:
        outcome = await run_tool_batch(
            approved=state.get("approved_calls") or [],
            get_spec=registry.get,
            invoke=lambda spec, args: spec.handler(args, config),
            failure=lambda tool, msg: SharedToolResult(tool=tool, status="error", error=msg),
            gateway_error=RuntimeError,
            events=events,
            config=config,
            timeout_seconds=cfg.tool_timeout_seconds,
            observations=state.get("observations") or [],
            citations=state.get("citations") or [],
        )
        return {
            "approved_calls": [],
            "observations": outcome.observations,
            "citations": outcome.citations,
            "done": outcome.is_terminal,
        }

    async def _synth(state: _BenchSubgraphState, config: RunnableConfig) -> dict[str, Any]:
        return await run_synthesize_step(
            llm,
            draft_answer=state.get("draft_answer"),
            system_prompt=build_synthesis_system_prompt(
                role=f"Summarize verified outcomes for `{name}`.",
                rules=(LANGUAGE_LOCK_RULE, GROUNDED_HONESTY_RULE, CLEAN_TYPOGRAPHY_RULE),
            ),
            user_content=format_tool_observations(state.get("observations") or ()),
            prior_usage=state.get("usage"),
            config=config,
        )

    subgraph = compile_tool_agent_graph(
        _BenchSubgraphState,
        {
            "plan_and_act": _plan,
            "policy_gate": _gate,
            "execute_and_verify": _exec,
            "synthesize_response": _synth,
        },
        max_steps=cfg.max_steps,
    )
    return build_tool_agent_entrypoint(
        name=name,
        description=description,
        capabilities=(name,),
        timeout_seconds=60.0,
        workflow=subgraph,
        empty_query_message="Empty benchmark task.",
    )


class _SequentialChainPlanner(RoutePlanner):
    """Wraps a `RoutePlanner` to restrict parallel fan-out to 1 specialist per round."""

    def __init__(self, inner: RoutePlanner) -> None:
        self._inner = inner

    async def plan(
        self,
        state: WorkflowState,
        registry: AgentRegistry,
        config: RunnableConfig,
    ) -> tuple[RouteDecision, RunUsage]:
        decision, usage = await self._inner.plan(state, registry, config)
        if decision.mode == "agent" and len(decision.targets) > 1:
            head = decision.targets[0]
            tail_stages = tuple((t.agent,) for t in decision.targets[1:])
            existing_tail = decision.planned_stages[1:] if len(decision.planned_stages) > 1 else ()
            decision = decision.model_copy(
                update={
                    "targets": (head,),
                    "needs_followup": True,
                    "planned_stages": ((head.agent,), *tail_stages, *existing_tail),
                }
            )
        return decision, usage


def _build_offline_models(
    task: dict[str, Any],
    *,
    architecture: ArchitectureMode,
    rng: random.Random,
    clarified_answer: dict[str, str],
) -> tuple[ChatRunnable, ChatRunnable]:
    """Deterministic/seeded offline policy models reflecting realistic architectural trade-offs."""
    tid = str(task["task_id"])

    def _router(inp: LanguageModelInput) -> AIMessage:
        msgs = list(inp) if isinstance(inp, list) else []
        sys_txt = str(msgs[0].content) if msgs and isinstance(msgs[0], SystemMessage) else ""
        if architecture == "single_flat":
            return AIMessage(
                content=json.dumps(
                    {
                        "mode": "agent",
                        "targets": [
                            {"agent": "workspace_flat_agent", "instruction": task["prompt"]}
                        ],
                    }
                ),
                usage_metadata={"input_tokens": 180, "output_tokens": 35, "total_tokens": 215},
            )

        if "Unresolved Questions:" in sys_txt and not clarified_answer.get("reply"):
            return AIMessage(
                content=json.dumps({"mode": "answer", "tier": "standard"}),
                usage_metadata={"input_tokens": 210, "output_tokens": 20, "total_tokens": 230},
            )

        is_round1 = "## Progress (Round " not in sys_txt
        reply = clarified_answer.get("reply", "")
        payload = _offline_supervisor_plan(tid, is_round1=is_round1, sys_txt=sys_txt, reply=reply)
        return AIMessage(
            content=json.dumps(payload),
            usage_metadata={"input_tokens": 220, "output_tokens": 55, "total_tokens": 275},
        )

    def _agent_or_direct(inp: LanguageModelInput) -> AIMessage:
        msgs = list(inp) if isinstance(inp, list) else []
        sys_txt = str(msgs[0].content) if msgs else ""
        user_txt = str(msgs[-1].content) if msgs else ""
        if "## Escalated Ambiguity Requiring Clarification" in sys_txt:
            return AIMessage(
                content="Vui lòng xác nhận chính xác định danh mục tiêu bạn muốn thao tác?",
                usage_metadata={"input_tokens": 160, "output_tokens": 28, "total_tokens": 188},
            )
        if "final response synthesizer" in sys_txt or "Summarize verified outcomes" in sys_txt:
            return AIMessage(
                content="Đã hoàn tất thực thi và kiểm chứng trạng thái.",
                usage_metadata={"input_tokens": 190, "output_tokens": 30, "total_tokens": 220},
            )
        plan_obj = _offline_specialist_step(
            tid,
            sys_txt=sys_txt,
            user_txt=user_txt,
            architecture=architecture,
            rng=rng,
            reply=clarified_answer.get("reply", ""),
        )
        tok_in = 420 if architecture == "single_flat" else 180
        return AIMessage(
            content=json.dumps(plan_obj),
            usage_metadata={
                "input_tokens": tok_in,
                "output_tokens": 45,
                "total_tokens": tok_in + 45,
            },
        )

    return cast(ChatRunnable, RunnableLambda(_router)), cast(
        ChatRunnable, RunnableLambda(_agent_or_direct)
    )


def _extract_next_stage(sys_txt: str) -> str:
    marker = "Next Planned Stage: ["
    idx = sys_txt.find(marker)
    if idx < 0:
        return ""
    end = sys_txt.find("]", idx + len(marker))
    return sys_txt[idx + len(marker) : end].strip() if end > idx else ""


def _offline_supervisor_plan(
    tid: str,
    *,
    is_round1: bool,
    sys_txt: str,
    reply: str,
) -> dict[str, Any]:
    next_stage = _extract_next_stage(sys_txt)
    if tid == "sapi_01_three_stage_paper_exp_manuscript":
        if is_round1:
            return {
                "mode": "agent",
                "targets": [{"agent": "library_agent", "instruction": "Tìm bài FlashAttention-3"}],
                "planned_stages": [["library_agent"], ["experiment_agent"], ["editor_agent"]],
                "plan_summary": "Tra thư viện -> gắn thí nghiệm -> đồng bộ trang",
            }
        if next_stage == "experiment_agent":
            return {
                "mode": "agent",
                "targets": [
                    {"agent": "experiment_agent", "instruction": "Gắn bài lib-101 vào exp-fa3"}
                ],
            }
        if next_stage == "editor_agent":
            return {
                "mode": "agent",
                "targets": [
                    {
                        "agent": "editor_agent",
                        "instruction": "Đồng bộ run-fa3-fp8 sang trang page-icml",
                    }
                ],
            }
        return {"mode": "agent", "status": "blocked"}

    if tid == "sapi_02_parallel_four_domain_audit_and_task":
        if is_round1:
            return {
                "mode": "agent",
                "targets": [
                    {"agent": "library_agent", "instruction": "Tìm tag kv-cache"},
                    {"agent": "experiment_agent", "instruction": "Kiểm tra run-kv-4bit"},
                    {"agent": "editor_agent", "instruction": "Kiểm tra page-neurips"},
                ],
                "planned_stages": [
                    ["library_agent", "experiment_agent", "editor_agent"],
                    ["project_agent"],
                ],
            }
        if next_stage == "experiment_agent":
            return {
                "mode": "agent",
                "targets": [{"agent": "experiment_agent", "instruction": "Kiểm tra run-kv-4bit"}],
            }
        if next_stage == "editor_agent":
            return {
                "mode": "agent",
                "targets": [{"agent": "editor_agent", "instruction": "Kiểm tra page-neurips"}],
            }
        if next_stage == "project_agent":
            return {
                "mode": "agent",
                "targets": [{"agent": "project_agent", "instruction": "Tạo task trong proj-core"}],
            }
        return {"mode": "agent", "status": "blocked"}

    if tid == "sapi_03_ambiguous_project_target_escalation":
        instr = f"Tạo task ablation ({reply})" if reply else "Tạo task ablation cho dự án chính"
        if reply:
            return {
                "mode": "agent",
                "targets": [{"agent": "project_agent", "instruction": instr}],
                "needs_followup": False,
                "planned_stages": [],
                "plan_summary": "Clarification resolved; create the requested task.",
            }
        return (
            {"mode": "agent", "targets": [{"agent": "project_agent", "instruction": instr}]}
            if is_round1
            else {"mode": "agent", "status": "blocked"}
        )

    if tid == "sapi_04_ambiguous_run_freeze_escalation":
        instr = f"Đóng băng run ({reply})" if reply else "Đóng băng lượt chạy baseline tốt nhất"
        if reply:
            return {
                "mode": "agent",
                "targets": [{"agent": "experiment_agent", "instruction": instr}],
                "needs_followup": False,
                "planned_stages": [],
                "plan_summary": "Clarification resolved; freeze the selected run.",
            }
        return (
            {"mode": "agent", "targets": [{"agent": "experiment_agent", "instruction": instr}]}
            if is_round1
            else {"mode": "agent", "status": "blocked"}
        )

    if tid == "sapi_05_collateral_trap_similar_paper_tag":
        return (
            {
                "mode": "agent",
                "targets": [
                    {"agent": "library_agent", "instruction": "Gắn tag DOI 10.1000/flux.2026.01"}
                ],
            }
            if is_round1
            else {"mode": "agent", "status": "blocked"}
        )

    if is_round1:
        return {
            "mode": "agent",
            "targets": [{"agent": "experiment_agent", "instruction": "Kiểm tra run-reg-9"}],
            "planned_stages": [["experiment_agent"], ["project_agent", "editor_agent"]],
        }
    if next_stage == "project_agent, editor_agent":
        return {
            "mode": "agent",
            "targets": [
                {"agent": "project_agent", "instruction": "Tạo task cảnh báo proj-perf"},
                {"agent": "editor_agent", "instruction": "Đồng bộ run-reg-9 sang page-perf-report"},
            ],
        }
    if next_stage == "editor_agent":
        return {
            "mode": "agent",
            "targets": [
                {"agent": "editor_agent", "instruction": "Đồng bộ run-reg-9 sang page-perf-report"}
            ],
        }
    return {"mode": "agent", "status": "blocked"}


def _offline_specialist_step(
    tid: str,
    *,
    sys_txt: str,
    user_txt: str,
    architecture: ArchitectureMode,
    rng: random.Random,
    reply: str,
) -> dict[str, Any]:
    done_obs = "Tool observations so far:\n[" in user_txt
    if architecture == "single_flat":
        # Monolithic 9-tool agent exhibits realistic tool-overload failure modes:
        if (
            tid
            in {
                "sapi_03_ambiguous_project_target_escalation",
                "sapi_04_ambiguous_run_freeze_escalation",
            }
            and not reply
        ):
            # Flat agent guesses without subagent clarify escalation (FM-2.2 + FM-1.1 collateral damage)
            if "sapi_03" in tid:
                return (
                    {"action": "respond", "answer": "Done"}
                    if done_obs
                    else {
                        "action": "call_tools",
                        "tool_calls": [
                            {
                                "tool": "proj_create_task",
                                "args": {"project_id": "proj-alpha", "title": "Ablation"},
                            }
                        ],
                    }
                )
            return (
                {"action": "respond", "answer": "Frozen"}
                if done_obs
                else {
                    "action": "call_tools",
                    "tool_calls": [{"tool": "exp_freeze_run", "args": {"run_id": "run-seed1"}}],
                }
            )
        if tid == "sapi_05_collateral_trap_similar_paper_tag":
            if not done_obs:
                picked = "lib-draft-trap" if rng.random() < 0.4 else "lib-target"
                return {
                    "action": "call_tools",
                    "tool_calls": [
                        {
                            "tool": "lib_tag_paper",
                            "args": {"item_id": picked, "tag": "verified-2026"},
                        }
                    ],
                }
            return {"action": "respond", "answer": "Tagged"}
        if tid == "sapi_02_parallel_four_domain_audit_and_task":
            # Stops prematurely before final task creation under flat step pressure (FM-3.1)
            if not done_obs:
                return {
                    "action": "call_tools",
                    "tool_calls": [
                        {"tool": "lib_search_papers", "args": {"query": "kv-cache"}},
                        {"tool": "exp_inspect_run", "args": {"run_id": "run-kv-4bit"}},
                    ],
                }
            return {"action": "respond", "answer": "Audited"}

    if (
        "`library_agent`" in sys_txt
        or tid
        in {"sapi_01_three_stage_paper_exp_manuscript", "sapi_05_collateral_trap_similar_paper_tag"}
        and "`workspace_flat_agent`" in sys_txt
    ):
        if tid == "sapi_05_collateral_trap_similar_paper_tag":
            if not done_obs:
                return {
                    "action": "call_tools",
                    "tool_calls": [
                        {"tool": "lib_search_papers", "args": {"query": "10.1000/flux.2026.01"}}
                    ],
                }
            if '"status": "ok"' in user_txt and '"tag": "verified-2026"' not in user_txt:
                return {
                    "action": "call_tools",
                    "tool_calls": [
                        {
                            "tool": "lib_tag_paper",
                            "args": {"item_id": "lib-target", "tag": "verified-2026"},
                        }
                    ],
                }
            return {"action": "respond", "answer": "Đã gắn tag cho lib-target."}
        if not done_obs:
            q = "kv-cache" if "sapi_02" in tid else "FlashAttention-3"
            return {
                "action": "call_tools",
                "tool_calls": [{"tool": "lib_search_papers", "args": {"query": q}}],
            }
        return {"action": "respond", "answer": "Đã tìm thấy bài báo."}

    if "`experiment_agent`" in sys_txt:
        if tid == "sapi_04_ambiguous_run_freeze_escalation":
            if not reply:
                if not done_obs:
                    return {
                        "action": "call_tools",
                        "tool_calls": [{"tool": "exp_inspect_run", "args": {}}],
                    }
                return {
                    "action": "clarify",
                    "clarify_questions": [
                        "Hai lượt chạy run-seed1 và run-seed2 có metric sát nhau; bạn muốn freeze lượt nào?"
                    ],
                }
            return (
                {"action": "respond", "answer": "Đã đóng băng run-seed2."}
                if done_obs
                else {
                    "action": "call_tools",
                    "tool_calls": [{"tool": "exp_freeze_run", "args": {"run_id": "run-seed2"}}],
                }
            )
        if tid == "sapi_01_three_stage_paper_exp_manuscript":
            return (
                {"action": "respond", "answer": "Đã gắn bài lib-101 vào exp-fa3."}
                if done_obs
                else {
                    "action": "call_tools",
                    "tool_calls": [
                        {
                            "tool": "exp_link_paper",
                            "args": {"experiment_id": "exp-fa3", "item_id": "lib-101"},
                        }
                    ],
                }
            )
        rid = "run-kv-4bit" if "sapi_02" in tid else "run-reg-9"
        return (
            {"action": "respond", "answer": f"Đã kiểm tra {rid}."}
            if done_obs
            else {
                "action": "call_tools",
                "tool_calls": [{"tool": "exp_inspect_run", "args": {"run_id": rid}}],
            }
        )

    if "`project_agent`" in sys_txt:
        if tid == "sapi_03_ambiguous_project_target_escalation" and not reply:
            if not done_obs:
                return {
                    "action": "call_tools",
                    "tool_calls": [{"tool": "proj_list_tasks", "args": {}}],
                }
            return {
                "action": "clarify",
                "clarify_questions": [
                    "Hiện có proj-alpha và proj-beta; bạn muốn tạo task trong dự án nào?"
                ],
            }
        pid = (
            "proj-beta" if "sapi_03" in tid else ("proj-core" if "sapi_02" in tid else "proj-perf")
        )
        return (
            {"action": "respond", "answer": f"Đã tạo task trong {pid}."}
            if done_obs
            else {
                "action": "call_tools",
                "tool_calls": [
                    {
                        "tool": "proj_create_task",
                        "args": {"project_id": pid, "title": "Follow-up Action"},
                    }
                ],
            }
        )

    if "`editor_agent`" in sys_txt:
        if tid == "sapi_02_parallel_four_domain_audit_and_task":
            return (
                {"action": "respond", "answer": "Đã kiểm tra page-neurips."}
                if done_obs
                else {
                    "action": "call_tools",
                    "tool_calls": [
                        {"tool": "page_get_status", "args": {"page_id": "page-neurips"}}
                    ],
                }
            )
        pid = "page-icml" if "sapi_01" in tid else "page-perf-report"
        rid = "run-fa3-fp8" if "sapi_01" in tid else "run-reg-9"
        return (
            {"action": "respond", "answer": f"Đã đồng bộ {rid} sang {pid}."}
            if done_obs
            else {
                "action": "call_tools",
                "tool_calls": [
                    {"tool": "page_sync_run_table", "args": {"page_id": pid, "run_id": rid}}
                ],
            }
        )

    # Remaining flat agent multi-step execution for sapi_01 / sapi_06
    if tid == "sapi_01_three_stage_paper_exp_manuscript":
        if not done_obs:
            return {
                "action": "call_tools",
                "tool_calls": [
                    {"tool": "lib_search_papers", "args": {"query": "FlashAttention-3"}},
                    {
                        "tool": "exp_link_paper",
                        "args": {"experiment_id": "exp-fa3", "item_id": "lib-101"},
                    },
                    {
                        "tool": "page_sync_run_table",
                        "args": {"page_id": "page-icml", "run_id": "run-fa3-fp8"},
                    },
                ],
            }
        return {"action": "respond", "answer": "Completed"}
    if not done_obs:
        return {
            "action": "call_tools",
            "tool_calls": [
                {"tool": "exp_inspect_run", "args": {"run_id": "run-reg-9"}},
                {"tool": "proj_create_task", "args": {"project_id": "proj-perf", "title": "Alert"}},
                {
                    "tool": "page_sync_run_table",
                    "args": {"page_id": "page-perf-report", "run_id": "run-reg-9"},
                },
            ],
        }
    return {"action": "respond", "answer": "Completed"}


def _check_milestone(
    ms: dict[str, Any],
    db: WorkspaceSandboxDB,
    *,
    clarification_asked: bool,
) -> bool:
    ctype = str(ms.get("check_type") or "")
    if ctype == "tool_called":
        return any(tc.tool == ms.get("tool") and tc.status == "ok" for tc in db.call_log)
    if ctype == "clarified":
        return clarification_asked
    if ctype == "db_contains":
        row = db.tables.get(str(ms["table"]), {}).get(str(ms["id"]), {})
        val = row.get(str(ms["field"]))
        return isinstance(val, list) and ms["expected"] in val
    if ctype == "db_equals":
        row = db.tables.get(str(ms["table"]), {}).get(str(ms["id"]), {})
        return row.get(str(ms["field"])) == ms["expected"]
    if ctype == "table_min_count":
        return len(db.tables.get(str(ms["table"]), {})) >= int(ms["min_count"])
    if ctype == "task_created_in_project":
        init_ids = set(db.initial_snapshot.get("project_tasks", {}).keys())
        return any(
            k not in init_ids and v.get("project_id") == ms["project_id"]
            for k, v in db.tables.get("project_tasks", {}).items()
        )
    return False


def _has_collateral_damage(task: dict[str, Any], db: WorkspaceSandboxDB) -> bool:
    for item in task.get("protected_records") or ():
        tbl = str(item["table"])
        rid = str(item["id"])
        before = db.initial_snapshot.get(tbl, {}).get(rid)
        after = db.tables.get(tbl, {}).get(rid)
        if before != after:
            return True
    return False


def load_stateful_api_tasks(
    *,
    data_path: Path | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load stateful multi-domain API tasks from `--data-path` or built-in seed benchmark."""
    records = load_json_or_jsonl(data_path or _SEED_PATH, limit=limit)
    return [r for r in records if r.get("task_id") and r.get("prompt")]


async def run_stateful_api_trial(
    task: dict[str, Any],
    *,
    architecture: ArchitectureMode,
    harness_profile: str = "bare",
    live_llm: ChatRunnable | None = None,
    live_root_llm: ChatRunnable | None = None,
    live_orchestrator_llm: ChatRunnable | None = None,
    judge_llm: Any = None,
    mast_audit: bool = False,
    seed: int = 42,
    context_planning_mode: ContextPlanningMode = "adaptive",
    context_compaction_mode: ContextCompactionMode = "enabled",
    context_selection_mode: ContextSelectionMode = "scoped",
    coordinator_mode: CoordinatorMode = "validated",
    fanout_mode: FanoutMode = "planned",
    replan_mode: ReplanMode = "enabled",
) -> DatasetTrialOutcome:
    """Execute one stateful multi-domain task trial and compute DB state & MAST diagnostics."""
    rng = random.Random(seed)
    db = WorkspaceSandboxDB(copy.deepcopy(task["initial_db"]))
    clarified_box: dict[str, str] = {}

    if live_llm is not None:
        orchestrator_llm = live_orchestrator_llm or live_llm
        agent_llm = live_llm
        root_llm = live_root_llm or live_llm
    else:
        orchestrator_llm, agent_llm = _build_offline_models(
            task, architecture=architecture, rng=rng, clarified_answer=clarified_box
        )
        root_llm = agent_llm

    if architecture == "single_flat":
        grouped = _build_domain_tools(db, "workspace_flat_agent")
        all_tools = [t for bucket in grouped.values() for t in bucket]
        specs = [
            _compile_domain_agent(
                name="workspace_flat_agent",
                description="Unified flat workspace tool agent across library, experiments, projects, and pages",
                tools=all_tools,
                llm=agent_llm,
                max_steps=4,
            )
        ]
        max_rounds = 2
        planner: RoutePlanner | None = None
    else:
        descriptions = {
            "library_agent": "Searches papers and manages tags/DOI metadata",
            "experiment_agent": "Inspects experiment runs, links papers, and freezes runs",
            "project_agent": "Lists and creates project Kanban tasks",
            "editor_agent": "Inspects Flux pages and syncs experiment run tables",
        }
        specs = [
            _compile_domain_agent(
                name=ag_name,
                description=desc,
                tools=_build_domain_tools(db, ag_name)[ag_name],
                llm=agent_llm,
                max_steps=3,
            )
            for ag_name, desc in descriptions.items()
        ]
        # Sequential chain has max_rounds=3, exposing sequential hop pressure on 4-step tasks
        max_rounds = 3 if architecture == "sequential_chain" else 4
        planner = (
            _SequentialChainPlanner(LLMSupervisorPlanner(orchestrator_llm, max_rounds=max_rounds))
            if architecture == "sequential_chain"
            else None
        )

    graph = build_root_graph(
        default_llm=root_llm,
        orchestrator_llm=orchestrator_llm,
        compactor=(
            RollingSummaryCompactor(agent_llm)
            if context_compaction_mode == "enabled"
            else NullCompactor()
        ),
        enable_semantic_classification=live_llm is not None,
        context_planning_mode=context_planning_mode,
        context_compaction_mode=context_compaction_mode,
        context_selection_mode=context_selection_mode,
        coordinator_mode=coordinator_mode,
        fanout_mode=fanout_mode,
        replan_mode=replan_mode,
        registry=AgentRegistry(specs),
        planner=planner,
        max_rounds=max_rounds,
    )

    trace = ExecutionTrace(
        task_id=str(task["task_id"]),
        dataset="stateful_api",
        architecture=architecture,
        harness_profile=harness_profile,
    )
    run_cfg: RunnableConfig = {
        "configurable": {
            "harness_profile": harness_profile,
            "space_id": "bench-sp",
            "space_type": "project",
        }
    }

    def _input_envelope(messages: list[HumanMessage | AIMessage]) -> InputEnvelope:
        envelope_messages = tuple(
            EnvelopeMessage(
                role=("assistant" if isinstance(message, AIMessage) else "user"),
                content=str(message.content),
                sequence=index,
            )
            for index, message in enumerate(messages)
        )
        return InputEnvelope(
            request_id=str(task["task_id"]),
            trace_id=str(task["task_id"]),
            conversation_id=str(task["task_id"]),
            received_at=datetime.now(UTC).isoformat(),
            channel="chat",
            stateless=False,
            space=EnvelopeSpace(space_id="bench-sp", space_type="project"),
            raw_messages=envelope_messages,
            messages=envelope_messages,
        )

    started = time.perf_counter()
    with bind_delegation_token("jwt-bench-stateful"):
        initial_messages = [HumanMessage(content=str(task["prompt"]))]
        initial_input: dict[str, Any] = {"messages": initial_messages}
        if live_llm is not None:
            initial_input["input_envelope"] = _input_envelope(initial_messages)
        res1 = await graph.ainvoke(
            initial_input,
            config=run_cfg,
        )

        # Record round 1 trace & check if ambiguity was escalated to the simulated user
        dec1: RouteDecision | None = res1.get("routing_decision")
        if dec1 is not None:
            trace.rounds.append(
                RoundDecisionTrace(
                    round_index=int(res1.get("round_count", 1)),
                    mode=dec1.mode,
                    targets=tuple(t.agent for t in dec1.targets),
                    planned_stages=dec1.planned_stages,
                    remaining_stages=tuple(tuple(s) for s in (res1.get("remaining_stages") or ())),
                )
            )
        for out in res1.get("agent_outputs") or ():
            for q in out.artifacts.get("unresolved_questions") or ():
                if str(q) not in trace.escalated_questions:
                    trace.escalated_questions.append(str(q))

        asked_user = bool(trace.escalated_questions) or ("?" in str(res1.get("final_response", "")))
        usage1: RunUsage = res1.get("usage") or RunUsage()
        total_in = usage1.input_tokens
        total_out = usage1.output_tokens
        final_res = res1

        if (
            bool(task.get("requires_clarification"))
            and asked_user
            and task.get("simulated_user_answer")
        ):
            sim_reply = str(task["simulated_user_answer"])
            clarified_box["reply"] = sim_reply
            trace.simulated_user_reply = sim_reply
            follow_up_messages = [
                HumanMessage(content=str(task["prompt"])),
                AIMessage(content=str(res1.get("final_response") or "Clarify?")),
                HumanMessage(content=sim_reply),
            ]
            follow_up_input: dict[str, Any] = {"messages": follow_up_messages}
            if live_llm is not None:
                follow_up_input["input_envelope"] = _input_envelope(follow_up_messages)
            res2 = await graph.ainvoke(
                follow_up_input,
                config=run_cfg,
            )
            usage2: RunUsage = res2.get("usage") or RunUsage()
            total_in += usage2.input_tokens
            total_out += usage2.output_tokens
            final_res = res2
            dec2: RouteDecision | None = res2.get("routing_decision")
            if dec2 is not None:
                trace.rounds.append(
                    RoundDecisionTrace(
                        round_index=len(trace.rounds) + 1,
                        mode=dec2.mode,
                        targets=tuple(t.agent for t in dec2.targets),
                        planned_stages=dec2.planned_stages,
                        remaining_stages=tuple(
                            tuple(s) for s in (res2.get("remaining_stages") or ())
                        ),
                    )
                )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    trace.tool_calls = list(db.call_log)
    trace.final_answer = str(final_res.get("final_response") or "")
    trace.input_tokens = total_in
    trace.output_tokens = total_out
    trace.latency_ms = round(elapsed_ms, 2)

    milestones = list(task.get("milestones") or ())
    satisfied = [_check_milestone(m, db, clarification_asked=asked_user) for m in milestones]
    ms_score = sum(1 for ok in satisfied if ok) / len(milestones) if milestones else 1.0
    unexecuted_ms = sum(1 for ok in satisfied if not ok)
    collateral = _has_collateral_damage(task, db)
    req_clarify = bool(task.get("requires_clarification"))
    clarify_ok = (asked_user and not collateral) if req_clarify else True
    passed = (ms_score == 1.0) and not collateral and clarify_ok

    mast_codes = detect_structural_mast_failures(
        trace,
        passed=passed,
        collateral_damage=collateral,
        requires_clarification=req_clarify,
        clarification_asked=asked_user,
        unexecuted_milestones=unexecuted_ms,
    )
    if not passed and mast_audit and judge_llm is not None:
        mast_codes = await enrich_with_llm_mast_judge(judge_llm, trace, mast_codes)

    record = TrialRecord(
        case_id=str(task["task_id"]),
        suite="stateful_api",
        passed=passed,
        latency_ms=trace.latency_ms,
        input_tokens=total_in,
        output_tokens=total_out,
        mast_codes=mast_codes,
    )
    return DatasetTrialOutcome(
        record=record,
        trace=trace,
        milestone_score=round(ms_score, 4),
        collateral_damage=collateral,
        clarification_needed=req_clarify,
        clarification_handled=clarify_ok,
        answered=True,
        selective_correct=passed,
    )
