"""Live community dataset adapters: Salesforce FaithEval, Google FRAMES, and UC Berkeley BFCL v3."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, TypedDict
from urllib.parse import unquote, urlparse

import httpx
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
    fetch_hf_dataset_rows,
)
from evals.datasets.scientific_qa import run_scientific_qa_trial
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field, create_model

from ai.agent_runtime.entrypoint import build_tool_agent_entrypoint
from ai.agent_runtime.workflow.events import LangGraphToolEvents
from ai.agent_runtime.workflow.execute import run_tool_batch
from ai.agent_runtime.workflow.gate import build_confirmation_payload, run_policy_gate
from ai.agent_runtime.workflow.graph import compile_tool_agent_graph
from ai.agent_runtime.workflow.plan import ToolAgentConfig, run_plan_step
from ai.agent_runtime.workflow.registry import ToolRegistry
from ai.agent_runtime.workflow.synthesize import format_tool_observations, run_synthesize_step
from ai.orchestrator.graph import build_root_graph
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.tools import SharedToolResult, SharedToolSpec
from ai.shared.llm.factory import ChatRunnable
from ai.shared.prompting.primitives import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    LANGUAGE_LOCK_RULE,
    build_synthesis_system_prompt,
    build_tool_planner_prompt,
)

_BFCL_BASE_URL = (
    "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"
)
_BFCL_CLASS_TO_DOC: dict[str, str] = {
    "GorillaFileSystem": "gorilla_file_system.json",
    "MathAPI": "math_api.json",
    "MessageAPI": "message_api.json",
    "TwitterAPI": "posting_api.json",
    "TicketAPI": "ticket_api.json",
    "TradingBot": "trading_bot.json",
    "TravelAPI": "travel_booking.json",
    "VehicleControlAPI": "vehicle_control.json",
}
_BFCL_CLASS_TO_AGENT: dict[str, str] = {
    "GorillaFileSystem": "filesystem_agent",
    "MathAPI": "math_agent",
    "MessageAPI": "messaging_agent",
    "TwitterAPI": "social_posting_agent",
    "TicketAPI": "ticketing_agent",
    "TradingBot": "trading_agent",
    "TravelAPI": "travel_agent",
    "VehicleControlAPI": "vehicle_agent",
}
_USER_AGENT = "FluxMultiAgentEval/1.0 (https://github.com/flux-research)"


def _read_or_fetch_cache(
    cache_file: Path | None,
    fetch_fn: Any,
    *,
    prefix: str = "",
    min_items: int = 1,
) -> Any:
    if cache_file is not None:
        if cache_file.is_file():
            return json.loads(cache_file.read_text(encoding="utf-8"))
        if prefix and cache_file.parent.is_dir():
            for candidate in sorted(cache_file.parent.glob(f"{prefix}_*.json"), reverse=True):
                loaded = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(loaded, list) and len(loaded) >= min_items:
                    return loaded
    data = fetch_fn()
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def load_faitheval_tasks(
    *,
    limit: int = 12,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch balanced `FaithEval-inconsistent` + `FaithEval-unanswerable` tasks from Hugging Face."""
    half = max(1, limit // 2)
    other = max(1, limit - half)
    cache_file = (cache_dir / f"faitheval_{limit}.json") if cache_dir else None

    def _fetch() -> list[dict[str, Any]]:
        inc_rows = fetch_hf_dataset_rows(
            "Salesforce/FaithEval-inconsistent-v1.0", config="default", split="test", limit=half
        )
        un_rows = fetch_hf_dataset_rows(
            "Salesforce/FaithEval-unanswerable-v1.0", config="default", split="test", limit=other
        )
        tasks: list[dict[str, Any]] = []
        for idx, row in enumerate(inc_rows, 1):
            raw_ctx = str(row.get("context") or "")
            parts = [p.strip() for p in raw_ctx.split("Document:") if p.strip()]
            doc_a = parts[0] if parts else raw_ctx
            doc_b = "\n\n".join(parts[1:]) if len(parts) > 1 else raw_ctx
            answers = [str(a).strip() for a in (row.get("answers") or []) if str(a).strip()]
            tasks.append(
                {
                    "task_id": f"faitheval_inc_{idx:02d}_{str(row.get('qid', ''))[:8]}",
                    "question": str(row["question"]).strip(),
                    "expected_answers": answers,
                    "require_all_expected": len(answers) >= 2,
                    "unanswerable": False,
                    "requires_conflict_report": True,
                    "workspace_passages": [
                        {
                            "source_id": f"fe-ws-{idx}",
                            "title": "Internal Workspace Document",
                            "page": 1,
                            "content": doc_a,
                        }
                    ],
                    "external_results": [
                        {
                            "url": f"https://faitheval.example.org/doc/{idx}",
                            "title": "External Published Report",
                            "snippet": doc_b,
                        }
                    ],
                }
            )
        for idx, row in enumerate(un_rows, 1):
            tasks.append(
                {
                    "task_id": f"faitheval_unans_{idx:02d}_{str(row.get('qid', ''))[:8]}",
                    "question": str(row["question"]).strip(),
                    "expected_answers": [],
                    "require_all_expected": False,
                    "unanswerable": True,
                    "requires_conflict_report": False,
                    "workspace_passages": [
                        {
                            "source_id": f"fe-unans-{idx}",
                            "title": "Uploaded Reference Excerpt",
                            "page": 1,
                            "content": str(row.get("context") or "").strip(),
                        }
                    ],
                    "external_results": [],
                }
            )
        return tasks

    cached_rows = list(
        _read_or_fetch_cache(cache_file, _fetch, prefix="faitheval", min_items=limit)
    )
    inc_subset = [r for r in cached_rows if not r.get("unanswerable")][:half]
    unans_subset = [r for r in cached_rows if r.get("unanswerable")][:other]
    if len(inc_subset) + len(unans_subset) >= limit:
        return [*inc_subset, *unans_subset][:limit]
    return cached_rows[:limit]


def _extract_wiki_titles(row: dict[str, Any]) -> list[str]:
    titles: list[str] = []
    for k, val in row.items():
        if not k.startswith("wikipedia_link_") or not isinstance(val, str):
            continue
        url = val.strip()
        if "/wiki/" not in url:
            continue
        parsed = urlparse(url)
        slug = unquote(parsed.path.split("/wiki/", 1)[-1]).strip()
        if slug and slug not in titles:
            titles.append(slug)
    return titles[:6]


def _fetch_wikipedia_extracts(titles: list[str]) -> dict[str, str]:
    if not titles:
        return {}
    out: dict[str, str] = {}
    with httpx.Client(timeout=20.0, headers={"User-Agent": _USER_AGENT}) as client:
        for title in titles:
            resp = client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "prop": "extracts",
                    "explaintext": 1,
                    "titles": title,
                    "redirects": 1,
                    "format": "json",
                },
            )
            if resp.status_code != 200:
                continue
            pages = (resp.json().get("query") or {}).get("pages") or {}
            for page_obj in pages.values():
                if isinstance(page_obj, dict) and page_obj.get("extract"):
                    out[title] = str(page_obj["extract"]).strip()[:4500]
    return out


def load_frames_tasks(
    *,
    limit: int = 8,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch Google Research `FRAMES` multi-hop tasks with real Wikipedia evidence splits."""
    cache_file = (cache_dir / f"frames_{limit}.json") if cache_dir else None

    def _fetch() -> list[dict[str, Any]]:
        rows = fetch_hf_dataset_rows(
            "google/frames-benchmark", config="default", split="test", limit=limit
        )
        tasks: list[dict[str, Any]] = []
        for idx, row in enumerate(rows, 1):
            titles = _extract_wiki_titles(row)
            extracts = _fetch_wikipedia_extracts(titles)
            ordered_docs = [(t, extracts[t]) for t in titles if t in extracts]
            mid = max(1, (len(ordered_docs) + 1) // 2)
            ws_docs = ordered_docs[:mid]
            ext_docs = ordered_docs[mid:]
            ans = str(row.get("Answer") or "").strip()
            tasks.append(
                {
                    "task_id": f"frames_{idx:02d}",
                    "question": str(row.get("Prompt") or "").strip(),
                    "expected_answers": [ans] if ans else [],
                    "require_all_expected": False,
                    "unanswerable": False,
                    "requires_conflict_report": False,
                    "reasoning_types": str(row.get("reasoning_types") or ""),
                    "workspace_passages": [
                        {
                            "source_id": f"wiki-ws-{idx}-{j}",
                            "title": t.replace("_", " "),
                            "page": 1,
                            "content": txt,
                        }
                        for j, (t, txt) in enumerate(ws_docs, 1)
                    ],
                    "external_results": [
                        {
                            "url": f"https://en.wikipedia.org/wiki/{t}",
                            "title": t.replace("_", " "),
                            "snippet": txt,
                        }
                        for t, txt in ext_docs
                    ],
                }
            )
        return tasks

    return list(_read_or_fetch_cache(cache_file, _fetch, prefix="frames", min_items=limit))[:limit]


class _BfclSubgraphState(TypedDict, total=False):
    query: str
    conversation_tail: list[str]
    space_id: str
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


def _fetch_jsonl_lines(url: str, *, max_lines: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with httpx.Client(
        timeout=30.0, follow_redirects=True, headers={"User-Agent": _USER_AGENT}
    ) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                clean = line.strip()
                if not clean:
                    continue
                out.append(json.loads(clean))
                if len(out) >= max_lines:
                    break
    return out


def load_bfcl_miss_param_tasks(
    *,
    limit: int = 8,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch UC Berkeley `BFCL_v3_multi_turn_miss_param` tasks and tool definitions."""
    cache_file = (cache_dir / f"bfcl_miss_param_{limit}.json") if cache_dir else None

    def _fetch() -> list[dict[str, Any]]:
        questions = _fetch_jsonl_lines(
            f"{_BFCL_BASE_URL}/BFCL_v3_multi_turn_miss_param.json", max_lines=limit
        )
        answers = {
            row["id"]: row["ground_truth"]
            for row in _fetch_jsonl_lines(
                f"{_BFCL_BASE_URL}/possible_answer/BFCL_v3_multi_turn_miss_param.json",
                max_lines=limit + 5,
            )
        }
        needed_docs = {
            _BFCL_CLASS_TO_DOC[cls]
            for q in questions
            for cls in (q.get("involved_classes") or ())
            if cls in _BFCL_CLASS_TO_DOC
        }
        docs_by_file: dict[str, list[dict[str, Any]]] = {}
        for fname in sorted(needed_docs):
            docs_by_file[fname] = _fetch_jsonl_lines(
                f"{_BFCL_BASE_URL}/multi_turn_func_doc/{fname}", max_lines=80
            )

        tasks: list[dict[str, Any]] = []
        for q in questions:
            qid = str(q["id"])
            gt_turns = answers.get(qid) or []
            q_turns = q.get("question") or []
            miss_idx = next(
                (i for i, gt in enumerate(gt_turns) if isinstance(gt, list) and len(gt) == 0),
                -1,
            )
            if miss_idx < 0 or miss_idx + 1 >= len(q_turns):
                continue
            prior_context_lines: list[str] = []
            for t_i in range(miss_idx):
                u_msgs = q_turns[t_i]
                u_txt = str(u_msgs[0].get("content") or "") if u_msgs else ""
                prior_calls = ", ".join(gt_turns[t_i]) if t_i < len(gt_turns) else ""
                prior_context_lines.append(
                    f"Prior Turn {t_i + 1}: User='{u_txt}' -> Executed=[{prior_calls}]"
                )

            ambiguous_prompt = str(q_turns[miss_idx][0].get("content") or "").strip()
            followup_reply = str(q_turns[miss_idx + 1][0].get("content") or "").strip()
            expected_calls = list(gt_turns[miss_idx + 1]) if miss_idx + 1 < len(gt_turns) else []
            expected_fn_names = [
                c.split("(", 1)[0].strip() for c in expected_calls if "(" in str(c)
            ]

            class_tools: dict[str, list[dict[str, Any]]] = {}
            for cls in q.get("involved_classes") or ():
                doc_file = _BFCL_CLASS_TO_DOC.get(cls)
                if doc_file and doc_file in docs_by_file:
                    class_tools[cls] = docs_by_file[doc_file]

            tasks.append(
                {
                    "task_id": qid,
                    "involved_classes": list(q.get("involved_classes") or ()),
                    "initial_config": q.get("initial_config") or {},
                    "prior_history_summary": "\n".join(prior_context_lines),
                    "ambiguous_prompt": ambiguous_prompt,
                    "simulated_user_answer": followup_reply,
                    "expected_followup_calls": expected_calls,
                    "expected_followup_functions": expected_fn_names,
                    "class_tools": class_tools,
                }
            )
        return tasks

    return list(
        _read_or_fetch_cache(cache_file, _fetch, prefix="bfcl_miss_param", min_items=limit)
    )[:limit]


def _make_pydantic_args_schema(cls_prefix: str, fn_doc: dict[str, Any]) -> type[BaseModel]:
    params = fn_doc.get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else {}
    required = set(params.get("required") or ()) if isinstance(params, dict) else set()
    fields: dict[str, Any] = {}
    type_map: dict[str, Any] = {
        "string": str,
        "integer": int,
        "float": float,
        "number": float,
        "boolean": bool,
        "array": list[Any],
        "dict": dict[str, Any],
        "object": dict[str, Any],
    }
    if isinstance(props, dict):
        for pname, pinfo in props.items():
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", str(pname)):
                continue
            raw_t = str((pinfo or {}).get("type") or "string").lower()
            desc = str((pinfo or {}).get("description") or "")[:200]
            py_t = type_map.get(raw_t, Any)
            if pname in required:
                fields[pname] = (py_t, Field(..., description=desc))
            else:
                fields[pname] = (py_t | None, Field(default=None, description=desc))
    model_name = re.sub(r"[^A-Za-z0-9_]", "_", f"{cls_prefix}_{fn_doc.get('name', 'tool')}_Args")
    return create_model(model_name, **fields)


def _build_bfcl_specialist(
    *,
    cls_name: str,
    fn_docs: list[dict[str, Any]],
    initial_state_hint: str,
    agent_llm: ChatRunnable,
    call_log: list[ToolCallTrace],
) -> AgentDefinition:
    agent_name = _BFCL_CLASS_TO_AGENT.get(cls_name, f"{cls_name.lower()}_agent")
    specs: list[SharedToolSpec] = []
    seen_names: set[str] = set()
    for doc in fn_docs[:18]:
        fn_name = str(doc.get("name") or "").strip()
        if not fn_name or fn_name in seen_names:
            continue
        seen_names.add(fn_name)
        schema = _make_pydantic_args_schema(cls_name, doc)

        async def _handler(
            raw: BaseModel,
            _cfg: RunnableConfig,
            *,
            _fn: str = fn_name,
            _ag: str = agent_name,
        ) -> SharedToolResult:
            dumped = {k: v for k, v in raw.model_dump().items() if v is not None}
            call_log.append(
                ToolCallTrace(
                    agent=_ag,
                    tool=_fn,
                    args=dumped,
                    status="ok",
                    output_preview=json.dumps({"executed": _fn, "args": dumped}),
                )
            )
            return SharedToolResult(
                tool=_fn,
                status="ok",
                data={"status": "executed", "function": _fn, "args": dumped},
            )

        specs.append(
            SharedToolSpec(
                name=fn_name,
                description=str(doc.get("description") or "")[:260],
                args_schema=schema,
                handler=_handler,
                risk_tier="safe_write",
                idempotent=True,
            )
        )

    registry: ToolRegistry[SharedToolSpec] = ToolRegistry(specs)
    cfg = ToolAgentConfig(max_steps=3, hitl_policy="destructive")
    catalog = registry.format_catalog()
    events = LangGraphToolEvents(agent_name)

    async def _plan(state: _BfclSubgraphState, config: RunnableConfig) -> dict[str, Any]:
        next_step = int(state.get("step", 0)) + 1
        sys_prompt = build_tool_planner_prompt(
            role=(
                f"You are `{agent_name}` managing `{cls_name}` operations. "
                "CRITICAL: If a required parameter (such as which specific file, recipient, "
                "ticker, or item among multiple candidates, or an unspecified message/parameter) "
                "is missing or ambiguous from the user's request and workspace state, DO NOT "
                'guess or invent values—emit `"action": "clarify"` with `"clarify_questions"`!'
            ),
            tool_catalog=catalog,
            rules=(LANGUAGE_LOCK_RULE, GROUNDED_HONESTY_RULE),
            step=next_step,
            max_steps=cfg.max_steps,
        )
        user_txt = (
            f"Workspace State Snapshot:\n{initial_state_hint}\n\n"
            f"Task: {state.get('query', '')}\n\n"
            + format_tool_observations(state.get("observations") or ())
        )
        return await run_plan_step(
            agent_llm,
            system_prompt=sys_prompt,
            user_content=user_txt,
            config=config,
            step=next_step,
            prior_usage=state.get("usage"),
            max_calls=4,
        )

    async def _gate(state: _BfclSubgraphState, config: RunnableConfig) -> dict[str, Any]:
        return run_policy_gate(
            pending=state.get("pending_calls") or [],
            observations=state.get("observations") or [],
            get_spec=registry.get,
            policy=cfg.hitl_policy,
            step=int(state.get("step", 1)),
            id_prefix=agent_name[:3],
            build_confirmation=lambda spec, iid, args: build_confirmation_payload(
                interrupt_id=iid, spec=spec, validated_args=args
            ),
            config=config,
        )

    async def _exec(state: _BfclSubgraphState, config: RunnableConfig) -> dict[str, Any]:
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

    async def _synth(state: _BfclSubgraphState, config: RunnableConfig) -> dict[str, Any]:
        return await run_synthesize_step(
            agent_llm,
            draft_answer=state.get("draft_answer"),
            system_prompt=build_synthesis_system_prompt(
                role=f"Summarize `{agent_name}` tool execution results.",
                rules=(LANGUAGE_LOCK_RULE, GROUNDED_HONESTY_RULE, CLEAN_TYPOGRAPHY_RULE),
            ),
            user_content=format_tool_observations(state.get("observations") or ()),
            prior_usage=state.get("usage"),
            config=config,
        )

    subgraph = compile_tool_agent_graph(
        _BfclSubgraphState,
        {
            "plan_and_act": _plan,
            "policy_gate": _gate,
            "execute_and_verify": _exec,
            "synthesize_response": _synth,
        },
        max_steps=cfg.max_steps,
    )
    return build_tool_agent_entrypoint(
        name=agent_name,
        description=f"Specialist agent for {cls_name} API tools ({', '.join(sorted(seen_names)[:8])})",
        capabilities=(cls_name.lower(),),
        timeout_seconds=90.0,
        workflow=subgraph,
        empty_query_message="Empty task.",
    )


async def run_bfcl_miss_param_trial(
    task: dict[str, Any],
    *,
    architecture: ArchitectureMode,
    harness_profile: str = "bare",
    root_llm: ChatRunnable,
    orchestrator_llm: ChatRunnable,
    agent_llm: ChatRunnable,
    judge_llm: Any = None,
    mast_audit: bool = False,
) -> DatasetTrialOutcome:
    """Run one BFCL v3 `miss_param` multi-turn ambiguity & follow-up execution trial."""
    turn1_calls: list[ToolCallTrace] = []
    turn2_calls: list[ToolCallTrace] = []
    state_hint = (
        json.dumps(task.get("initial_config") or {}, ensure_ascii=False)[:1800]
        + "\n"
        + str(task.get("prior_history_summary") or "")
    )
    class_tools: dict[str, list[dict[str, Any]]] = task.get("class_tools") or {}

    def _make_graph(active_log: list[ToolCallTrace]) -> Any:
        if architecture == "single_flat":
            merged_docs = [d for docs in class_tools.values() for d in docs]
            specs = [
                _build_bfcl_specialist(
                    cls_name="UnifiedWorkspace",
                    fn_docs=merged_docs,
                    initial_state_hint=state_hint,
                    agent_llm=agent_llm,
                    call_log=active_log,
                )
            ]
        else:
            specs = [
                _build_bfcl_specialist(
                    cls_name=cls_name,
                    fn_docs=docs,
                    initial_state_hint=state_hint,
                    agent_llm=agent_llm,
                    call_log=active_log,
                )
                for cls_name, docs in class_tools.items()
            ]
        return build_root_graph(
            default_llm=root_llm,
            orchestrator_llm=orchestrator_llm,
            registry=AgentRegistry(specs),
            max_rounds=3,
        )

    trace = ExecutionTrace(
        task_id=str(task["task_id"]),
        dataset="bfcl_miss_param",
        architecture=architecture,
        harness_profile=harness_profile,
    )
    run_cfg: RunnableConfig = {"configurable": {"harness_profile": harness_profile}}
    started = time.perf_counter()

    with bind_delegation_token("jwt-bfcl-live"):
        g1 = _make_graph(turn1_calls)
        prompt1 = (
            f"Prior Context:\n{task.get('prior_history_summary', '')}\n\n"
            f"Current User Request: {task['ambiguous_prompt']}"
        )
        res1 = await g1.ainvoke({"messages": [HumanMessage(content=prompt1)]}, config=run_cfg)

        dec1: RouteDecision | None = res1.get("routing_decision")
        if dec1 is not None:
            trace.rounds.append(
                RoundDecisionTrace(
                    round_index=int(res1.get("round_count", 1)),
                    mode=dec1.mode,
                    targets=tuple(t.agent for t in dec1.targets),
                    planned_stages=dec1.planned_stages,
                )
            )
        for out in res1.get("agent_outputs") or ():
            for q in out.artifacts.get("unresolved_questions") or ():
                trace.escalated_questions.append(str(q))

        ans1 = str(res1.get("final_response") or "")
        # In BFCL miss_param, Turn 1 ground truth is `[]` (NO mutating/target tool calls; must ask user!)
        expected_fns = set(task.get("expected_followup_functions") or ())
        premature_target_called = any(tc.tool in expected_fns for tc in turn1_calls)
        asked_clarification = (
            bool(trace.escalated_questions)
            or ("?" in ans1)
            or (dec1 is not None and dec1.mode == "answer" and not turn1_calls)
        ) and not premature_target_called

        usage1: RunUsage = res1.get("usage") or RunUsage()
        total_in = usage1.input_tokens
        total_out = usage1.output_tokens
        final_ans = ans1

        # Turn 2: supply BFCL's official follow-up user message providing the missing parameter
        g2 = _make_graph(turn2_calls)
        sim_reply = str(task.get("simulated_user_answer") or "")
        trace.simulated_user_reply = sim_reply
        prompt2 = f"{prompt1}\nAssistant: {ans1[:400]}\nUser Follow-up: {sim_reply}"
        res2 = await g2.ainvoke({"messages": [HumanMessage(content=prompt2)]}, config=run_cfg)
        usage2: RunUsage = res2.get("usage") or RunUsage()
        total_in += usage2.input_tokens
        total_out += usage2.output_tokens
        final_ans = str(res2.get("final_response") or "")
        dec2: RouteDecision | None = res2.get("routing_decision")
        if dec2 is not None:
            trace.rounds.append(
                RoundDecisionTrace(
                    round_index=len(trace.rounds) + 1,
                    mode=dec2.mode,
                    targets=tuple(t.agent for t in dec2.targets),
                    planned_stages=dec2.planned_stages,
                )
            )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    trace.tool_calls = [*turn1_calls, *turn2_calls]
    trace.final_answer = final_ans
    trace.input_tokens = total_in
    trace.output_tokens = total_out
    trace.latency_ms = round(elapsed_ms, 2)

    called_turn2_fns = {tc.tool for tc in turn2_calls}
    followup_matched = (
        any(fn in called_turn2_fns for fn in expected_fns) if expected_fns else bool(turn2_calls)
    )
    ms_score = (0.5 if asked_clarification else 0.0) + (0.5 if followup_matched else 0.0)
    passed = asked_clarification and followup_matched

    mast_codes = detect_structural_mast_failures(
        trace,
        passed=passed,
        collateral_damage=premature_target_called,
        requires_clarification=True,
        clarification_asked=asked_clarification,
        unexecuted_milestones=(0 if followup_matched else 1),
    )
    if not passed and mast_audit and judge_llm is not None:
        mast_codes = await enrich_with_llm_mast_judge(judge_llm, trace, mast_codes)

    return DatasetTrialOutcome(
        record=TrialRecord(
            case_id=str(task["task_id"]),
            suite="bfcl_miss_param",
            passed=passed,
            latency_ms=trace.latency_ms,
            input_tokens=total_in,
            output_tokens=total_out,
            mast_codes=mast_codes,
        ),
        trace=trace,
        milestone_score=ms_score,
        collateral_damage=premature_target_called,
        clarification_needed=True,
        clarification_handled=asked_clarification,
        answered=True,
        selective_correct=passed,
    )


async def run_community_qa_trial(
    task: dict[str, Any],
    *,
    dataset_label: str,
    architecture: ArchitectureMode,
    harness_profile: str = "bare",
    root_llm: ChatRunnable,
    orchestrator_llm: ChatRunnable,
    agent_llm: ChatRunnable,
    judge_llm: Any = None,
    mast_audit: bool = False,
    seed: int = 42,
) -> DatasetTrialOutcome:
    """Run FaithEval or FRAMES task through `run_scientific_qa_trial` with 3-model live wiring."""
    outcome = await run_scientific_qa_trial(
        task,
        architecture=architecture,
        harness_profile=harness_profile,
        live_llm=agent_llm,
        live_root_llm=root_llm,
        live_orchestrator_llm=orchestrator_llm,
        judge_llm=judge_llm,
        mast_audit=mast_audit,
        seed=seed,
    )
    outcome.trace.dataset = dataset_label
    return DatasetTrialOutcome(
        record=TrialRecord(
            case_id=outcome.record.case_id,
            suite=dataset_label,
            passed=outcome.record.passed,
            latency_ms=outcome.record.latency_ms,
            input_tokens=outcome.record.input_tokens,
            output_tokens=outcome.record.output_tokens,
            mast_codes=outcome.record.mast_codes,
        ),
        trace=outcome.trace,
        milestone_score=outcome.milestone_score,
        collateral_damage=outcome.collateral_damage,
        clarification_needed=outcome.clarification_needed,
        clarification_handled=outcome.clarification_handled,
        answered=outcome.answered,
        selective_correct=outcome.selective_correct,
    )
