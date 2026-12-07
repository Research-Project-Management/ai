# Flux AI — Centralized Multi-Agent Runtime & Pluggable Governance Harness

Stateful multi-agent orchestration runtime and white-box governance harness implemented in Python 3.12+ with LangGraph, Pydantic v2, FastAPI, PostgreSQL (`langgraph-checkpoint-postgres`), Redis, and Qdrant.

The codebase follows a **Strict Acyclic Concentric + Vertical-Slice Architecture** (`0` package, sub-package, or file-level dependency cycles, enforced via AST & Tarjan SCC tests in CI).

---

## Concentric Ring Architecture

Dependencies point strictly inward (`Outer Adapters -> Orchestrator / Specialist Slices -> Harness -> Shared Contracts`). The Core Kernel (`shared/contracts` + `harness` + `orchestrator`) has zero imports from concrete specialist agents or HTTP/database drivers and can be instantiated standalone with arbitrary `AgentSpec` registrations.

| Ring | Package Path | Role & Architectural Boundary |
| :--- | :--- | :--- |
| **Ring 0 — Contracts & Config** | `src/ai/shared/contracts/`<br>`src/ai/shared/config/` | Immutable domain schemas (`RootState`, `AgentSpec`, `AgentOutput`, `BlackboardEntry`, `HarnessProfile`, `HarnessTelemetry`), pure citation/error/prompt/text contracts, port protocols (`SpaceMemory`, `KnowledgeStore`), and validated settings (`Ce = 0`, zero transport/store SDKs). |
| **Ring 1 — Governance Harness** | `src/ai/harness/` | Pure deterministic multi-agent governance kernel (`Ce = 1` strictly into `shared/contracts`): typed handoff blackboard & cross-turn entity ledger, provenance gate, scope air-gap & zero-LLM pre-router, execution governor, and completion contract verifier. |
| **Ring 2 — Agent SDK & Control Plane** | `src/ai/shared/{workflow,extensions}/`<br>`src/ai/orchestrator/` | Reusable tool-loop runtime (`plan -> policy_gate -> execute -> synthesize`), skills/presets/MCP extension seams, and centralized hub-and-spoke LangGraph supervisor (`turn_init -> supervisor -> parallel Send -> round_gate -> synthesizer / direct_respond -> output_guard`, `0` gateway/persistence imports, `0%` peer-to-peer edges). |
| **Ring 3 — Specialist Slices** | `src/ai/agents/` | Six isolated vertical-slice domain subgraphs (`rag`, `library`, `editor`, `project`, `experiment`, `web_search`). Each slice has `Ca = 1` (wired exclusively at the Composition Root), zero sibling or `shared/persistence` imports, and uniform **Zero-Skip** internal control flow (`workflow -> application/tools -> domain/gateway`). |
| **Ring 4 — Adapters & Composition Root** | `src/ai/api/`<br>`src/ai/shared/{gateway,llm,net,retrieval,resilience,persistence}/`<br>`src/ai/{main,worker,bootstrap,runtime_builder}.py` | FastAPI routers, SSE translator & post-turn lifecycle hooks (`RuntimeContainerPort`), HTTP/LLM/SSRF/RRF/Saga/circuit-breaker/Qdrant/Redis/PostgreSQL adapters (with automatic in-memory fallbacks), and outermost dependency wiring (`Ca = 0`). |

---

## Pluggable Harness Capabilities (`HarnessProfile`)

Each runtime turn resolves an immutable `HarnessProfile` and records white-box mechanistic counters in `HarnessTelemetry`:

| Capability Flag | Module | Responsibility |
| :--- | :--- | :--- |
| `handoff_blackboard` | `src/ai/harness/blackboard.py` | Typed append-only `BlackboardEntry` projection (`entity_ids`, `source_ids`, `citations`) across parallel and multi-round handoffs instead of raw transcript forwarding. |
| `provenance_gate` | `src/ai/harness/provenance_gate.py` | Pre-synthesis evidence index reconciliation and post-generation stripping of unverified or out-of-bounds `[[cite:N]]` markers. |
| `scope_airgap` | `src/ai/harness/scope_airgap.py` | Pre-planner unauthorized agent filtering, zero-LLM deterministic pre-routing (`pre_route_turn`), and private workspace payload scrubbing before external web dispatch. |
| `execution_governor` | `src/ai/harness/execution_governor.py` | Round-signature deduplication, step-budget enforcement, and progressive context compaction triggers. |
| `completion_verifier` | `src/ai/harness/contract_verifier.py` | Deterministic post-specialist verification against `plan_summary`, `todos`, and unresolved errors with bounded replanning feedback. |

---

## Specialist Domain Agents

| Agent | Path | Responsibility | Primary Data Sources |
| :--- | :--- | :--- | :--- |
| `rag_agent` | `src/ai/agents/rag/` | Hybrid dense + sparse BM25 RRF retrieval, cross-encoder reranking, and adaptive fast-path synthesis | Space-isolated Qdrant collections, indexed PDFs, notes |
| `library_agent` | `src/ai/agents/library/` | Reference catalog search, bibliographic metadata lookup, and collection management | Backend `library` internal API |
| `editor_agent` | `src/ai/agents/editor/` | Multi-file LaTeX structure/citation auditing and anchor-verified inline diff patch proposals | Active `.tex` workspace and `.bib` entries |
| `project_agent` | `src/ai/agents/project/` | Work-item planning, status analytics, and HITL approval-gated mutations | Backend `project` internal API |
| `experiment_agent` | `src/ai/agents/experiment/` | Dual-space experiment & run tracking, deterministic multi-seed statistics (Welford, TOST, Rliable), LaTeX/Figure/Macro manuscript export & sync, CAS artifact lineage, protocols, sweeps, and reproducibility capsules | Backend `experiments` internal API |
| `web_search_agent` | `src/ai/agents/web_search/` | Air-gapped scholarly & web search with SSRF-guarded multi-stage fetch escalation | OpenAlex, arXiv, EuropePMC, Crossref, SearXNG/Tavily |

---

## Offline Verification & Reproducibility (No Docker or External Keys Required)

All architectural boundary checks, static analysis gates, unit/integration tests, leave-one-out harness ablations, and regression benchmarks run **100% offline in-memory**:

```bash
python -m venv .venv
# Linux / macOS:
./.venv/bin/pip install -e ".[dev]"
# Windows PowerShell:
.\.venv\Scripts\pip install -e ".[dev]"

# 1. Full CI gate (ruff, strict AST & architecture boundaries, vulture, pyright, full pytest suite)
python scripts/verify.py ci

# 2. Leave-one-out Multi-Agent Harness ablation matrix (7 profiles x multi-trial pass@1 / pass^k)
python -m evals.ablation

# 3. Deterministic offline regression benchmark suite
python -m evals.regression.runner
```

Scoped subsystem checks are also available via `python scripts/verify.py <subsystem>` (`harness | orchestrator | editor | library | project | experiment | rag | web-search | api | shared | evals`). See [evals/README.md](evals/README.md) for evaluation details.

---

## Running the Live Service (Docker Stack)

```bash
cp .env.example .env
docker compose up -d ai-postgres ai-redis ai-qdrant

uvicorn ai.main:app --app-dir src --host 127.0.0.1 --port 18420 --reload
```

In `staging` and `production` (`APP_ENV`), startup fails fast if `INTERNAL_API_KEY` is unset or uses a placeholder value.
