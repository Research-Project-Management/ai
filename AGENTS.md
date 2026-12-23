# AI Service Agent Instructions

Python 3.12+ multi-agent service (FastAPI + LangGraph + Pydantic v2 + Qdrant + Redis + PostgreSQL). Keep changes small, typed, and verified.

## Repository layout

- `src/ai/api/` — FastAPI routers, SSE streaming, schemas, dependencies
- `src/ai/orchestrator/` — supervisor graph, routing, guards, citations, rewind
- `src/ai/agents/` — isolated domain agents (`editor`, `experiment`, `library`, `project`, `rag`, `web_search`)
- `src/ai/shared/` — shared config, contracts, gateway transport, LLM factory, persistence, resilience, workflow primitives
- `src/ai/composition/` — app/worker wiring (builds infra, models, and agent modules)
- `src/ai/workers/` — background worker logic (ingestion queue processing); `src/ai/worker.py` is only the entrypoint
- `scripts/gates/` — AST, architecture, and diff-coverage quality gates
- `tests/` — unit & integration tests (`pytest`)
- `evals/` — offline/live agent evaluation benchmarks (`longmemeval`)

## Non-negotiable rules

- **No new bare `except:`** and **no silent `except ...: pass/return`** without an explanatory comment or narrowed `try` scope (`<= 10` lines).
- **No new `# type: ignore` / `# pyright: ignore` / `# noqa`** — fix the underlying type or lint issue instead.
- **Keep `src/ai/shared/` independent** of `ai.agents`, `ai.api`, and `ai.orchestrator`; **keep sibling agents under `src/ai/agents/<name>/` isolated** from each other; **no new circular imports**.
- **Keep files `<= 600` lines** — split by responsibility when growing.
- **Do not weaken or bypass quality gates** — never edit `scripts/gates/**`, `.githooks/**`, `.github/**`, `.claude/**`, `AGENTS.md`, or `CLAUDE.md` to silence a check; never use `--no-verify`.

## Required verification before finishing

Run the fast verification gate on every change (or scope to the subsystem you edited):

```powershell
# Fast repo-wide lint + AST gates
.\.venv\Scripts\python.exe scripts/verify.py quick

# Scoped subsystem verification (ruff + AST gates + pyright + pytest)
# Subsystems: editor | library | project | rag | web-search | orchestrator | api | shared
.\.venv\Scripts\python.exe scripts/verify.py <subsystem> --fast   # skip pyright during rapid iteration
.\.venv\Scripts\python.exe scripts/verify.py <subsystem>          # full subsystem check
```

For cross-module refactors or before opening a PR, run the full CI suite:

```powershell
.\.venv\Scripts\python.exe scripts/verify.py ci
```
