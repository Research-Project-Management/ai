# Flux AI Service

Multi-agent orchestration and retrieval service for Flux, written in Python 3.12+ with FastAPI, LangGraph, Pydantic v2, PostgreSQL (`langgraph-checkpoint-postgres`), Redis, and Qdrant.

The service runs behind `backend` over an authenticated internal gateway (`port 18420`), streaming structured Server-Sent Events (text deltas, tool states, citation metadata, in-editor diff proposals, and human-in-the-loop confirmation prompts) back to the web client.

## Architecture

- **Supervisor Orchestrator (`src/ai/orchestrator/`)** — Stateful LangGraph supervisor handling intent routing, conversation checkpointing, context-window compaction, rewind, safety guards, and post-generation citation verification.
- **Isolated Domain Agents (`src/ai/agents/`)**
  - `rag` — Hybrid retrieval against Qdrant with cross-encoder reranking over indexed project papers and notes.
  - `library` — Catalog lookups, metadata inspection, and collection operations via backend internal APIs.
  - `editor` — Context-aware LaTeX drafting and localized `Inline Diff` patch generation for active manuscripts.
  - `project` — Work-item decomposition, status queries, and gated write actions requiring explicit user approval (`HITL`).
  - `web_search` — External academic lookup across OpenAlex, arXiv, EuropePMC, Crossref, and SearXNG/Tavily.
- **Shared Kernel (`src/ai/shared/`)** — Typed environment configuration, gateway transport clients, LLM provider factory, persistence adapters, and workflow primitives.

### Notes

- Sibling packages under `src/ai/agents/<name>/` are isolated from one another and may not cross-import; `src/ai/shared/` must not depend on `api`, `orchestrator`, or `agents`.
- Academic citations emitted in responses are validated against retrieved `Library` records or resolved DOIs; unverified references are stripped or flagged by the orchestrator citation guard.
- When `APP_ENV` is `staging` or `production`, startup fails fast if `INTERNAL_API_KEY` is unset or uses a placeholder value.

## Quick Start

### Requirements

- Python 3.12+
- Docker Compose v2 (for PostgreSQL, Redis, Qdrant, and SearXNG)

### Run Locally

```bash
cp .env.example .env
docker compose up -d ai-postgres ai-redis ai-qdrant

python -m venv .venv
# Windows
.\.venv\Scripts\pip install -e ".[dev]"
# Linux / macOS
./.venv/bin/pip install -e ".[dev]"

# Start FastAPI server on http://127.0.0.1:18420
uvicorn ai.main:app --app-dir src --host 127.0.0.1 --port 18420 --reload
```

## Development and Evaluation

```powershell
# Fast lint and AST/architecture gates
.\.venv\Scripts\python.exe scripts/verify.py quick

# Scoped check (editor | library | project | rag | web-search | orchestrator | api | shared)
.\.venv\Scripts\python.exe scripts/verify.py orchestrator

# Full CI verification (ruff, AST gates, pyright, pytest)
.\.venv\Scripts\python.exe scripts/verify.py ci
```

Long-horizon memory and grounding benchmarks live in [evals/](evals/README.md).
