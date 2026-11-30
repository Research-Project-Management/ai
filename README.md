# Flux AI Service

Multi-agent orchestration and retrieval service for Flux, implemented in Python 3.12+ with FastAPI, LangGraph, Pydantic v2, PostgreSQL (`langgraph-checkpoint-postgres`), Redis, and Qdrant.

## Service Layers

| Layer | Path | Responsibility |
| :--- | :--- | :--- |
| **Gateway & SSE API** | `src/ai/api/` | Authenticated internal endpoints (`port 18420`), request schemas, and Server-Sent Event streaming (text deltas, tool progress, verified citations, inline diff patches, and HITL prompts). |
| **Supervisor Graph** | `src/ai/orchestrator/` | LangGraph state machine handling intent routing, PostgreSQL checkpointing, context compaction, conversation rewind, safety guards, and citation verification. |
| **Domain Agents** | `src/ai/agents/` | Five isolated specialist agents (`rag`, `library`, `editor`, `project`, `web_search`) invoked by the supervisor. |
| **Shared Kernel** | `src/ai/shared/` | Validated environment settings, internal backend HTTP clients, LLM factory, persistence adapters, and workflow primitives. |

## Domain Agents

| Agent | Responsibility | Primary Data Sources |
| :--- | :--- | :--- |
| `rag` | Hybrid dense/sparse retrieval and cross-encoder reranking | Qdrant collections, indexed PDFs, project notes |
| `library` | Reference catalog queries, metadata lookup, and collection actions | Backend `library` internal API |
| `editor` | Context-aware LaTeX drafting and localized `Inline Diff` proposals | Active `.tex` buffer and document outline |
| `project` | Work-item breakdown, status queries, and approval-gated mutations (`HITL`) | Backend `project` internal API |
| `web_search` | External literature search and metadata verification | OpenAlex, arXiv, EuropePMC, Crossref, SearXNG/Tavily |

### Architectural Invariants

- **Strict Layer Isolation**: `src/ai/shared/` cannot import from `api`, `orchestrator`, or `agents`. Sibling packages under `src/ai/agents/<name>/` cannot import one another.
- **Citation Grounding**: Academic references emitted in responses must match retrieved `Library` entries or verified DOIs; unverified citations are stripped by the orchestrator guard.
- **Fail-Fast Production Auth**: When `APP_ENV` is `staging` or `production`, server startup aborts if `INTERNAL_API_KEY` is empty or set to a placeholder string.

## Quick Start

Requires Python 3.12+ and Docker Compose v2.

```bash
cp .env.example .env
docker compose up -d ai-postgres ai-redis ai-qdrant

python -m venv .venv
# Windows: .\.venv\Scripts\pip install -e ".[dev]"
# Linux/macOS: ./.venv/bin/pip install -e ".[dev]"

uvicorn ai.main:app --app-dir src --host 127.0.0.1 --port 18420 --reload
```

## Verification and Evaluation

```powershell
# Fast lint and AST/boundary gates
.\.venv\Scripts\python.exe scripts/verify.py quick

# Scoped subsystem check (editor | library | project | rag | web-search | orchestrator | api | shared)
.\.venv\Scripts\python.exe scripts/verify.py orchestrator

# Full CI suite (ruff, AST gates, pyright, pytest)
.\.venv\Scripts\python.exe scripts/verify.py ci
```

Benchmark suites for grounding, routing, and long-horizon memory (`longmemeval`) are documented in [evals/README.md](evals/README.md).
