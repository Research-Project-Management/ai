# Flux AI

Python multi-agent runtime for the research project management system.

## Documentation

- [Service documentation](docs/README.md)
- [Architecture](docs/architecture/README.md)
- [Agent map](docs/agents/README.md)
- [Runtime map](docs/runtime/orchestrator.md)
- [Evaluation suites](evals/README.md)

## Source map

| Area | Location |
|---|---|
| HTTP API | `src/ai/api/` |
| Orchestration | `src/ai/orchestrator/` |
| Domain agents | `src/ai/agents/` |
| Shared contracts/runtime | `src/ai/shared/` |
| Evaluation runners/datasets | `evals/` |

## Verification

```powershell
$env:PYTHONPYCACHEPREFIX = ".cache/pyc"
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe scripts/gates/run_gates.py --strict-stale
```

The local environment is defined by `.env.example`; secrets stay in `.env` and
are never committed.
