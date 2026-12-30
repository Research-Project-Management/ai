# `ai/tests` — Test Architecture

## Layout

| Path | Purpose | Marker |
|---|---|---|
| `tests/unit/{agents,api,orchestrator,shared}` | Fast, hermetic unit tests (pure DI, in-memory fakes) | `core` |
| `tests/unit/harness` | Architecture, guardrail, suite-hygiene checks | `harness` |
| `tests/unit/evals` | Offline eval runners and dataset helpers | `evals` |
| `tests/integration` | Full-stack tests (`create_app`, `TestClient`, local Qdrant) | `extended` |
| `tests/support` | **Shared test infrastructure** (builders, fakes, wire helpers) | — |

Markers are assigned automatically in `tests/conftest.py` from the file path; `smoke` is the
curated critical-invariant subset.

## Commands

```powershell
pytest -m smoke        # ~15s  – pre-commit confidence
pytest -m core         # unit tier – every PR
pytest -m "harness or evals"
pytest -m extended     # slow integration – CI / pre-release
```

## Rules (enforced by `tests/unit/harness/test_suite_hygiene.py`)

1. **Test Data Builders live in `tests/support/`.** Use `build_settings(...)` from
   `tests.support.settings`; never hand-assemble `Settings(server=ServerConfig(...), ...)`.
2. **No copy-pasted helpers.** SSE parsing is `tests.support.sse.parse_sse`; chat wire bodies are
   `tests.support.wire.chat_view`. Add a new helper to `support/` when a second test needs it.
3. **Hermetic always:** no real network, DB, Redis, or `.env`. External systems are replaced by
   fakes/stubs injected through `create_app(...)` / constructor arguments.
4. **One behaviour per test, assert outcomes not internals.** Every test needs a meaningful
   assertion; avoid asserting on mock call plumbing or prompt wording.
5. **Right tier for the right scope:** pure logic → `unit`; wiring/HTTP/SSE contracts →
   `integration`. Don't boot the whole app to test a pure function.
6. **No generated-run artifacts** (`.pytest-runtime-temp*`, caches) in the repo.

Integration-only fixtures live in `tests/integration/conftest.py`. Use them when
the scenario needs an application lifecycle or HTTP/SSE transport; keep pure
builders and fakes in `tests/support/` so importing a unit module never boots
integration infrastructure.
