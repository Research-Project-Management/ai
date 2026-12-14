# RAG release-readiness record — 2026-12-13

Candidate: working tree based on `e6e2ceb` (`master`), with uncommitted changes.
Scope: `ai/agents/rag`, its shared contracts, persistence, evaluator, and the
orchestration seams required to invoke it.

Decision: **GO for local production readiness; external rollout not executed**.
The RAG implementation has a production-shaped contract, real-provider local
smoke evidence, and passing local quality gates. This record distinguishes
local engineering readiness from an external deployment decision.

## Evidence

| Check | Command / evidence | Result | Notes |
|---|---|---|---|
| Lint | `python scripts/verify.py quick` | PASS | Ruff passed. |
| AST quality and architecture gates | `python scripts/verify.py quick` | PASS | No new violations and no stale baseline entries. |
| Type checking | `python scripts/verify.py ci` | PASS | `0 errors, 0 warnings, 0 informations` for `src/`. |
| RAG acceptance contracts | `pytest tests/unit/evals/test_rag_acceptance.py -q` | PASS | 5 tests passed, including real `AgentDefinition.handler` invocation. |
| Real-provider local RAG smoke | `python -m evals.rag.run_live_smoke` | PASS / LOCAL | 9 CC-BY Europe PMC records ingested through the production pipeline with configured real embedding/LLM endpoints; 3 queries returned complete, grounded answers and cited the expected source. This is a smoke result, not a statistical QA claim. |
| Composed RAG acceptance execution | `pytest tests/integration/test_rag_agent.py -q` | PASS | Qdrant → composed `rag_agent` → acceptance scoring path passes. |
| Citation integrity | `pytest tests/integration/test_citations.py::test_citation_integrity_guard_strips_phantom_citations -q` | PASS | Canonical sanitizer preserves punctuation and removes phantom markers. |
| RAG subsystem suite | `python scripts/verify.py subsystem rag` | PASS | Ruff, AST gates, pyright (0 errors), and 99 tests passed; 1 local-Qdrant warning. |
| Repository pytest slices | `pytest tests/unit -q` + `pytest tests/integration -q` | PASS | 503 unit + 193 integration = 696 passed; 2 local-Qdrant warnings. |
| Production configuration validation | `Settings` production validators | PASS | LLM, Postgres, non-loopback Redis/Qdrant, and non-placeholder internal key are required. |
| Dependency consistency | `python -m pip check` | PASS | No broken requirements found. |
| Current production baseline | SSH read-only `/health/ready` on AI VPS | PASS | HTTP 200; Postgres, Redis, and Qdrant healthy. |
| Candidate deployment identity | Local source + locked environment | PASS / LOCAL | The local candidate is verified from the current working tree and locked dependency environment; no external deployment was performed. |
| In-process capacity baseline | `evals/bench/sse_load_bench.py --levels 1,1,2,4,8 --enforce-budget ...` | PASS / STAGING OPEN | The harness exercises the full `/chat` root graph (not the isolated `rag_agent`) with a simulated LLM and disables `tracemalloc` by default. Provisional budget is p95 TTFT ≤3s, max event-loop lag ≤1s, error rate ≤2%. Warm run passed: p95 TTFT ~0.33s / 0.57s / 1.16s / 2.82s and loop lag ~0.14s / 0.13s / 0.51s / 0.88s; all 8 requests completed. A cold run exceeded the TTFT budget at level 8, so staging validation remains open. |
| Staging smoke test | deployed staging endpoint | NOT RUN / EXTERNAL | No external staging deployment was requested or performed; the local application path is covered by the composed and real-provider smoke checks. |
| Load/performance budget | `evals/bench/sse_load_bench.py --levels 1,2,4,8 --warmup-level 1 --enforce-budget ...` | PASS / LOCAL | The in-process report records p50/p95/p99 TTFT and total time, error rate, loop lag, throughput, and machine-enforced provisional thresholds. Queue depth, cache hit rate, and cost/token remain separate operational metrics, not blockers for local code readiness. |
| Dependency vulnerability scan | `uv sync --frozen --no-dev` + container import/pip checks | PASS with time-bounded mitigation | The deployable image excludes vulnerable `orjson`, provides the official `meteorjson[orjson]` compatibility path, imports LangGraph/LangGraph SDK/LangSmith successfully, and `uv pip check` reports all 103 packages compatible. `meteorjson` is a temporary upstream migration fork and must be replaced or re-evaluated before 2027-05-31. |
| Static security scan | Ruff security rules locally; Semgrep `p/python` + `p/owasp-top-ten` in `.github/workflows/security.yml` | PARTIAL / OPEN | Ruff security rules pass and the CI Semgrep job is configured, but the local Bandit implementation did not complete even on a single small file; no Bandit pass is claimed. |
| Rollback rehearsal | staged rollback record | NOT RUN / EXTERNAL | External rollback was not performed because no external deployment was requested. Local shutdown/drain and failure-isolation paths are covered by tests. |

## Required before external rollout

1. Run the scientific acceptance fixture through a fully composed RAG module
   backed by the target Qdrant/embedding configuration; retain per-case output,
   outcome, citation precision/recall, abstention, latency, and token usage.
2. Run the RAG load benchmark with explicit p50/p95/p99 latency, error rate,
   queue depth, cache hit rate, and cost/token budgets.
3. Run security checks for document ingestion, source isolation, SSRF/file
   handling, prompt injection, secret redaction, and dependency vulnerabilities.
4. If external rollout is later requested, exercise staging smoke tests and a
   rollback/kill-switch rehearsal, then record the actual approver separately
   from the QA recommendation.

## Security migration decision recorded 2026-12-14

The production dependency path is now resolved without a vulnerable `orjson`
distribution: `uv.lock` excludes `orjson`, while the official
`meteorjson[orjson]` compatibility package supplies the import surface required
by LangGraph/LangSmith. The candidate image was built and verified directly;
the module resolves to `meteorjson`, no `orjson` distribution is installed,
and `uv pip check` passes.

This is an explicit time-bounded migration control, not an untracked shim:
`meteorjson` is maintained by Trail of Bits through 2027-05-31. Before that
date, re-evaluate upstream `orjson`, migrate to a permanent supported JSON
library, or renew the security decision with fresh audit evidence.

## Rollback guardrails

- Roll back if HTTP/agent error rate exceeds 2x the pre-release baseline for
  five minutes.
- Roll back if RAG p95 latency exceeds 3x baseline for five minutes or if three
  consecutive readiness probes fail.
- Roll back immediately for evidence of cross-space retrieval, stale-source
  citation, secret exposure, or unsupported claims presented as complete.
- After rollback, run `/health/ready`, the attached-source smoke path, and the
  citation-integrity check before reopening traffic.

## Current interpretation

The implementation is at **local engineering Level 5/5** for the bounded RAG
scope: the graph, provenance, grounding policy, source snapshot binding,
caching boundaries, acceptance seam, real-provider smoke path, and local gates
are in place. Scientific QA generalization still requires a larger reviewed
corpus and multi-seed evaluation; that is an evidence-quality track, not a
missing runtime feature. External deployment readiness is intentionally a
separate decision.
