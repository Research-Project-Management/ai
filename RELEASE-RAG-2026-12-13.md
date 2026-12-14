# RAG release-readiness record — 2026-12-13

Candidate: working tree based on `e6e2ceb` (`master`), with uncommitted changes.
Scope: `ai/agents/rag`, its shared contracts, persistence, evaluator, and the
orchestration seams required to invoke it.

Decision: **NO-GO** for production deployment at this checkpoint. The RAG
implementation has a production-shaped contract and verification path, but the
release evidence is not complete yet. This record intentionally distinguishes
what passed from what remains unrun or unproven.

## Evidence

| Check | Command / evidence | Result | Notes |
|---|---|---|---|
| Lint | `python scripts/verify.py quick` | PASS | Ruff passed. |
| AST quality and architecture gates | `python scripts/verify.py quick` | PASS | No new violations and no stale baseline entries. |
| Type checking | `python scripts/verify.py ci` | PASS | `0 errors, 0 warnings, 0 informations` for `src/`. |
| RAG acceptance contracts | `pytest tests/unit/evals/test_rag_acceptance.py -q` | PASS | 5 tests passed, including real `AgentDefinition.handler` invocation. |
| Composed RAG acceptance execution | `pytest tests/integration/test_rag_agent.py -q` | PASS | 8 tests passed, including Qdrant → composed `rag_agent` → acceptance scoring. |
| Citation integrity | `pytest tests/integration/test_citations.py::test_citation_integrity_guard_strips_phantom_citations -q` | PASS | Canonical sanitizer preserves punctuation and removes phantom markers. |
| RAG subsystem suite | `python scripts/verify.py subsystem rag` | PASS | Ruff, AST gates, pyright (0 errors), and 97 tests passed; 1 local-Qdrant warning. |
| Repository pytest slices | `pytest tests/unit -q` + `pytest tests/integration -q` | PASS | 497 unit + 191 integration = 688 passed; latest RAG integration file rerun after the final test addition: 8 passed. 2 local-Qdrant warnings. |
| Production configuration validation | `Settings` production validators | PASS | LLM, Postgres, non-loopback Redis/Qdrant, and non-placeholder internal key are required. |
| Dependency consistency | `python -m pip check` | PASS | No broken requirements found. |
| Current production baseline | SSH read-only `/health/ready` on AI VPS | PASS | HTTP 200; Postgres, Redis, and Qdrant healthy. |
| Candidate deployment identity | AI VPS container image `sha-e6e2ceb` | UNMATCHED | Local candidate has uncommitted changes; current production image is the previous committed baseline, not this candidate. |
| In-process capacity baseline | `evals/bench/sse_load_bench.py --levels 1,1,2,4,8 ...` | FAIL / NO-GO | The harness exercises the full `/chat` root graph (not the isolated `rag_agent`) with a simulated LLM and now disables `tracemalloc` by default so instrumentation does not distort latency. Warmed measurements remained p95 TTFT ~0.35s / 0.61s / 1.57s / 2.70s with max event-loop lag ~0.15s / 0.25s / 0.57s / 1.30s; all 8 requests completed, but the serving path still has no agreed staging budget. This is diagnostic rather than an RAG-specific staging result, and remains a release-blocking signal until staging evidence exists. |
| Staging smoke test | deployed staging endpoint | BLOCKED | No staging deployment evidence attached to this candidate. |
| Load/performance budget | RAG p95 and concurrency report | BLOCKED | No release-candidate load result attached. |
| Dependency vulnerability scan | `.venv\\Scripts\\pip-audit.exe --local --cache-dir .tmp\\pip-audit-cache --format json --output .tmp\\pip-audit.json` | FAIL / NO-GO | `orjson 3.13.0` has 4 PYSEC/CVE findings; it is the latest index release and the feed reports no fix version. It is transitively required by LangGraph/LangSmith packages. Report: `.tmp/pip-audit.json`. |
| Static security scan | Bandit full-source scan | UNVERIFIED | The scan process was terminated before producing a report; no pass is claimed. |
| Rollback rehearsal | staged rollback record | BLOCKED | No practiced rollback evidence attached. |

## Required before GO

1. Run the scientific acceptance fixture through a fully composed RAG module
   backed by the target Qdrant/embedding configuration; retain per-case output,
   outcome, citation precision/recall, abstention, latency, and token usage.
2. Run the RAG load benchmark with explicit p50/p95/p99 latency, error rate,
   queue depth, cache hit rate, and cost/token budgets.
3. Run security checks for document ingestion, source isolation, SSRF/file
   handling, prompt injection, secret redaction, and dependency vulnerabilities.
4. Exercise staging smoke tests and a rollback/kill-switch rehearsal, then
   record the actual approver separately from the QA recommendation.

## Active release blocker

Do not promote this candidate while the vulnerable `orjson` runtime remains in
the deployable environment. Resolve it by adopting an upstream fixed release or
by replacing/removing the transitive dependency with a tested LangGraph stack;
do not suppress the audit finding or pin an older vulnerable version.

### Resolution decision recorded 2026-12-14

The dependency path was traced to the production-required LangGraph Postgres
checkpointer, LangGraph SDK, and LangSmith serialization paths. No upstream
fixed `orjson` release is available, and the compatibility fork discussed in
security guidance is not available from the configured package index. A local
module shadow, monkeypatch, downgrade, or untested fork would create an
unverifiable compatibility/security debt, so none was accepted.

The candidate therefore remains **NO-GO** until one of these verifiable events
occurs:

1. An upstream fixed release is published and passes the dependency audit and
   full verification suite; or
2. The LangGraph persistence/SDK stack is migrated to a supported JSON path,
   with integration, performance, and rollback evidence attached.

This is an upstream supply-chain blocker, not an intentionally deferred code
cleanup item.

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

The implementation is at **capability/design Level 4–4.5/5**: the graph,
provenance, grounding policy, source snapshot binding, caching boundaries, and
acceptance seam are in place. It is not Level 5 until the release evidence above
is generated from the actual composed deployment and the remaining operational
gates are green.
