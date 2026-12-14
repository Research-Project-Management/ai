# RAG / agent production-paper evidence — 2026-12-14

## Verified engineering evidence

- RAG subsystem gate: ruff, AST boundaries, pyright, and 97 tests pass.
- Unit suite: 497 tests pass.
- Integration suite baseline: 191 tests pass; the affected RAG integration
  module passes 8 tests after adding the composed acceptance execution case.
- The composed acceptance case exercises Qdrant retrieval, the real
  `build_rag_agent_definition` handler, grounding/citation projection, and the
  acceptance scorer.
- `pip check` and source vulture pass.

## Controlled ablation evidence

The offline extended harness ablation contains 24 scenarios and was run with
one deterministic trial per scenario:

| Profile | pass@1 | pass^1 |
|---|---:|---:|
| bare | 0.25 | 0.25 |
| without_blackboard | 0.75 | 0.75 |
| without_provenance | 0.75 | 0.75 |
| without_airgap | 0.79 | 0.79 |
| without_governor | 0.79 | 0.79 |
| without_verifier | 0.79 | 0.79 |
| full | 1.00 | 1.00 |

This supports a claim that the combined harness capabilities improve the
controlled orchestration scenarios. It does **not** estimate scientific RAG
answer accuracy, retrieval recall, citation correctness over a representative
corpus, or real-model generalization.

## Performance and security limitations

The in-process simulated-LLM SSE benchmark is diagnostic, not a staging
capacity result: it exercises the full `/chat` serving path with empty local
service URLs. The harness now disables `tracemalloc` by default because that
instrumentation materially distorts latency and event-loop lag. In a warmed
stateful run, p95 TTFT was approximately 0.35s/0.61s/1.57s/2.70s at levels
1/2/4/8, with all eight level-8 requests completing; maximum event-loop lag
was approximately 0.15s/0.25s/0.57s/1.30s. A stateless direct-graph run was
slower at level 8 (p95 TTFT approximately 4.12s, loop lag approximately 3.64s),
so the serving path still requires a staging budget and targeted profiling.

`pip-audit` found four unpatched vulnerabilities in transitive `orjson==3.13.0`.
This is a release blocker until the upstream dependency path has a fixed,
tested resolution. See [the security scan record](rag-security-scan-2026-12-14.md).

## Claims allowed in a paper now

The project can honestly claim a bounded, provenance-aware RAG workflow with
deterministic acceptance scoring and a controlled multi-agent ablation result.
It cannot yet claim production-grade capacity, vulnerability-free deployment,
or statistically reliable scientific QA quality. Those require a versioned
scientific corpus, reviewed labels, multi-seed trials, real model/provider
configuration, and staging load/security evidence.
