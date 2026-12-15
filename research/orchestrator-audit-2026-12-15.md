# Orchestrator audit — 2026-12-15

## Scope

This audit covers the root multi-agent control plane and its API integration:
reception, classification, admission, selection, planning, coordination,
specialist dispatch, termination, synthesis, validation, HITL, and runtime
quality gates. Domain-agent quality is not inferred from orchestrator routing
tests.

## Evidence collected

| Area | Command or artifact | Result |
|---|---|---|
| Full repository tests | `.venv\\Scripts\\pytest.exe -q --durations=20` | **PASS — 729/729**, 15m58s |
| Regression after classifier fix | orchestrator classification + library/project HITL tests | **PASS — 27/27**, 146.28s |
| Ruff | `.venv\\Scripts\\ruff.exe check src tests` | **PASS** |
| Repository quick gate | `.venv\\Scripts\\python.exe scripts/verify.py quick` | **PASS** |
| Strict stale/architecture gates | `.venv\\Scripts\\python.exe scripts/gates/run_gates.py --strict-stale` | **PASS** |
| Type checking | `scripts/verify.py ci` before final classifier-only patch | **PASS — pyright 0 errors** |
| Prometheus stage telemetry | `tests/integration/test_observability.py` + `tests/unit/shared/test_resilience_controls.py` | **PASS — 8/8; stage calls/errors/sum/p50/p95/max exported** |
| Security control regression | `tests/unit/harness/test_security_boundaries.py`, `test_guardrails.py`, `test_approval.py` | **PASS — 14/14** |
| Security campaign | `evals/orchestrator/security_campaign.py` → `evals/research/orchestrator_security_campaign_2026-12-15.json` | **PASS — 8/8** |
| Prompt registry coverage | `tests/unit/orchestrator/test_prompt_registry_coverage.py` → `evals/research/orchestrator_prompt_registry_audit_2026-12-15.json` | **PASS — 22/22 builders** |
| Prompt release gate | `tests/unit/shared/test_prompt_lifecycle.py` | **PASS — offline evidence, prompt-specific thresholds, rollback signal** |
| Runtime prompt trace linkage | `tests/unit/harness/test_trace.py`, `tests/unit/shared/test_audit.py` | **PASS — model spans/audit records carry prompt id and version** |
| Dataset split leakage control | `evals/orchestrator/split_manifest.py` → `evals/research/orchestrator_split_manifest_2026-12-15.json` | **PASS — 50 cases, disjoint request hashes, 31/15/4 split** |
| Controlled harness ablation | `evals/research/orchestrator_ablation_diagnostic_2026-12-15.json`, `orchestrator_ablation_extended_2026-12-15.json` | **PASS — full profile 1.00; leave-one-out failures map to disabled pillars** |
| Seeded topology baseline | `evals/research/orchestrator_architecture_baseline_offline_2026-12-15.json` | **PASS — 2 datasets × 3 topologies × 3 trials; hub-spoke pass^3 1.00** |
| Evaluation uncertainty | `evals/bench/metrics.py` + same topology artifact | **PASS — descriptive 95% CIs emitted for pass@1 and pass^k** |
| Multi-seed robustness | `evals/research/orchestrator_multi_seed_topology_baseline_2026-12-15.json` | **PASS — seeds 42/43/44 with seed-level aggregate CIs; offline limitation retained** |
| Live failure attribution | `evals/research/orchestrator_architecture_live_bounded_recheck_2026-12-15.json`, `orchestrator_architecture_live_bounded_failures_2026-12-15.json` | **PASS — provider connection failure classified as `provider_failure`, not MAST behavior** |
| Failure disposition taxonomy | `evals/bench/metrics.py` + `orchestrator_architecture_baseline_offline_2026-12-15.json` | **PASS — summaries distinguish transient infrastructure, permanent execution, and business-negative outcomes** |
| Baseline availability matrix | `evals/research/orchestrator_baseline_matrix_2026-12-15.json` | **PARTIAL — single-agent and full multi-agent offline rows measured; rule-only and live LLM-only remain explicitly not measured** |
| Live baseline matrix | `evals/research/orchestrator_baseline_matrix_live_bounded_2026-12-15.json` | **PASS for attribution — both live topologies reached the provider boundary and were classified `measured_with_provider_failures`; no quality conclusion is drawn** |
| Ablation coverage audit | `evals/research/orchestrator_ablation_coverage_2026-12-15.json` | **PARTIAL — validator, handoff, and coordinator validation/fan-out/replan policies covered; context/governance partial** |
| Control-plane proxy variants | `evals/research/orchestrator_control_plane_variants_2026-12-15.json` | **PASS for observable comparison, not causal isolation — full/without-handoff and hub-spoke/sequential variants measured with limitations** |
| Long-context lifecycle stress | `evals/research/orchestrator_context_lifecycle_stress_2026-12-15.json` | **PASS for mechanics — enabled compaction reduced selected estimate from 1,355 to 934 tokens and preserved a safe tool-pair cut; synthetic summarizer limitation retained** |
| Live provider graph | `evals/research/orchestrator_live_graph_probe_2026-12-14.json` | **PASS — completed, 0 provider errors** |
| Live graph latency | same artifact | 105.93s; classifier 12.81s, library 38.13s, web 51.99s, synthesis 12.39s |

The full suite emitted one existing local-Qdrant payload-index warning. It did
not fail a test and is not counted as a passed production capacity result.

## Corrective change

The previous full suite exposed four real integration failures. A request with
`intent_hint=library_agent` or `intent_hint=project_agent` was treated as an
unknown hint, classified as ambiguous, and completed through direct
clarification without reaching the specialist. The classifier now maps
concrete agent hints to the canonical classification contract, including risk
and approval metadata for project operations. The regression is covered in
`tests/unit/orchestrator/test_input_classification.py` and the four affected
integration cases now pass.

The security campaign also exposed and fixed a real MCP boundary issue: MCP
output redacted credentials but did not neutralize system/developer/instruction
markers. `scrub_mcp_secrets` now neutralizes those markers before downstream
handoff; the campaign passes 8/8 after the fix.

## Decision

**Control-plane regression status: PASS.** The tested local orchestrator path
is functionally stable against the current repository suite.

**Production promotion: NO-GO pending operational evidence.** The tests do not
prove VPS stability, capacity, SLO compliance, provider-quota behavior, or a
rehearsed canary rollback. The existing release record remains authoritative
for those gaps:

- deployed worker restart/poll-timeout remediation must be observed on VPS;
- RTO/RPO and 30–50 paper production-embedding workload remain unmeasured;
- production-like telemetry export and alerting are incomplete;
- end-to-end adversarial tool-output/exfiltration/scope-escalation campaign is
  incomplete;
- frozen evaluation manifests, ablations, and
  reproducibility freeze remain incomplete;
- canary, rollback rehearsal, SLO publication, and drift review remain
  unexecuted.

This distinction prevents a green local test suite from being mistaken for a
production deployment approval.
