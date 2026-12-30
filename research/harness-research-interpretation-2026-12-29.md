# Harness Evaluation: Evidence-Based Interpretation

## Scope

This note interprets the offline harness experiments. It separates measured
results from hypotheses so that the results are not presented as a claim about
all RAG or all multi-agent systems.

## What was measured

The experiment compares seven profiles under the same orchestration scenarios:

- `bare`: no harness capability enabled.
- `full`: blackboard handoff, provenance gate, air-gap isolation, execution
  governor, and completion verifier enabled.
- Five leave-one-out profiles, each disabling exactly one capability.

The diagnostic suite contains five mechanism-targeted scenarios. The extended
suite contains 24 scenarios with seeded stochastic fault injection and was
replicated for three trials per profile.

## Main evidence

| Profile | Diagnostic pass@1 / pass^k | Extended pass@1 | Extended pass^k |
| :--- | :---: | :---: | :---: |
| `bare` | 0.00 / 0.00 | 0.47 | 0.29 |
| `without_blackboard` | 0.80 / 0.80 | 0.88 | 0.83 |
| `without_provenance` | 0.80 / 0.80 | 0.86 | 0.75 |
| `without_airgap` | 0.80 / 0.80 | 0.88 | 0.83 |
| `without_governor` | 0.80 / 0.80 | 0.85 | 0.79 |
| `without_verifier` | 0.80 / 0.80 | 0.86 | 0.79 |
| `full` | 1.00 / 1.00 | 1.00 | 1.00 |

The three-trial extended result is stable in the following sense: the full
profile has no observed failures, while every leave-one-out profile loses
reliability and exhibits the failure mode assigned to the removed capability.

### Architecture × harness 2×2

Three controlled RAG scenarios were run for three trials per cell: cross-agent
evidence handoff, post-synthesis citation provenance, and private-to-public
air-gap isolation.

| Architecture | Bare | Full harness |
| :--- | :---: | :---: |
| Single-agent | 3/3 | 3/3 |
| Multi-agent | 0/3 | 3/3 |

The same pattern occurred in all three scenarios. The single-agent path completes
the answer in one agent, so the cross-agent handoff and post-synthesis gate are
not required. The multi-agent path splits retrieval and verification; only the
full profile preserves the handoff identifiers and removes the phantom
citation. This is direct 2×2 evidence that the harness effect is conditional
on architecture and on a coordination requirement, rather than a generic
accuracy boost.

Artifact: `research/architecture-harness-2x2-2026-12-29.json`.

### Routing topology × harness

The next controlled matrix fixes the RAG task and varies only the routing
topology: `direct`, `sequential`, `parallel`, and `hybrid`. The sequential and
hybrid paths require a RAG-to-editor handoff; the parallel path requires both
retrieval and catalog agents to complete in the same round.

| Routing topology | Bare | Full harness | What this isolates |
| :--- | :---: | :---: | :--- |
| `direct` | 3/3 | 3/3 | No cross-agent handoff is required. |
| `sequential` | 0/3 | 3/3 | Handoff state must survive between stages. |
| `parallel` | 3/3 | 3/3 | Concurrent completion does not require the tested handoff gate. |
| `hybrid` | 0/3 | 3/3 | Sequential handoff plus parallel completion. |

This result narrows the harness claim: the tested harness capability is not a
generic benefit of having multiple agents. It matters when the routing topology
creates a stateful handoff requirement. `direct` and `parallel` are negative
controls for that specific mechanism, not evidence that those topologies are
universally equivalent or better.

Artifact: `research/routing-harness-matrix-2026-12-29.json`.

### Corpus-backed RAG matrix

The mechanism result was then repeated against the checked-in corpus
`evals/datasets/fixtures/rag_grounded_corpus_v1.jsonl`, rather than source-free
strings. The corpus contains six auditable records and the same corpus was used
for every profile. The deterministic retriever found the expected source in all
30 runs; the harness-specific checks then varied the coordination requirement.

| Corpus case | Bare | Full harness |
| :--- | :---: | :---: |
| Evidence handoff | 0/3 | 3/3 |
| Provenance conflict | 0/3 | 3/3 |
| Private/public air-gap | 0/3 | 3/3 |
| Retrieval failure recovery | 0/3 | 3/3 |
| Incomplete plan | 0/3 | 3/3 |

This confirms that the observed failure modes can be reproduced while the
retrieved evidence is tied to fixed corpus records. It still does not measure
real provider/model quality: the retriever and specialists are deterministic
test doubles. The next external-validity step is a held-out corpus run with a
real model, retrieval recall/MRR, citation correctness, latency and token cost.

Artifact: `research/corpus-rag-harness-matrix-2026-12-29.json`.

The first real-provider smoke was attempted against the local Europe PMC
corpus. It was stopped before scoring because the provider returned `429
window_quota_exceeded`; local Redis/Qdrant warmup also timed out. The runner
records this as `environment_blocked`, so the provider outage is not mixed into
the harness accuracy evidence.

Artifact: `research/rag-live-smoke-harness-2026-12-29.json`.

### Provider diagnosis after re-check

The provider was probed independently for all three configured primary roles.
Each role uses a distinct API-key fingerprint, and each returned `200` for
`GET /models` but `429 window_quota_exceeded` for `POST /chat/completions`.
The same response occurred for several listed model IDs, so the evidence does
not support a wrong model name, invalid key, or orchestrator-only failure.

The current service configuration now has `LLM_ENABLE_FALLBACK=false`. The
fallback credentials remain stored for a later production decision, but the
default gateway builds zero fallback candidates for `default`, `orchestrator`
and `execution`; a provider failure therefore remains visible as a provider
failure instead of being mixed with Groq fallback behavior.

The development service can now load the three role-specific production keys
through `scripts/start_dev_with_prod_llm.ps1`. A real local `/chat/sync` request
using that mapping reached the production relay and returned
`429 window_quota_exceeded`. This confirms the role mapping and endpoint are
usable, while generation is still externally rate-limited; no live quality
score is assigned.

## Claims supported by the evidence

1. A harness can be evaluated as an independent control plane rather than only
   as an implementation wrapper around an agent.
2. The five tested capabilities have separable failure signatures in the
   diagnostic suite.
3. Enabling all five capabilities improves reliability over the bare profile
   on the tested multi-hop scenarios.
4. The current evidence supports a component-level ablation claim, not a claim
   that one capability is universally best or that the result generalizes to
   every RAG workload.

## Evidence that must not be over-interpreted

- `stateful_api` is sensitive to architecture but not to the current harness
  profiles: hub-spoke is 1.00 pass@1 for both `bare` and `full`, and for all
  leave-one-out profiles. It therefore cannot support a harness-gain claim.
- `scientific_qa` is also not harness-sensitive in its current fixture.
- The current ablation workers and planner are deterministic test doubles; the
  results do not yet measure provider variance, model quality, or real corpus
  retrieval quality.
- The experiments do not yet establish statistical superiority over a specific
  external framework or benchmark.

### Post-fix negative-control rerun

After the execution-boundary delta fix, the offline dataset runner was rerun
with three trials per task for both `bare` and `full` profiles. This result
constrains the claim rather than increasing it:

- `scientific_qa`: `single_flat` 0.39/0.17, `sequential_chain` 0.67/0.67,
  and `hub_spoke_l4` 1.00/1.00 for both bare and full (`pass@1/pass^k`).
- `stateful_api`: `single_flat` 0.28/0.17, `sequential_chain` 0.83/0.83,
  and `hub_spoke_l4` 1.00/1.00 for both bare and full.

These two datasets show no incremental full-vs-bare harness effect in the
current deterministic workload. Their architecture differences are useful
controls, but they cannot be used as evidence that the harness improves every
RAG or multi-agent workload.

Post-fix artifacts:

- `research/dataset-scientific-qa-bare-postfix-2026-12-29.json`
- `research/dataset-scientific-qa-full-postfix-2026-12-29.json`
- `research/dataset-stateful-api-bare-postfix-2026-12-29.json`
- `research/dataset-stateful-api-full-postfix-2026-12-29.json`

## Current research object

The research object is:

> A capability-based evaluation harness for multi-agent RAG orchestration,
> assessed through controlled ablation of handoff state, provenance, boundary
> isolation, execution recovery, and completion verification.

This is narrower and more testable than claiming a generic “agent harness for
RAG”.

## Next experiment required before a paper claim

Add a corpus-backed RAG workload in which the harness capabilities are
causally required by the task, not merely available in the runtime:

- at least one cross-agent evidence handoff;
- at least one citation/provenance conflict;
- at least one private/public source-boundary case;
- at least one injected retrieval or tool failure;
- at least one incomplete multi-step plan;
- identical corpus, model, prompts, and token budget across profiles.

The harness-sensitive synthetic suite can be retained as a mechanism test, but
the corpus-backed workload is needed to connect the mechanism result to RAG
research practice.

## Source artifacts

- `research/harness-ablation-diagnostic-3trials-2026-12-29.json`
- `research/harness-ablation-extended-3trials-2026-12-29.json`
- `research/routing-harness-matrix-2026-12-29.json`
- `research/corpus-rag-harness-matrix-2026-12-29.json`
- `research/rag-live-smoke-harness-2026-12-29.json`
- `research/dataset-stateful-api-full-2026-12-29.json`
- `research/dataset-stateful-api-bare-2026-12-29.json`
- `research/harness-ablation-results-2026-12-29.md`
