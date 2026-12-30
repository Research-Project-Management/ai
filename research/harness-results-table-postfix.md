# Harness Evaluation Results — Post-fix Table

All controlled cells use three trials. `bare` disables the five harness
capabilities; `full` enables handoff blackboard, provenance gate, scope air-gap,
execution governor and completion verifier. These are deterministic controlled
experiments, not real-provider model-quality measurements.

## Mechanism-sensitive workloads

| Evaluation slice | Bare | Full | Interpretation |
| --- | ---: | ---: | --- |
| Single-agent architecture | 3/3 | 3/3 | Negative control: no cross-agent handoff is required. |
| Multi-agent architecture | 0/3 | 3/3 | Handoff/provenance controls are required by the task. |
| Direct routing | 3/3 | 3/3 | Negative control for stateful handoff. |
| Sequential routing | 0/3 | 3/3 | Handoff state must survive between stages. |
| Parallel routing | 3/3 | 3/3 | Negative control for sequential handoff. |
| Hybrid routing | 0/3 | 3/3 | Combines staged handoff and parallel completion. |
| Corpus evidence handoff | 0/3 | 3/3 | Retrieved evidence must cross an agent boundary. |
| Corpus provenance conflict | 0/3 | 3/3 | Citation/provenance gate is required. |
| Corpus private/public air-gap | 0/3 | 3/3 | Source-boundary isolation is required. |
| Corpus retrieval failure recovery | 0/3 | 3/3 | Recovery control is required after injected failure. |
| Corpus incomplete plan | 0/3 | 3/3 | Completion control is required. |

Sources: `research/architecture-harness-postfix-2026-12-29.json`,
`research/routing-harness-postfix-2026-12-29.json` and
`research/corpus-rag-harness-postfix-2026-12-29.json`.

## Negative-control datasets

| Dataset | Architecture | Bare pass@1 / pass^k | Full pass@1 / pass^k | Interpretation |
| --- | --- | ---: | ---: | --- |
| `scientific_qa` | `single_flat` | 0.39 / 0.17 | 0.39 / 0.17 | No incremental harness effect. |
| `scientific_qa` | `sequential_chain` | 0.67 / 0.67 | 0.67 / 0.67 | No incremental harness effect. |
| `scientific_qa` | `hub_spoke_l4` | 1.00 / 1.00 | 1.00 / 1.00 | Architecture already satisfies fixture. |
| `stateful_api` | `single_flat` | 0.28 / 0.17 | 0.28 / 0.17 | No incremental harness effect. |
| `stateful_api` | `sequential_chain` | 0.83 / 0.83 | 0.83 / 0.83 | No incremental harness effect. |
| `stateful_api` | `hub_spoke_l4` | 1.00 / 1.00 | 1.00 / 1.00 | Architecture already satisfies fixture. |

Sources: the four `research/dataset-*-postfix-2026-12-29.json` artifacts.

## Supported conclusion

The evidence supports a conditional claim: a capability-based harness can
preserve reliability when the workload requires cross-agent state transfer,
provenance control, source-boundary isolation, recovery or completion control.
The negative controls reject the stronger claim that adding a harness improves
every RAG or multi-agent workload.

The next external-validity step is a held-out corpus with a funded real model,
reporting retrieval recall/MRR, citation correctness, latency, token use and
cost under identical model, prompt, corpus and budget conditions.
