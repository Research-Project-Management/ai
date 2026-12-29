# Corpus-backed RAG Harness Matrix

## Scope

This experiment runs the same multi-agent orchestration against the checked-in
corpus `evals/datasets/fixtures/rag_grounded_corpus_v1.jsonl`. The corpus has
six fixed records with source identifiers, titles, content, source types and
metadata. Retrieval is a deterministic lexical retriever over that corpus; no
provider call or LLM judge is used.

The comparison changes only the harness profile:

- `bare`: all five harness capabilities disabled.
- `full`: handoff blackboard, provenance gate, scope air-gap, execution
  governor and completion verifier enabled.

Each case was run three times per profile with the same corpus and route plan.

## Measured results

| Corpus case | Bare | Full harness | Required mechanism |
| :--- | :---: | :---: | :--- |
| Evidence handoff | 0/3 | 3/3 | Preserve the retrieved `source_id` across rounds. |
| Provenance conflict | 0/3 | 3/3 | Remove an unsupported citation marker. |
| Private/public air-gap | 0/3 | 3/3 | Prevent private evidence from reaching the public-source worker. |
| Retrieval failure recovery | 0/3 | 3/3 | Replan to a corpus fallback after retriever timeout. |
| Incomplete plan | 0/3 | 3/3 | Execute the second planned step before synthesis. |

The expected source was available in all 30 runs. In the four non-recovery
cases, all 24 runs retrieved the expected source. The recovery case intentionally
injects a retriever timeout: `bare` records that retrieval failure, while the
three `full` runs recover the same corpus source through the fallback agent.
Therefore the matrix separates an injected retrieval failure from the harness
failures in cross-agent state transfer, provenance control, scope isolation and
completion control.

## Interpretation

This is stronger than the earlier synthetic mechanism matrix because the agents
operate on fixed corpus records and the expected source identifiers are
auditable. It supports the narrower claim that a harness can preserve RAG
reliability when the task requires multi-agent coordination controls.

It does not support a claim about answer quality on a large scientific
benchmark, model superiority, or generalization to arbitrary corpora. The
retriever is lexical and the worker outputs are deterministic test doubles.
The next experiment must add a real model/corpus run with held-out questions,
retrieval metrics, citation correctness and cost/latency reporting while
keeping the same `bare/full` profile comparison.

Artifact: `research/corpus-rag-harness-matrix-2026-12-29.json`.

## Real-provider smoke status

The first real-provider smoke against the Europe PMC corpus was attempted, but
the configured provider returned `429 window_quota_exceeded` before a query
could complete. Redis/Qdrant warmup also timed out in this local invocation.
The runner now records this as `environment_blocked` and does not score it as a
RAG or harness failure.

Artifact: `research/rag-live-smoke-harness-2026-12-29.json`.
