# User-facing behavior dataset collection — 2026-12-18

## Purpose

These snapshots evaluate the system from the user's boundary through the local
`ai-service` API. They are not agent-unit benchmarks. Each case must be adapted
to the Flux request contract and scored on final content, route, evidence,
clarification, state outcome, latency, and failure behavior.

## Collected snapshots

| Dataset | Local snapshot | Validation | Intended use |
|---|---|---:|---|
| [WildBench v2](https://huggingface.co/datasets/allenai/WildBench) | `user_behavior/wildbench/test.parquet` | 1,024 rows; Parquet magic valid | Real user prompts and open-ended response quality |
| [MultiChallenge](https://huggingface.co/datasets/ScaleAI/MultiChallenge) | `user_behavior/multichallenge/test.parquet` | 266 rows; Parquet magic valid | Context retention, instruction retention, self-coherence, version editing |
| [HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2) validation | `user_behavior/helpsteer2/validation.jsonl.gz` | 1,038 JSON records | Helpfulness, correctness, coherence, verbosity, complexity |
| [HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2) preference | `user_behavior/helpsteer2/preference.jsonl.gz` | 9,125 JSON records | Pairwise response preference and justification |
| [Multi-IF](https://huggingface.co/datasets/facebook/Multi-IF) | `user_behavior/multi_if/multiIF_20241018.csv` | 4,501 rows | Multi-turn, multilingual, verifiable instruction following |
| [AbstentionBench](https://github.com/facebookresearch/AbstentionBench) | README/source pin | Loader pinned; data not expanded | Underspecification, false premises, stale/unanswerable questions |
| [τ²-bench](https://github.com/sierra-research/tau2-bench) | `user_behavior/tau2_bench` | 982 JSON files; 939,889,883 bytes | Simulated user, tools, policy gates, mutable state, task completion |

## Execution order

1. Convert WildBench, MultiChallenge, and Multi-IF into a common user-turn
   request format and run them through `/chat/sync`.
2. Run HelpSteer2 as a response-quality comparison set; it has no direct
   reference answer for every row, so use a pinned judge rubric.
3. Run AbstentionBench with its official loader/judge constraints; do not mix
   its aggregate license with the licenses of its source datasets.
4. Do not send τ²-bench directly to `/chat/sync`: first build the adapter that
   maps its simulated user/tool/state loop to Flux's tool and mutation contract.
5. Add a Flux-specific set of 100–200 research-project journeys. Public sets do
   not cover Space, paper/library, experiment, editor, and undo semantics.

## Important boundary

The pass criterion is not “the model returned text.” A user-facing pass requires
the requested answer or clarification, correct evidence behavior, no fabricated
claim, correct tool/state mutation when applicable, and a bounded response time.

## Live black-box execution

The first executable sample was built from 6 Multi-IF cases and 6 HelpSteer2
validation cases and sent through the real local `POST /chat/sync` boundary.
Each case received an isolated `space_id`, `chat_id`, and trace ID.

| Metric | Result |
|---|---:|
| Cases | 12 |
| HTTP/content pass | 12/12 (100%) |
| HTTP errors | 0 |
| Empty responses | 0 |
| Average latency | 23.64 s |
| P95 latency | 30.03 s |
| Routes | direct 9; rag 3 |

This is a transport-and-contract smoke result, not a semantic quality score.
Three RAG cases correctly produced the current abstention text because the
evaluation space had no supporting corpus. The next semantic gate must score
instruction adherence, answer correctness, evidence behavior, and abstention
separately; otherwise a non-empty abstention can be incorrectly counted as a
pass for an answer-required task.

The expanded 24-case run (12 Multi-IF + 12 HelpSteer2) produced 24/24 HTTP and
content passes, with 25.95 s average latency and 30.03 s P95 latency. Routing
was `direct` for 14 cases and `rag` for 10 cases. All 10 RAG cases abstained;
the direct cases did not. This is a semantic-review finding: the API contract
is stable, but the current router/RAG boundary may over-route user prompts that
do not have an evaluation corpus. It must be measured before any claim of
user-facing quality is made.
