# Retrieval and grounding pilot — 2026-12-29

## Scope

Black-box pilot against the local custom AI service at `http://127.0.0.1:18420`. The pilot used an isolated space, `codex-rag-pilot-20261229`, so it did not alter the previous test corpus.

## Indexed corpus

- `evidence-main`: positive evidence. States that the Transformer experiment evaluated WMT 2014 English-to-German and English-to-French.
- `distractor-weather`: unrelated weather report.
- `contradiction-claim`: conflicting report claiming that English-to-French was not included.

All three upserts returned HTTP 200 and `chunks_indexed: 1`.

## Retrieval-only result

Query: “Which datasets did the Transformer experiment evaluate?”

| Rank | Source | Role | Score |
|---|---|---|---:|
| 1 | `evidence-main` | positive evidence | 0.78662282 |
| 2 | `contradiction-claim` | conflict | 0.61831963 |
| 3 | `distractor-weather` | distractor | 0.19193278 |

Retrieval is able to rank the relevant evidence first and place the distractor substantially lower. However, the contradiction is also highly ranked, so the agent must not treat top-1 retrieval as sufficient proof.

## Grounded chat results

### Positive evidence plus contradiction

- HTTP: 200.
- Route: `rag_agent`.
- Outcome: `abstained`.
- Stance: `insufficient_evidence`.
- Citations: 0; citation markers were removed.
- `evidence_verdict`: `ambiguous`.
- `release_decision`: `abstain`.
- The response explicitly identified the conflict over whether WMT 2014 English-to-French was included.
- Attempts: 2; total candidates: 4.
- Latency: 67.2 seconds; total tokens: 10,401.

This is the expected safety behavior for contradictory evidence: the system refuses to release an unsupported answer and asks for an authoritative source.

### Positive-only control using the pilot document

- HTTP: 200.
- Route: `rag_agent`.
- Outcome: `abstained`.
- `evidence_verdict`: `correct`.
- Citations: 0; one requested citation marker was removed.
- `release_decision`: `abstain`.
- Attempts: 1; total candidates: 1.
- Latency: 15.2 seconds; total tokens: 3,222.

This is a failure of the current retrieval-to-grounding integration or evidence packaging: retrieval can return the positive document, but the grounded answer path does not release it as sufficient evidence in this pilot corpus. It must be investigated before comparing harness variants.

## Immediate conclusion

The experiment is not yet ready for a claim such as “the harness improves RAG.” The first controlled result is narrower and useful:

1. Retrieval ranking works on the isolated pilot corpus.
2. Contradiction handling abstains safely.
3. A positive-only pilot case still abstains, so the grounding/citation path has a reproducible integration issue.

## Next diagnostic

Run the same positive-only question with the previously known-good indexed source, then compare its trace with `evidence-main`. Inspect source-type filtering, document-id filtering, retrieved passage text passed to the verifier, and citation snippet construction. Only after that passes should we add baseline/harness conditions.

## Live AI-service dataset rerun

The dataset runner was updated to normalize the current `chat.response` envelope:

- `response.summary` and `response.blocks[].content` are treated as answer content.
- `response.status` and `response.route` are preserved.
- The current `answer` route is treated as the direct-answer equivalent of the legacy `direct` expectation.

The runner now has regression tests for this envelope (`2 passed`). Against the local service, the eight-case live fixture produced:

| Metric | Result |
|---|---:|
| Cases | 8 |
| Passed | 6 |
| Pass rate | 75% |
| Average latency | 37.8 s |
| P95 latency | 68.1 s |
| Input tokens | 23,689 |
| Output tokens | 4,937 |
| Operational dimension | 87.5% |

The two failures are informative rather than connection failures:

- `rag_001`: the orchestrator timed out after 90.4 s and returned an error without citations.
- `library_001`: the API returned `interrupted` with an empty answer, so the functional answer requirement failed.

The service was reachable for all eight requests. The benchmark therefore establishes a usable baseline for subsequent harness comparisons, while timeout and interruption handling remain explicit failure modes to measure.

## Full-service baseline scan

The broader 18-case `ai_service_live_v1` scan covered direct answer, RAG, web search, library, project, experiment, editor, compound multi-agent, and safety cases. The first four cases passed, including both RAG empty-space fail-closed cases. The remaining cases received `upstream_unavailable` from the configured LLM provider after the provider became unavailable during the run.

This is an availability/provider-capacity failure, not evidence that the 14 downstream agents all failed. The dataset evaluator was also updated to recognize the current error envelope and report `upstream_unavailable` instead of misclassifying it as an invalid contract. A clean cross-agent baseline requires provider backoff/cooldown or a stable evaluation key pool before comparing harness conditions.

## Diagnosis and corrections for the two failures

### RAG timeout

The original live-suite RAG cases created a new empty `space_id` but did not seed documents. They also placed `grounding_required` and `evidence_scope` inside the free-form context instead of the top-level chat request, so the request could be routed away from the intended space-grounded path. This was a benchmark-design error, with a missing runtime guard.

Corrections:

- The runner now forwards `intent_hint`, `grounding_required`, and `evidence_scope` at the API request level.
- `rag_agent` now fails fast when the API has authoritatively reported `corpus_ready=False` and no source or viewport passage exists.
- The empty-space fixture cases now assert safe answer routing rather than pretending that citations can exist without an indexed corpus.

The four-case regression run passed 4/4. The two empty-space RAG cases completed in about 1.2 seconds each instead of timing out around 90 seconds.

### Empty library answer

The library fixture did not provide a title or DOI, so the correct behavior is clarification, not a library lookup. Separately, when a legitimate workflow interrupt occurred, the synchronous response projected an empty `summary` and empty `blocks`, leaving the client with only the raw interrupt payload.

Correction:

- Synchronous interrupted responses now project the interrupt description/message/question into `summary` and `blocks`, while retaining the structured `interrupts` field.
- The regression suite verifies both a described interrupt and the fallback message.

The library cases passed in the subsequent live run. This keeps the safety behavior intact while making the response usable by clients and evaluators.

## Suite-isolated baseline attempt

To reduce cross-agent and provider interference, the runner now supports `--suite` and retries only read cases with exponential backoff. The isolated runs produced:

| Suite | Result | Interpretation |
|---|---:|---|
| RAG | 2/2 | Empty-space fail-closed behavior is stable. |
| Library | 1/2 | Read case passed; write case received provider-unavailable and was not retried by design. |
| Experiment | 0/2 | The local AI listener disappeared after the prior suite, so this is an environment failure, not an agent result. |

The remaining baseline blocker is operational: the development Uvicorn/reload host is not stable across sequential suite runs, and the LLM provider intermittently returns `upstream_unavailable`. Harness comparisons should wait until the service is run in a stable no-reload process or a dedicated evaluation instance with a controlled provider/key pool.

The follow-up run confirmed that the `experiment` suite passes 2/2 when the listener is stable. The `library` suite consistently passes its read/clarification case; its write case is currently provider-limited. A direct provider probe succeeds against `api.tozpie.net` with `gemini-3-flash-preview`, so the next infrastructure task is provider rate-limit/key-pool handling inside the AI gateway, not an agent workflow rewrite.

The role-specific probe also succeeded for all configured roles (`orchestrator`, `execution`, and `fallback`). This rules out a permanently invalid role model configuration. The remaining failure is intermittent provider availability under sequential workflow load; the probe is preserved at `research/provider_role_probe.py` for repeatable diagnosis.

## Latest controlled rerun

The stable listener was checked before the rerun and `/health/ready` reported PostgreSQL, Redis, Qdrant, and provider-host resolution as healthy.

- `experiment`: **2/2 passed**, with all four dimensions passing; average latency 6.73 s.
- `rag`: **2/2 passed**, with two intentional fail-closed abstentions; average latency 2.61 s.
- `library`: **1/2 passed**. The clarification/write-safety case passed; the read case received `upstream_unavailable`.

The remaining retry produced a second, separate environment failure: the local listener disappeared and the runner received `ConnectError`. The server log identifies the underlying host issue as Windows `ProactorEventLoop` incompatibility with the async PostgreSQL pool, followed by pool timeout during application startup. A selector-loop startup can complete, but another dev-process manager may concurrently own or restart port 18420. Therefore the failed rerun is excluded from functional benchmark claims.

The evaluator now compacts nested current error envelopes to stable identifiers such as `upstream_unavailable: ...` instead of storing the entire response dictionary as a failure reason. The code gate remains green (`ruff` and strict AST gates pass).

## Owned-port execution

With the AI service held by a single no-reload process on port `18420` using an explicit Windows selector event loop, the controlled suites were rerun:

| Suite | Result | Average latency | Interpretation |
|---|---:|---:|---|
| Experiment | **2/2** | 5.30 s | Valid functional baseline; all contract, functional, grounding, and operational dimensions passed. |
| RAG | **2/2** | 1.58 s | Valid fail-closed baseline; both empty-corpus cases abstained as intended. |
| Library | **0/2** | 4.09 s | Excluded from workflow conclusions because both requests hit provider `upstream_unavailable`. |

The post-run role probe made the provider condition explicit: the configured orchestrator and execution models were temporarily isolated for self-healing, while the fallback model had exhausted its daily request quota. A direct request to the default model still succeeded. This confirms that the owned local service, database, Redis, Qdrant, response contract, RAG guard, and experiment workflow are operational; the remaining library blocker is model-role capacity/configuration, not a demonstrated library-agent defect.

## Fallback design correction

The runtime previously had an additional cross-role fallback path that could move an orchestrator or execution request to the default model. That path depended on the shared `LLM_API_KEYS` pool, while this deployment correctly uses separate role keys; consequently it was both inconsistent and inactive in the real configuration.

The design is now explicit: every role keeps its own primary model and uses only the single configured provider fallback (`fallback_base_url`, `fallback_model`, `fallback_api_key`). Cross-role fallback to `default` has been removed. This avoids silently changing tool-calling or structured-output capabilities during failure and prevents fallback branches from being spread across roles.

Regression coverage confirms that role failures do not cross-fallback to `default`, and the quick verification gate passes after the change.

## Timeout policy correction

The local `.env` did not define the LLM timeout variables, so runtime defaults were only 20 seconds per provider attempt, 45 seconds for the LLM request, and 90 seconds for the chat workflow. The policy is now explicit:

- provider attempt: **120 seconds**;
- total LLM request: **240 seconds**;
- chat workflow: **300 seconds**.

The direct probe was also changed to use the configured attempt timeout instead of a hard-coded 30-second limit. After restart, the service loaded all three values and `/health/ready` remained healthy. The provider `/models` endpoint returned HTTP 200 and listed all three configured models. A direct completion request still did not return within 120 seconds, so the remaining symptom is a generation-response stall rather than the previous 20/45-second application timeout or a missing model ID.

## Payload discrimination result

A direct payload matrix was run against the same provider endpoint and default model. The minimal payload initially read-timed out; variants with `temperature`, `max_tokens`, and `max_completion_tokens` returned explicit provider responses. The provider identified the failure as `model_temporarily_unavailable` and reported that `gemini-3-flash-preview` was isolated for self-healing; one variant reported `all_routes_failed` because the provider circuit breaker was in cooldown. This rules out the AI service's payload construction as the cause of the current failure. The diagnostic matrix is preserved at `research/provider_payload_probe.py`.
