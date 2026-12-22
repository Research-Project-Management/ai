# Production AI assistant architecture: primary-source findings

Research focus: RAG routing/grounding/abstention, streaming and retry semantics, and agent orchestration/handoff evaluation. Sources are first-party documentation/specifications where available.

## 1. RAG routing, grounding, and abstention

- **Use retrieval as an explicit evidence boundary.** OpenAI’s file-search documentation describes retrieval as semantic plus keyword search over a managed knowledge base, and returns file citations in the assistant message. It also supports including the retrieved results for inspection and metadata filters for narrowing the corpus: [OpenAI File Search](https://developers.openai.com/api/docs/guides/tools-file-search).
- **Treat retrieval quality as a routing decision, not only a ranking problem.** OpenAI notes that supplying wrong context can make an answer impossible, while too much irrelevant context can drown out the useful evidence and increase hallucination risk: [Optimizing LLM Accuracy](https://developers.openai.com/api/docs/guides/optimizing-llm-accuracy).
- **Hybrid retrieval is useful when semantic similarity and exact identifiers fail differently.** Qdrant documents dense + BM25 retrieval with fusion, and recommends RRF as the safe default when there is no evaluation set; weights should be tuned on labeled train/validation queries and retuned when the corpus, chunking, or embedding model changes: [Qdrant hybrid queries](https://qdrant.tech/documentation/search/hybrid-queries/), [Qdrant hybrid-search tuning](https://qdrant.tech/documentation/search-tuning/how-to-tune-hybrid-search/).
- **Apply authorization and business filters during retrieval.** Qdrant supports payload filters and recommends payload indexes for fields used in filtering: [Qdrant filtering](https://qdrant.tech/documentation/search/filtering/).
- **Grounding should be inspectable.** OpenAI exposes file annotations and can include the underlying file-search results; the design implication is to persist source IDs/chunk IDs and make the answer’s evidence available to both the client and evaluators. If evidence is absent, contradictory, or below a tuned relevance threshold, route to a bounded “insufficient evidence / clarify” response rather than silently filling gaps from model memory. The threshold and abstention policy should be evaluated on no-answer and adversarial queries, not chosen from a single similarity score.

### Flux recommendation

Implement a retrieval gate before generation: classify the request as knowledge-grounded, action/tool, conversational, or ambiguous; for knowledge-grounded requests, retrieve with tenant/ACL filters, optionally fuse lexical and dense candidates, and require a minimum evidence policy. Return citations and an explicit abstention reason when the policy is not met. Measure retrieval recall/precision separately from answer groundedness and citation correctness.

## 2. Streaming/API failure semantics and retries

- **OpenAI streaming is an event lifecycle, not merely token text.** The Responses API streams typed SSE events. OpenAI specifically says to keep text provisional until `response.completed`; `response.output_text.done` finalizes one text part but does not prove the whole response succeeded. Clients must handle `response.incomplete`, `response.failed`, `error`, and the case where iteration ends without a terminal event: [OpenAI streaming responses](https://developers.openai.com/api/docs/guides/streaming-responses).
- **FastAPI’s SSE implementation defines a useful wire contract.** SSE uses `text/event-stream`; events may carry `data`, `event`, `id`, and `retry`. FastAPI recommends keep-alive pings and sets cache/proxy-related headers for its SSE response: [FastAPI SSE](https://fastapi.tiangolo.com/tutorial/server-sent-events/), [FastAPI SSE reference](https://fastapi.tiangolo.com/reference/sse/).
- **The browser protocol supports resumability.** The WHATWG HTML standard says clients reconnect after a closed connection, accept a server-provided `retry` delay, and send `Last-Event-ID` when reconnecting after events with an `id`. HTTP 204 tells the client to stop reconnecting: [WHATWG Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html).
- **Retries must be bounded and failure-aware.** OpenAI’s official SDKs retry temporary failures with exponential backoff; the documented defaults are two retries, and rate-limit failures still count toward the per-minute limit: [OpenAI rate limits](https://developers.openai.com/api/docs/guides/rate-limits).
- **Streaming reconnect is not the same as replaying a request.** A dropped stream may have delivered some events and may have triggered side effects. The protocol’s `id`/`Last-Event-ID` mechanism supports replay from a known cursor, but only if the server stores an event log or can deterministically regenerate events. Non-idempotent tool calls need an idempotency key and durable status before any client retry.

### Flux recommendation

Define a versioned event envelope with `run_id`, monotonic `event_id`, event type, and terminal status. Emit explicit `completed`, `failed`, `incomplete`, `cancelled`, and `aborted` events; never infer success from socket closure. Support resume from `Last-Event-ID` (or an equivalent application cursor), bound reconnect attempts, and retry only idempotent operations. Keep provider retries separate from workflow retries so latency, cost, and duplicate side effects remain observable.

## 3. Agent orchestration, handoffs, and evaluation

- **Prefer explicit state and control flow for production workflows.** LangGraph models workflows as graphs of typed/shared state, nodes, and fixed or conditional edges, and is designed for long-running, stateful agents with durable execution, streaming, and human-in-the-loop control: [LangGraph overview](https://langchain-ai.github.io/langgraph/), [LangGraph Graph API](https://langchain-ai.github.io/langgraph/concepts/multi_agent/).
- **Handoffs should carry a validated contract.** OpenAI’s Agents SDK treats handoffs as a primitive for delegation and supports typed handoff input, local JSON validation, and an `on_handoff` callback for logging or persistence: [OpenAI Agents SDK handoffs](https://openai.github.io/openai-agents-python/handoffs/). This supports passing a small structured transfer payload instead of relying on implicit shared context.
- **Choose supervisor vs handoff topology deliberately.** LangGraph documents supervisor and swarm patterns: a supervisor centrally delegates, while agents can hand off dynamically to other specialists: [LangGraph multi-agent](https://github.com/langchain-ai/langgraphjs/blob/main/docs/docs/agents/multi-agent.md). For Flux, use the smallest topology that makes ownership and failure boundaries clear; avoid unrestricted agent-to-agent loops.
- **Tracing is part of the production control plane.** OpenAI’s Agents SDK tracing records model calls, tool calls, guardrails, handoffs, and custom events: [OpenAI Agents tracing](https://openai.github.io/openai-agents-python/tracing/). The traces should make it possible to identify which node, tool, retrieval result, or handoff caused a failure.
- **Evaluate workflows, not just final text.** OpenAI recommends selecting representative inputs, including observed failure cases, and checking both final responses and intermediate actions such as tool calls or handoffs. Run the same saved cases before and after changes and compare traces: [Evaluate agent workflows](https://developers.openai.com/api/docs/guides/agent-evals).

### Flux recommendation

Model the assistant as a durable state machine with explicit node ownership, typed handoff payloads, hop/time/token budgets, cancellation, and a terminal outcome. Record every routing decision, retrieval result set, tool call, handoff, retry, approval, and user-visible event under one run ID. Build a regression set that scores: route selection, retrieval sufficiency, citation/grounding, tool argument validity, handoff correctness, policy/approval behavior, latency/cost, and terminal-state correctness. Include interrupted streams, provider 429/5xx, empty retrieval, conflicting sources, malformed tool output, duplicate reconnects, and handoff loops.

## Cross-cutting design rules

1. **Evidence before fluency:** no qualifying evidence means abstain, clarify, or use an explicitly labeled non-grounded mode.
2. **Terminal states are explicit:** a completed stream, a failed stream, an incomplete stream, and a cancelled stream are different outcomes.
3. **Retries are scoped:** retry only transient, idempotent work; use backoff and budgets; persist idempotency keys for side effects.
4. **Orchestration is observable:** every agent/tool/retrieval boundary needs structured traces and replayable evaluation fixtures.
5. **Tune against held-out data:** retrieval fusion, thresholds, routing, and handoff policies should be validated on cases not used for tuning.
