# Production chat output design: primary-source survey

Research date: 2026-12-18
Scope: response contracts, structured answer blocks, citations/evidence, abstention and uncertainty, and conversational UX. Sources are official product documentation, public specifications, or canonical open-source project documentation/repos. This report separates observed implementation patterns from recommendations for Flux.

## Executive summary

The strongest common pattern is a two-layer response: a typed machine-facing envelope plus a human-facing answer made of renderable blocks. The envelope must make lifecycle state, refusal/abstention, evidence, and follow-up needs explicit; the prose should be treated as one block among several rather than the entire contract.

The primary sources converge on five production rules:

1. **Use schemas for the contract, not for truth.** OpenAI Structured Outputs and LangChain structured output make shape validation reliable, but neither makes claims correct or grounded. A valid object can still contain unsupported assertions. [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs), [LangChain structured output](https://github.com/langchain-ai/docs/blob/main/src/oss/langchain/structured-output.mdx)
2. **Keep evidence addressable.** OpenAI exposes URL citation annotations with offsets, titles, and URLs; Anthropic exposes document citations tied to character, page, or block locations. Evidence should therefore have stable IDs and precise spans, not just a source URL footer. [OpenAI web search](https://developers.openai.com/api/docs/guides/tools-web-search?api-mode=responses), [Anthropic citations](https://platform.claude.com/docs/en/build-with-claude/citations)
3. **Make non-answer states first-class.** OpenAI documents refusal and incomplete-output edge cases for structured responses; its Model Spec recommends calibrated uncertainty and explicitly ranks a no-answer above a hedged wrong answer. [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=chat), [OpenAI Model Spec: express uncertainty](https://model-spec.openai.com/2025-12-18.html)
4. **Treat streaming as typed events and conversation as durable state.** LangGraph’s v2 stream format uses a consistent `type`/namespace/data envelope, while persistence and interrupts support continuation, human input, and recovery. [LangGraph streaming](https://langchain-ai.github.io/langgraph/how-tos/streaming-from-final-node/), [LangGraph persistence](https://langchain-ai.github.io/langgraph/concepts/persistence/), [LangGraph interrupts](https://langchain-ai.github.io/langgraph/concepts/breakpoints/?h=break)
5. **Evaluate the output pipeline at claim, retrieval, and conversation levels.** Ragas and DeepEval separate faithfulness, answer relevancy, and retrieval precision/recall/relevancy; DeepEval also provides multi-turn variants. [Ragas metrics](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/), [DeepEval metrics](https://deepeval.com/docs/metrics-introduction), [DeepEval RAG evaluation](https://deepeval.com/guides/guides-rag-evaluation)

## 1. What the primary implementations expose

### OpenAI Responses API

The Responses API is not a single text field. OpenAI’s prompt-engineering documentation shows an `output` array that may contain messages, tool calls, and reasoning-related items, and warns clients not to assume text is at `output[0].content[0].text`. The SDK’s `output_text` helper is a convenience aggregation, not a replacement for inspecting the typed output items. [OpenAI prompt engineering](https://developers.openai.com/api/docs/guides/prompt-engineering)

For application-controlled answer blocks, Structured Outputs constrains model output to a supplied JSON Schema. OpenAI explicitly distinguishes schema adherence from JSON mode, recommends Structured Outputs when supported, and recommends clear key names/descriptions plus evals for the chosen structure. It also documents that refusals and incomplete responses may not conform to the requested schema and must be handled separately. [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses)

For web-grounded answers, the Responses web-search tool returns a search-call item and a message item. The message’s text carries `url_citation` annotations containing the cited URL, title, and character start/end positions; OpenAI says interfaces displaying web results must show prominent, clickable inline citations. [OpenAI web search](https://developers.openai.com/api/docs/guides/tools-web-search?api-mode=responses)

**Design implication:** preserve provider output items and annotations in an internal trace, then project them into a stable product contract. Do not flatten a response to a string before extracting tool state, refusal, completion state, and citation spans.

### Anthropic Messages API

Anthropic tool use is an explicit round trip: the model returns `tool_use` blocks and `stop_reason: "tool_use"`; the application executes client tools and returns `tool_result` blocks. This gives the UI and orchestration layer a clear intermediate state rather than pretending the assistant has already completed an answer. [Anthropic tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)

Anthropic’s citations feature makes evidence granularity part of the input model. Documents can be supplied as text, PDF, custom content, URL, or uploaded file. Citation locations are respectively character indices, page numbers, or block indices. [Anthropic citations](https://platform.claude.com/docs/en/build-with-claude/citations)

**Design implication:** a citation object should carry `source_id`, `locator_type`, and a locator value (for example `start/end`, `page`, or `block`) so the renderer can deep-link or highlight the exact supporting region.

### LangChain and LangGraph

LangChain’s structured-output implementation returns a typed object in the agent state under `structured_response`; it supports provider-native structured output or a tool-strategy fallback. The project explicitly positions the result as something the UI can map to cards, tables, charts, or step-by-step renderers instead of parsing prose. [LangChain structured output](https://github.com/langchain-ai/docs/blob/main/src/oss/langchain/structured-output.mdx), [LangChain frontend structured output](https://github.com/langchain-ai/docs/blob/main/src/oss/langchain/frontend/structured-output.mdx)

LangGraph’s v2 streaming format wraps every chunk in a consistent `StreamPart` with `type`, namespace, and data. Its stream modes separate state values, node updates, messages, custom events, checkpoints, tasks, and debug information. [LangGraph streaming](https://langchain-ai.github.io/langgraph/how-tos/streaming-from-final-node/)

LangGraph persistence uses a checkpointer for thread-scoped state and a store for cross-thread application data. Interrupts persist graph state, expose a JSON-serializable payload to the caller, and resume with a `Command`; the documentation recommends event streaming when an application needs to surface interrupt state. [LangGraph persistence](https://langchain-ai.github.io/langgraph/concepts/persistence/), [LangGraph interrupts](https://langchain-ai.github.io/langgraph/concepts/breakpoints/?h=break)

**Design implication:** model chat output and workflow events separately. A user-visible answer block can be derived from graph state, while progress, tool activity, approval requests, and recovery remain typed events with their own lifecycle.

### Ragas and DeepEval

Ragas provides metrics for both retrieval and generation: context precision/recall, response relevancy, faithfulness, and related agent metrics. [Ragas available metrics](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/)

DeepEval defines answer relevancy, faithfulness, contextual relevancy, contextual precision, and contextual recall. Its documentation describes faithfulness as comparing claims extracted from the output with truths found in the actual retrieval context, and its multi-turn metrics evaluate each conversational turn with a sliding window. [DeepEval metrics introduction](https://deepeval.com/docs/metrics-introduction), [DeepEval multi-turn evaluation](https://deepeval.com/guides/guides-multi-turn-evaluation-metrics)

**Design implication:** store enough runtime data to evaluate the answer later: user input, normalized answer blocks, retrieved context IDs/text, citations attached to claims, tool trace, and conversation turn boundaries. A final string alone cannot support groundedness or retrieval diagnostics.

### Perplexity and NotebookLM scope note

Perplexity’s official Search API returns ranked results as JSON—title, URL, extracted page text, and dates—and directs applications needing a generated answer with citations to its Agent API. This is useful evidence for separating search-result objects from generated-answer objects, even though the Search API itself does not define a full chat answer contract. [Perplexity Search API](https://docs.perplexity.ai/docs/search/quickstart)

I did not use NotebookLM as a design source. I found no stable public consumer API documentation exposing a response contract comparable to the APIs above; undocumented browser behavior or community reverse engineering would not meet this survey’s primary-source requirement.

## 2. Recommended response contract

The following is a product-level contract synthesized from the primary sources. It is intentionally provider-neutral and should be versioned independently from any model provider.

```json
{
  "schema_version": "chat.answer.v1",
  "run": {
    "id": "run_...",
    "status": "completed",
    "started_at": "...",
    "completed_at": "..."
  },
  "answer": {
    "stance": "supported | mixed | insufficient_evidence | refused | needs_clarification",
    "summary": "Short direct answer, or a bounded non-answer.",
    "blocks": [
      {
        "id": "block_1",
        "type": "paragraph | bullets | steps | table | code | quote | callout | question",
        "content": {},
        "claim_ids": ["claim_1"]
      }
    ]
  },
  "claims": [
    {
      "id": "claim_1",
      "text": "Atomic factual claim",
      "support": "supported | partially_supported | unsupported | contradicted",
      "citation_ids": ["cite_1"]
    }
  ],
  "citations": [
    {
      "id": "cite_1",
      "source_id": "doc_or_url_id",
      "title": "Source title",
      "url": "https://...",
      "locator": {"type": "page | character_range | block | url", "value": {}},
      "snippet": "Optional short evidence preview"
    }
  ],
  "uncertainty": {
    "level": "none | low | medium | high",
    "reason": "missing_evidence | ambiguous_intent | conflicting_sources | stale_data | model_limit",
    "user_action": "clarify | provide_source | verify_externally | none"
  },
  "follow_up": {
    "kind": "none | clarification | approval | retry | browse_more",
    "question": null,
    "options": []
  }
}
```

Contract rules:

- `run.status` is a lifecycle value, not inferred from a socket closing. At minimum distinguish `completed`, `failed`, `incomplete`, `cancelled`, and `awaiting_input`.
- `answer.stance` is mandatory. “No evidence” and “refused” are different outcomes and should render differently.
- Claims are atomic enough to cite independently. Do not attach one citation to a long paragraph containing unrelated assertions.
- Citations are normalized into a product-owned shape while retaining provider-specific raw metadata for audit/debugging.
- `uncertainty` describes why confidence is limited and what the user can do next; it is not a decorative percentage.
- `blocks` are semantic, not Markdown blobs. Renderers can choose cards, tables, expandable evidence, or plain text without reparsing prose.
- The contract is validatable, but validation failure is itself a terminal/error event and must not silently become an empty answer.

## 3. Structured answer blocks and conversational UX

### Prefer a small vocabulary of semantic blocks

The LangChain frontend documentation gives the clearest open-source precedent: structured responses can map to cards, tables, charts, step-by-step breakdowns, and domain-specific renderers. A practical initial vocabulary is paragraph, bullets, steps, table, code, quote, callout, and question. [LangChain frontend structured output](https://github.com/langchain-ai/docs/blob/main/src/oss/langchain/frontend/structured-output.mdx)

Do not make every sentence a separate UI object. Use blocks for meaningful presentation changes, and use claim IDs inside blocks for evidence attachment. This preserves a natural conversational reading order while keeping factual support inspectable.

### Stream progress, not unstable final truth

LangGraph’s typed stream modes support a useful separation: token/message deltas for responsiveness, state updates for workflow progress, and interrupts for user input. [LangGraph streaming](https://langchain-ai.github.io/langgraph/how-tos/streaming-from-final-node/), [LangGraph interrupts](https://langchain-ai.github.io/langgraph/concepts/breakpoints/?h=break)

Recommended UX sequence:

1. Show an immediate assistant placeholder with the user’s request understood in one line when useful.
2. Stream short status events only when they explain real work: searching, checking sources, waiting for approval, or retrying.
3. Stream provisional text, but mark citations and claims final only when the answer contract is complete and validated.
4. Render evidence adjacent to the supported block, with an expandable source detail view.
5. If the run pauses, render the interrupt as an actionable question with explicit options; do not show it as an unexplained error.
6. If the run fails or is incomplete, preserve already-visible work and show a bounded recovery action rather than claiming success.

Conversation state should be thread-scoped and durable where the product promises continuation. LangGraph’s checkpointer/store distinction is a useful model: short-term conversation and workflow state are different from durable user preferences or cross-thread facts. [LangGraph persistence](https://langchain-ai.github.io/langgraph/concepts/persistence/)

## 4. Citations and evidence presentation

### Evidence model

Use three layers:

- **Source record:** canonical URL or document ID, title, publisher, retrieval timestamp, and access metadata.
- **Evidence locator:** exact page, character range, block index, or URL annotation. Anthropic’s citation types and OpenAI’s URL offsets show why this matters. [Anthropic citations](https://platform.claude.com/docs/en/build-with-claude/citations), [OpenAI web search](https://developers.openai.com/api/docs/guides/tools-web-search?api-mode=responses)
- **Claim edge:** a link from an atomic claim to one or more evidence records, with support status.

The UI should show inline markers close to the supported claim and offer a source drawer/popover containing title, URL, locator, and a short snippet. “Sources” at the bottom can supplement inline evidence but should not replace it for factual answers.

### Evidence failure states

Make these visible and testable:

- retrieved source but no supporting span;
- multiple sources disagree;
- source is stale or inaccessible;
- answer contains a claim with no citation when the mode requires citations;
- citation points to a source, but the cited span does not entail the claim.

Do not convert these into a generic “confidence score.” They are different remediation paths: retrieve more, ask for clarification, show disagreement, or abstain.

## 5. Abstention and uncertainty

OpenAI’s Model Spec says the assistant should express uncertainty when uncertainty could influence user behavior, with heightened caution for high-stakes situations. It explicitly ranks a confident right answer above a hedged right answer, a no answer, a hedged wrong answer, and a confident wrong answer. [OpenAI Model Spec: express uncertainty](https://model-spec.openai.com/2025-12-18.html)

Translate that guidance into deterministic product behavior:

- **Clarification:** intent or required parameters are ambiguous. Ask one focused question and offer choices when possible.
- **Insufficient evidence:** the knowledge boundary is clear but retrieved evidence cannot support the answer. Say what is missing and offer a source request or broader search.
- **Conflicting evidence:** present the disagreement and attribute each side; do not average incompatible claims into a single confident sentence.
- **Stale/volatile information:** disclose the freshness boundary and use a current retrieval path when available.
- **Refusal:** explain the safe boundary briefly and offer a safe adjacent alternative when appropriate.

Uncertainty should be local. Qualify the affected claim or block, not the entire response if only one part is uncertain. Avoid unsupported numeric confidence unless it is calibrated against an evaluation set; a qualitative reason plus next action is more actionable.

## 6. Evaluation plan for output quality

The contract enables evaluation at separate layers:

| Layer | Core questions | Suggested signals |
|---|---|---|
| Contract | Is the response parseable and lifecycle-complete? | schema validity, terminal-state correctness, block-type validity |
| Conversation | Does it understand context and ask useful follow-ups? | multi-turn relevancy, clarification success, state continuity |
| Retrieval | Did it fetch focused and sufficient evidence? | context precision, context recall, contextual relevancy |
| Grounding | Is each factual claim supported by cited evidence? | faithfulness, unsupported-claim rate, citation entailment |
| Answer quality | Does it answer the user directly and usefully? | answer relevancy, factual correctness, human preference |
| UX | Is the response understandable and recoverable? | time-to-first-useful-event, completion rate, retry/abandon rate |

Ragas and DeepEval provide the retrieval/generation decomposition needed for this matrix; DeepEval’s multi-turn metrics are particularly relevant for conversational RAG. [Ragas metrics](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/), [DeepEval RAG evaluation](https://deepeval.com/guides/guides-rag-evaluation), [DeepEval multi-turn metrics](https://deepeval.com/guides/guides-multi-turn-evaluation-metrics)

Build a regression set containing:

- answerable questions with one clear source;
- answerable questions requiring multiple sources;
- no-answer questions;
- conflicting or stale sources;
- ambiguous follow-ups that require clarification;
- refusal/safety cases;
- interrupted streams and resumed approvals;
- malformed structured output, provider refusal, timeout, and partial completion.

Score both the final projection and the underlying trace. A polished answer with a wrong citation should fail grounding even if a human likes its wording.

## 7. Recommended implementation sequence for Flux

1. Define and version the provider-neutral envelope above, including terminal statuses and `awaiting_input`.
2. Add semantic answer blocks and claim IDs to the output projection; retain raw provider items and tool events in the trace.
3. Normalize OpenAI URL annotations and Anthropic document citations into one evidence model with source locators.
4. Add explicit stance/uncertainty/follow-up fields and route insufficient evidence, conflict, ambiguity, and refusal separately.
5. Make streaming events typed and distinguish provisional text from validated final blocks.
6. Persist the conversation/run state needed to resume after interrupts, reconnects, and approvals.
7. Add contract, citation, faithfulness, retrieval, multi-turn, and terminal-state evaluations before tuning wording or UI polish.

The central design choice is to make the answer inspectable without making the conversation feel mechanical: semantic blocks provide presentation control, atomic claim-to-evidence links provide trust, and explicit non-answer states prevent fluency from masking uncertainty.
