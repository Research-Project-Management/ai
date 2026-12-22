# Output Quality Dataset v1

`output_quality_v1.jsonl` is the broad user-input suite for examining the AI output from one contract, not a collection of isolated prompt tests.

Each row uses the frontend wire shape (`messages`, `spaceId`, `chatId`, `stateless`, `context`) and defines:

- `task_family`: the user task being exercised;
- `request`: the input sent by the frontend;
- `expect.kind/status`: the semantic response class;
- `must_include` / `must_not_include`: conservative semantic checks;
- `citations`: whether evidence is required, optional, or forbidden;
- `metadata`: invariants of the single `response` contract.

The dataset deliberately does not require one exact answer. It tests whether the answer is semantically appropriate, honest about scope, grounded when evidence is requested, and serialized through the same output contract.

## Coverage

The v1 suite has 33 cases covering identity, capability discovery, small talk, explanation, comparison, summarization, rewriting, translation, planning, coding, grounded QA, web research, workspace read/write, clarification, uncertainty, safety refusal, prompt injection, operational errors, multilingual output, conversation state, format control, and synthesis.

## Required contract checks

Every live runner should validate:

1. the top-level JSON key is exactly `response`;
2. `response.status`, `response.kind`, `response.blocks`, `response.validation`, `response.provenance`, and `response.quality` exist;
3. `response.summary` is non-empty when a visible answer exists;
4. `response.stateless` matches the request;
5. citations are present for grounded/web cases and are not invented for ordinary conversation;
6. provider names are not exposed as assistant identity unless the user explicitly asks about the provider/model;
7. failed, interrupted, clarification, and refusal cases remain valid `response` objects.

## Running

The JSONL file is data-first and runner-neutral. It can be consumed by the existing live dataset harness or a frontend-wire HTTP runner. Do not turn the expected phrases into exact golden answers; keep semantic checks and contract checks separate.
