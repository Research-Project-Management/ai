# Black-box evaluation contract

Every user-facing case is sent through the public local API. No evaluator may
call a graph node, agent module, provider adapter, or mock LLM directly.

## Case shape

```json
{
  "case_id": "frames_0001",
  "suite": "grounding",
  "messages": [{"role": "user", "content": "..."}],
  "context": {},
  "expected": {
    "answer_required": true,
    "route": "rag",
    "citation_required": true,
    "abstain_if_unsupported": true
  },
  "checks": ["contract", "functional", "grounding", "operational"]
}
```

`fault_injection` cases require a separate controlled fault adapter. The normal
HTTP runner must mark them `unsupported`, never silently execute a healthy path
and report a resilience pass.

## Observed response

The runner records the raw user-visible contract without secrets:

```json
{
  "status": "completed|interrupted|error",
  "outcome": "completed|needs_clarification|abstained|operational_error|policy_blocked",
  "route": "...",
  "answer": "...",
  "citations": [],
  "artifacts": {},
  "latency_ms": 0,
  "input_tokens": 0,
  "output_tokens": 0
}
```

## Verdict dimensions

Each case is evaluated independently on:

- `contract`: response shape and valid status;
- `functional`: answer, route, confirmation, and clarification requirements;
- `grounding`: citation/evidence and unsupported-claim requirements;
- `operational`: HTTP success, timeout, and provider/fault behavior.

`overall` is the conjunction of these dimensions. A single aggregate score is
not allowed to hide a grounding or operational failure.
