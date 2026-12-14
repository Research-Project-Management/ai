# Orchestrator glossary

## Task Understanding

Semantic facts inferred from an input envelope: intent, domains, capabilities,
ambiguity, scope, missing information, evidence, and confidence. It does not
choose an agent or authorize an operation.

## Execution Decision

The policy result applied to a task understanding. It defines the allowed
execution mode, disposition, topology, complexity, risk, evidence, approval,
and clarification requirements.

## Route Decision

The executable routing plan selected by the selector or planner. It may choose
direct response, specialist delegation, or synthesis and contains targets and
planned stages.

## Classification Result

The immutable pair of `TaskUnderstanding` and `ExecutionDecision` produced
before route selection. It is the boundary object between classification and
governance.

## Classification Context

A bounded projection of relevant conversation and workspace state supplied to
the classifier. It may include the active topic, summary, current artifact,
recent turns, unresolved questions, previous decisions, and workspace
constraints and dialogue slots. Each fact carries provenance, scope,
confidence, and optional expiry metadata. It is not the full conversation
transcript.
