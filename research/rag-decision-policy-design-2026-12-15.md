# RAG decision policy redesign — 2026-12-15

## Decision

The RAG workflow will not use a reranker score as an answer-quality score.
Ranking, evidence sufficiency, claim support, and answer release are separate
decisions with separate interfaces and evidence.

The runtime has one conservative policy while calibration data is incomplete:
semantic adjudication may propose a verdict, but a failed or unassessed
verification step cannot publish a citation or a supposedly complete answer.
No historical numeric cutoff is retained as a compatibility default.

## Four modules and their interfaces

### 1. Retrieval ranking

Input: query, corpus scope, candidate passages.

Output: ordered passages and ranking telemetry only.

Invariant: ranking scores are ordinal signals. They may order passages, but do
not mean probability of relevance, sufficiency, truth, or answer correctness.

### 2. Evidence sufficiency

Input: query, ordered evidence set, source/facet coverage, answerability
signals.

Output:

```text
SUFFICIENT | INSUFFICIENT | AMBIGUOUS
missing_facets: structured list
follow_up_queries: bounded list
score: optional calibrated probability, never raw reranker score
```

`score` is optional until a calibrator has independent labels and holdout
validation. The categorical verdict remains the source of truth while that
condition is unmet.

### 3. Claim support

Input: one extracted claim and only the evidence explicitly linked to it.

Output:

```text
SUPPORTED | PARTIAL | REFUTED | INSUFFICIENT
evidence_ids: validated identifiers
confidence: optional calibrated probability
rationale: short audit text
```

`REFUTED` is not merged with `INSUFFICIENT`: contradiction and absence have
different release consequences.

### 4. Answer release

Input: evidence verdict, claim-support links, faithfulness verdict, citation
integrity, provider status.

Output:

```text
RELEASE_COMPLETE
RELEASE_PARTIAL
ABSTAIN
RETRY
OPERATIONAL_ERROR
```

Release invariants:

- no claim with `REFUTED` support can be released;
- no factual claim without supported/partial evidence can receive a citation;
- incomplete support assessment is never treated as support;
- invalid verifier output fails closed;
- a partial answer must state the missing facet/source rather than imply full coverage;
- provider failure is an operational outcome, not a scientific evidence verdict.

## Decision table

| Evidence | Claim support | Verification/provider | Decision |
|---|---|---|---|
| empty/incorrect | any | any | `ABSTAIN` or bounded `RETRY` |
| ambiguous | all supported/partial | valid and faithful | `RELEASE_PARTIAL` |
| sufficient | all supported | valid and faithful | `RELEASE_COMPLETE` |
| any | refuted/insufficient | any | `ABSTAIN` or revise |
| any | unassessed/pending | invalid/unavailable | `ABSTAIN` |
| any | any | provider failure | `OPERATIONAL_ERROR` |

## Calibration rule

There is no universal threshold. A numeric operating point is admissible only
for a named event and only after:

1. paper-disjoint calibration, validation, and holdout splits;
2. independently labelled outcomes for that event;
3. calibration metrics (Brier/ECE) and discrimination metrics;
4. risk–coverage analysis with an explicit false-release cost;
5. repeated holdout confidence intervals and slice checks;
6. a recorded promotion decision and rollback artifact.

If any condition is missing, the numeric score remains telemetry and the
categorical fail-closed policy is used. This is not a legacy compatibility
path; it is the deliberately specified pre-calibration mode.

## Removal list

- historical CRAG score bands `0.45/0.18`;
- any constructor/config fields that accept those bands;
- language that calls raw ranking scores confidence;
- fallback that promotes an available passage to citation without support;
- fallback that treats invalid LLM JSON as a positive verdict;
- mixed answer/retrieval/release metrics presented as one accuracy number.

## Required telemetry

Every invocation records the decision stage and reason, without secrets:

```text
retrieval_mode, candidate_count, evidence_count
evidence_verdict, missing_facets
claim_status_counts, citation_markers_requested/emitted/removed
faithfulness_verdict, release_decision, release_reason
provider_status, retries, latency, token usage
```

This design is the stopping contract: further tuning is justified only by a
measured failure of one module or a new labelled evaluation slice.
