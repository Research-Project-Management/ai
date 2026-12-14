# RAG confidence-threshold calibration survey

Date: 2026-12-14

## Decision

The current `RAG_CRAG_CORRECT_SCORE=0.45` and
`RAG_CRAG_INCORRECT_SCORE=0.18` are **engineering heuristics**, not empirically
calibrated probabilities and not values inherited from the CRAG paper. They
must not be presented as accuracy, confidence, or scientific evidence.

The values are retained only as bounded runtime defaults until a
corpus-specific calibration study replaces them.

## What the source literature actually supports

Corrective RAG (CRAG) uses a learned retrieval evaluator and three actions:
Correct, Ambiguous, and Incorrect. Its published implementation describes an
upper and lower threshold, but reports setting them empirically for each
evaluation setting. The reported evaluator score range is `[-1, 1]`, with
threshold pairs:

| Setting | Upper | Lower |
|---|---:|---:|
| PopQA | 0.59 | -0.99 |
| PubHealth / ARC-Challenge | 0.50 | -0.91 |
| Biography | 0.95 | -0.91 |

The same paper uses a separately reported strip-filter threshold of `-0.5`.
These values are not transferable to this repository because our score is a
different quantity: a normalized/combined reranker score from hybrid retrieval,
remote reranking, and local fallback paths. The CRAG evaluator is a fine-tuned
T5-large relevance model trained with positive/negative relevance labels.

Sources:

- Yan et al., *Corrective Retrieval Augmented Generation*, Section 4.2/4.3 and
  Appendix B.3: https://arxiv.org/abs/2401.15884
- Published PDF lines describing empirical dataset-specific thresholds:
  https://openreview.net/attachment?id=HHeDtTQibwg&name=pdf#page=14
- BGE reranker documentation, which describes reranker scores as pairwise
  scoring outputs rather than universal probabilities:
  https://bge-model.com/Introduction/reranker.html

Recent evidence-sufficiency work also supports calibrating a separate
claim/evidence verifier and aggregating coverage, relation strength, conflict,
and uncertainty rather than treating one passage score as answer confidence.
See SURE-RAG: https://arxiv.org/abs/2605.03534

## Current repository implementation

The current bands are implemented in
`src/ai/agents/rag/workflow/policies/confidence.py` and configured in
`src/ai/shared/config/rag.py`:

```text
top rerank score >= 0.45 → correct
top rerank score <= 0.18 with no meaningful lexical coverage → incorrect
otherwise → ambiguous
```

The implementation has lexical/full-context guards, so the score alone is not
the complete decision. However, there is currently no fitted calibration
model, reliability diagram, ECE/Brier report, or held-out threshold-selection
experiment proving that `0.45` and `0.18` are optimal.

## Required calibration experiment

1. Build a calibration set from QASPER/SciFact plus the target scientific
   corpus, including answerable, insufficient, and conflicting evidence cases.
2. Run the exact production retrieval/reranker/fallback path and record raw
   scores, query features, source count, evidence coverage, and answerability.
3. Label passage relevance and set-level sufficiency independently; do not use
   the generated answer as the only label.
4. Fit candidate calibration methods on a train/calibration split:
   logistic/Platt scaling, isotonic regression, and a small set-level verifier.
5. Select thresholds on calibration data only, using the desired operating
   point (for scientific writing: constrain false-answer risk first).
6. Freeze thresholds and evaluate once on a held-out test split and across
   seeds/providers.
7. Report AUROC/AUPRC, Brier score, ECE, risk-coverage, false-answer rate,
   correct-abstention rate, retrieval metrics, latency, and cost.

The threshold-selection objective must be explicit. A reasonable initial
selective objective is:

```text
minimize unsupported/false answers
subject to coverage >= target
and p95 latency/cost <= budget
```

Until this experiment is complete, the correct status is:

```text
0.45/0.18 = provisional heuristic operating bands
scientific calibration = not yet performed
```

## Independent reference frames for redesign

The redesign must not optimize one arbitrary score against itself. It should
compare at least these independent frames:

1. **IR relevance frame:** whether a gold evidence paragraph is present in the
   selected set; report Recall@k, MRR, nDCG, and threshold confusion matrices.
2. **Probabilistic calibration frame:** whether a score can predict the binary
   event "retrieved evidence is sufficient"; report reliability curves, Brier
   score, ECE, AUROC, and AUPRC after fitting a calibrator.
3. **Selective prediction frame:** measure risk as coverage changes; choose the
   operating point by a risk-coverage curve, not by a fixed round number.
4. **Claim/evidence frame:** label answer claims as supported, partial,
   contradicted, or insufficient; aggregate coverage, conflict, relation
   strength, and uncertainty at answer level. A passage relevance score alone
   cannot establish claim support.
5. **Decision-cost frame:** set an explicit cost matrix. For scientific
   writing, a false supported-looking answer must cost substantially more than
   an abstention or an extra retrieval call.
6. **Operational frame:** reject thresholds that improve safety only by
   exceeding latency, provider-error, or cost budgets.

Thresholds should be accepted only when the selected operating point is stable
across these frames and across corpus/provider/seed slices. If they disagree,
the system should keep an abstention/ambiguous band rather than force a single
binary decision.

## Execution status

The production benchmark runner was extended to persist raw per-query reranker
scores. The rerun needed to populate the calibration table was attempted on
2026-12-14 but was blocked during document ingestion by an upstream embedding
API connection failure. No synthetic scores or failed-run outputs are used as
calibration evidence.

An independent zero-network lexical-fallback profile was measured separately
on 57 answerable QASPER queries (hit@5 label). This is a diagnostic reference
frame, not a production calibration and must not be mixed with remote
cross-encoder scores:

```text
score range: 0.080000–0.743333
raw-score ECE (descriptive only): 0.134397
best F1 threshold on this slice: 0.272367
  precision=0.566038, recall=1.0, coverage=0.929825
nearest 0.1795 threshold:
  precision=0.535714, recall=1.0, coverage=0.982456
nearest 0.4515 threshold:
  precision=0.733333, recall=0.366667, coverage=0.263158
```

This demonstrates two things without claiming a final threshold: score scale
and operating points are profile-dependent, and a fixed `0.45` can discard
most gold-hit queries for the lexical profile. The raw artifact is
`evals/rag/results/qasper-lexical-score-calibration-30p-60q.json` and the
threshold sweep is
`evals/rag/results/qasper-lexical-threshold-sweep-hit5.json`.
