# Retrieval pilot source audit

## Scope and current design

The current protocol is layered rather than one unified pilot:

- `ai/evals/datasets/AI_EVAL_SUITE_V1.md:13-18,25-47` defines `rag_grounded_v1` as an ingest → retrieval → rerank → grounded-answer evaluation, with Recall/MRR, citation, abstention, and space-isolation criteria. It explicitly separates retrieval failures from routing/infrastructure failures.
- `ai/evals/rag/acceptance.py:20-61,108-163` is the deterministic answer-level protocol. It expects `answer_outcome`, `abstained`, and `grounding_status` artifacts, then scores outcome accuracy, abstention accuracy, citation precision/recall, and unsupported-citation rate.
- `ai/evals/rag/run_qasper_hybrid_benchmark.py:1-8,113-124,181-218` is retrieval-only and records per-query retrieval metrics for a QASPER dev slice; it intentionally does not measure generation.
- `ai/evals/rag/run_live_smoke.py:109-123` is the live generation smoke shape: answer text, outcome, grounding status, abstention, citations, and whether the expected source was cited. It does not retain the retrieved candidate set or timing/usage in each row.

The local primary contracts expose the following usable fields:

- `ai/src/ai/shared/contracts/knowledge_ports.py:74-129` — each ranked passage has `source_id`, `source_type`, `title`, `content`, `rerank_score`, `retrieval_score`, `chunk_index`, `page`, `url`, and `metadata`; `RetrievalQuery` has space, primary/expanded queries, filters, pool size, `top_k`, `min_score`, and escalation; `RetrievalBatch` has `passages`, `ranked_desc`, and `total_candidates`.
- `ai/src/ai/shared/contracts/citation.py:6-24` — citations can carry source/evidence IDs, source revision/hash/ingestion version, locator, evidence type, extraction quality, title, URL, page, and snippet.
- `ai/src/ai/shared/contracts/output.py:71-153` — the response can carry atomic claims with support status and citation IDs, blocks, citations, validation, quality, provenance/trace ID, uncertainty/follow-up, artifacts, and usage.
- `ai/src/ai/api/kernel/schemas.py:55-57` — HTTP exposes the canonical `ChatResponse(response: AIResponse)` envelope, so the pilot should record the nested response rather than scrape plain text.

## Audit finding

The design is adequate for answer acceptance and basic retrieval benchmarking, but it cannot yet explain a failed end-to-end case as retrieval, grounding, citation-linking, generation, or operational failure. The main missing join is a per-case retrieval trace keyed to the same `trace_id` as the response: the public response has claims/citations/artifacts/usage, while `RetrievalBatch` has ranked passages but no run ID, query latency, cache state, or retrieval-stage timings. The existing live smoke also reduces citation success to expected-source membership, which misses chunk-level recall and claim-to-evidence entailment.

This matches the repository’s source-backed design guidance in `ai/research/ai-production-design-sources.md:7-15,34-47` and `ai/research/output-design-survey.md:13-16,28-36,50-54,157-173,197-215`: preserve addressable evidence and traces, evaluate retrieval separately from groundedness, and test abstention/conflict cases on held-out data.

## Recommended pilot row fields

Add these to the pilot report/trace (without changing the production API for this audit):

```text
case_id, query, dataset, split, seed, protocol_version
space_id, source_scope, expected_source_ids, expected_evidence_ids
trace_id, route, terminal_status, outcome, error_class
retrieval.primary_query, retrieval.expanded_queries, retrieval.filters
retrieval.candidate_pool_size, retrieval.top_k, retrieval.min_score
retrieval.total_candidates, retrieval.returned_passages
retrieval.passages[]: source_id, evidence_id/chunk_index, page, retrieval_score,
  rerank_score, rank, source_revision/content_hash/ingestion_version
retrieval_latency_ms, rerank_latency_ms, generation_latency_ms, total_latency_ms
answer, answer_claims[]: claim_id, support, citation_ids
citations[]: source_id, evidence_id, locator, page, snippet
answer_outcome, grounding_status, abstained, abstention_reason
metrics: retrieval_recall_at_k, mrr, context_precision, context_recall,
  citation_precision, citation_recall, unsupported_claim_rate, faithfulness
usage: input_tokens, output_tokens, total_tokens, model/provider
```

Minimum pilot gate: keep the existing deterministic acceptance metrics, add ranked passage IDs/scores and per-stage latency, and score answer claims against cited evidence. Report answerable and abstention cases separately; do not combine retrieval-only QASPER numbers with end-to-end live numbers into one score.
