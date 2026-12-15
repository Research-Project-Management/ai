# RAG / agent production-paper evidence — 2026-12-14

## Verified engineering evidence

- RAG subsystem gate: ruff, AST boundaries, pyright, and 99 tests pass.
- Unit suite: 503 tests pass.
- Integration suite: 193 tests pass, including the composed RAG acceptance
  execution path.
- The composed acceptance case exercises Qdrant retrieval, the real
  `build_rag_agent_definition` handler, grounding/citation projection, and the
  acceptance scorer.
- Real-provider local smoke evaluation: 9 CC-BY Europe PMC records were
  ingested through the production ingestion pipeline using the configured
  embedding endpoint and model endpoint; 3 queries completed with `complete`
  outcome, `grounded` status, and the expected source cited in all 3 cases.
  The run is recorded in `evals/rag/results/rag-live-smoke-2026-12-14.json`; corpus provenance and
  license filtering are recorded in `evals/rag/corpus/manifest.json`.
- `pip check` and source vulture pass.

## Official benchmark baselines

The raw benchmark releases are kept outside source control under `.tmp` and
the deterministic adapter is in `evals/rag/official_benchmarks.py`.

- SciFact dev, 300 claims over 5,183 abstracts: BM25 title+abstract gives
  Recall@5 0.740, Recall@10 0.803, Recall@20 0.840, MRR 0.630, and nDCG@10
  0.660. This is an offline retriever floor, not a result for the full
  `rag_agent`.
- QASPER dev, 281 papers and 1,005 questions: BM25 paragraph retrieval gives
  evidence Recall@5 0.619, Recall@10 0.799, Recall@20 0.914, MRR 0.416, and
  nDCG@10 0.420 on 894 answerable questions whose text evidence could be
  mapped back to paragraphs. There are 60 unanswerable questions and 51
  answerable annotations whose text evidence did not map cleanly; those are
  reported rather than silently counted as retrieval failures.

These baselines are aligned with the task definitions of the official
[QASPER release](https://huggingface.co/datasets/allenai/qasper), the
[SciFact release](https://github.com/allenai/scifact), and the ranking metrics
used by [BEIR](https://arxiv.org/abs/2104.08663). They establish reproducible
floors and identify ranking headroom, but they are not yet an ablation of the
production hybrid retriever. The next scientifically valid comparison is to
run the same questions through `rag_agent` with fixed corpus snapshots and
compare retrieval-only metrics before changing weights or thresholds.

The production `LexicalHybridReranker` was then evaluated on the same QASPER
candidate pool (BM25 top-100, with the candidate generator held constant):

| Metric | BM25 | production reranker |
|---|---:|---:|
| Evidence Recall@5 | 0.619 | 0.654 |
| Evidence Recall@10 | 0.799 | 0.809 |
| Evidence Recall@20 | 0.914 | 0.922 |
| MRR | 0.416 | 0.436 |
| nDCG@10 | 0.420 | 0.440 |

This is a valid component-level improvement, not yet a claim about the full
Qdrant dense/hybrid candidate generator or answer quality. Reports are stored
in `evals/rag/results/qasper-production-reranker-dev.json` and the matching
BM25 report.

## Production hybrid pilot and stop decision

A real-app pilot was run with 10 QASPER papers and 20 questions using the
configured embedder, Qdrant store, and `RetrievalEngine`. Because QASPER gives
the source paper with each question, the production query was correctly
source-scoped. With the current production output policy, the pilot reached
Recall@5 0.368, Recall@10 0.474, Recall@20 0.684, MRR 0.220, and nDCG@10
0.239. Increasing the evaluator candidate pool from 64 to 128 improved
Recall@20 to 0.737 but reduced Recall@5 to 0.263 and MRR to 0.208, so the
change was rejected. These numbers are diagnostic, not a release claim: the
pilot is small and the configured remote reranker returned HTTP errors, with
the documented lexical fallback activating. A credential-safe endpoint probe
then returned HTTP 200 for the configured Jina reranker, and a rerun completed
without HTTP failures; the earlier errors were transient/payload-dependent and
are now observable by status code without logging secrets.

The expanded 30-paper/60-question production pilot produced Recall@5 0.316,
Recall@10 0.526, Recall@20 0.842, MRR 0.254, and nDCG@10 0.260 on 19
answerable questions with matched paragraph evidence. This confirms the main
gap is early ranking/context selection rather than complete candidate absence.
An exploratory `top_k=50` run reduced early ranking further, so it was rejected.

The accepted change is an adaptive evidence floor in the final context packer:
it retains at least four passages for normal requests and eight when a larger
top-k is explicitly requested, while preserving the absolute/relative score
filters. On the same 30-paper/60-question pilot this moved Recall@5 from
0.316 to 0.333, Recall@10 from 0.526 to 0.544, Recall@20 from 0.842 to
0.860, MRR from 0.254 to 0.260, and nDCG@10 from 0.260 to 0.267. All primary
metrics improved, so this change is retained and covered by regression tests.

## Statistical comparison and ordering correction

The paired evaluator now matches reports by `question_id`, uses 10,000 paired
bootstrap resamples for a 95% confidence interval, and runs a 10,000-sample
paired sign-permutation test. Before the ordering correction, production
hybrid was incorrectly reported below BM25 because the full-context bypass
returned `ranked_desc` in document order. The runtime now keeps two deliberate
views: document order for context assembly and relevance order for ranking,
grounding, and evaluation.

On 57 matched QASPER questions, the corrected production hybrid versus the
matched BM25 baseline is:

| Metric | BM25 | hybrid | delta | 95% CI | permutation p |
|---|---:|---:|---:|---|---:|
| Recall@5 | 0.544 | 0.614 | +0.070 | [-0.035, +0.175] | 0.348 |
| Recall@10 | 0.649 | 0.684 | +0.035 | [-0.053, +0.140] | 0.730 |
| Recall@20 | 0.842 | 0.860 | +0.018 | [-0.070, +0.105] | 1.000 |
| MRR | 0.399 | 0.459 | +0.061 | [-0.016, +0.142] | 0.139 |
| nDCG@10 | 0.370 | 0.408 | +0.038 | [-0.021, +0.100] | 0.227 |

The point estimates favor hybrid, but none of the paired tests reaches 0.05;
the result is promising but not statistically conclusive. Reports are stored
in `evals/rag/results/qasper-bm25-vs-hybrid-ordered-stats.json`.

## Sparse/dense/hybrid ablation

A raw Qdrant ablation held the corpus, source scope, query set, and limit
constant across sparse-only, dense-only, and RRF hybrid retrieval. On 57
matched QASPER questions:

| Mode | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Sparse-only | 0.544 | 0.702 | 0.807 | 0.413 | 0.395 |
| Dense-only | 0.491 | 0.667 | 0.807 | 0.319 | 0.309 |
| Hybrid RRF | 0.579 | 0.702 | 0.877 | 0.414 | 0.384 |

The result supports retaining hybrid retrieval: dense-only is materially
weaker, while hybrid increases high-rank recall over either component. The
production reranker and corrected relevance view then raise MRR to 0.459 and
nDCG@10 to 0.408. The raw ablation is recorded in
`evals/rag/results/qasper-retrieval-ablation-30p-60q.json`.

## Real-provider generation pilot

The timeout-safe real-provider generation slice completed 8/10 queries; two
had provider/timeout failures. On seven completed answerable questions,
answer token-F1 was 0.154 and citation evidence overlap was 0.402. The one
completed unanswerable question was not abstained from. Source-id citation
recall was 1.0, but queries were scoped to the known QASPER paper, so paragraph
evidence overlap is the meaningful citation signal. This pilot is diagnostic,
not a paper-grade answer claim. It identifies provider-resilient generation
evaluation and stronger unanswerable/abstention behavior as the remaining
work items.

A later one-query retry completed successfully with provider error rate 0%,
answer token-F1 0.083, and citation evidence overlap 0.543. The three-query
retry again exceeded the operational SLA without producing a report and was
stopped. This confirms intermittent provider availability rather than a stable
batch-evaluation environment; the one-query result is recorded as a smoke
signal only and does not close the paper-grade generation gate.

The implemented safety correction removes the uncalibrated CRAG score bands
from runtime. Reranker scores no longer decide evidence sufficiency. Complete
lexical coverage may fast-path the deterministic grader; partial or zero
lexical overlap is sent to semantic adjudication. After bounded retries,
ambiguous evidence may produce a partial-answer candidate, while independent
faithfulness and claim-support verification fail closed on invalid verification
or unsupported claims. This keeps paraphrase recall available while preventing
unsupported publication.

Provider failures are now part of the product contract: the answer node turns
API/runtime/timeout failures into an explicit abstention with a
credential-free `generation_error` artifact instead of failing the whole RAG
invocation. This separates provider availability from model abstention in
future reports and is covered by a regression test.

A fresh 10-query real-provider run with semantic grading enabled completed with
zero provider errors: nine answerable and one unanswerable query. It measured
answer token-F1 0.149554, citation evidence overlap 0.251505, source citation
recall 0.555556, answerable abstention 0.444444, and unanswerable abstention
1.0. This is a completed engineering smoke/evidence run, not a statistically
powered scientific accuracy claim; it exposed remaining retrieval/semantic
coverage limits rather than just transport failures.

## Evidence-selection survey and rejected ablation

Recent evidence-selection work treats context construction as a set-selection
problem rather than pure individual passage ranking: [DF-RAG](https://aclanthology.org/2026.findings-eacl.150/)
uses query-adaptive diversity, [SetR](https://aclanthology.org/2025.acl-long.861/)
selects complementary passage sets, and [TACER](https://aclanthology.org/2026.groundlm-1.33/)
routes between compact and broader context using coverage signals. A first
reuse of the existing multi-source coverage selector for single-source QASPER
was tested, but it left Recall unchanged and slightly reduced MRR/nDCG. It was
reverted; the current selector remains evidence-backed adaptive floor only.

The current engineering stop decision is to keep the measured hybrid retrieval
configuration, remove uncalibrated score cutoffs, and run semantic grading plus
faithfulness verification in the operational profile. Further reranker-weight
tuning without a controlled ablation and expanded generation evaluation would
risk overfitting and would not be an evidence-based improvement. The 10-query
generation result above is therefore recorded as a release diagnostic, not as
a paper-grade quality claim.

## Controlled ablation evidence

The offline extended harness ablation contains 24 scenarios and was run with
one deterministic trial per scenario:

| Profile | pass@1 | pass^1 |
|---|---:|---:|
| bare | 0.25 | 0.25 |
| without_blackboard | 0.75 | 0.75 |
| without_provenance | 0.75 | 0.75 |
| without_airgap | 0.79 | 0.79 |
| without_governor | 0.79 | 0.79 |
| without_verifier | 0.79 | 0.79 |
| full | 1.00 | 1.00 |

This supports a claim that the combined harness capabilities improve the
controlled orchestration scenarios. It does **not** estimate scientific RAG
answer accuracy, retrieval recall, citation correctness over a representative
corpus, or real-model generalization.

## Performance and security limitations

The in-process simulated-LLM SSE benchmark is diagnostic, not a staging
capacity result: it exercises the full `/chat` serving path with empty local
service URLs. The harness now disables `tracemalloc` by default because that
instrumentation materially distorts latency and event-loop lag. In a warmed
stateful run after the dependency migration, p95 TTFT was approximately
0.68s/1.03s/2.30s/2.49s at levels 1/2/4/8, with all eight level-8 requests
completing; maximum event-loop lag was approximately 0.36s/0.53s/0.64s/0.79s.
A stateless direct-graph run was approximately 2.45s p95 TTFT and 1.82s loop
lag at level 8. The benchmark now performs an explicit level-1 warm-up and
records p50/p95/p99 TTFT and total time, error rate, loop lag, throughput, and
budget status. A provisional serving budget is machine-enforced for the
stateful path (p95 TTFT <=3s, loop lag <=1s, error rate <=2%): the warmed
in-process run passes, while a cold run fails at level 8. Queue depth, cache
hit rate, cost/token, and a real staging endpoint are still not measured. This
remains staging evidence open, not a production-capacity claim.

The locked deployable environment excludes vulnerable `orjson` and uses the
official `meteorjson[orjson]` compatibility path. Container import checks,
`uv pip check`, and `pip-audit` are clean; the migration is time-bounded and
must be re-evaluated before 2027-05-31. Static SAST is only partially
evidenced locally: Ruff security rules pass and Semgrep is configured in CI,
but the installed Bandit process did not complete even on a single small source
file. See [the security scan record](rag-security-scan-2026-12-14.md).

## Claims allowed in a paper now

The project can honestly claim a bounded, provenance-aware RAG workflow with
deterministic acceptance scoring, a real-provider local smoke result, and a
controlled multi-agent ablation result. It cannot yet claim statistically
reliable scientific QA quality from the nine-document/three-query smoke
fixture; that requires a larger versioned corpus, reviewed labels, and
multi-seed trials. The local engineering path is complete; capacity and
security claims remain bounded by the evidence described above.
