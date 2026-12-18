# Community dataset experiment — 2026-12-18

## Scope

Offline retrieval baselines, a structural tool-use dataset check, and a
black-box local `ai-service` smoke case.
No production data or provider credentials are included in this report.

## Results

| Run | Input | Result | Interpretation |
|---|---|---:|---|
| BEIR/SciFact | 25 test queries, 5,183 documents, BM25 title+text | recall@5 **0.800**, recall@10 **0.920**, recall@20 **0.920**, MRR **0.756** | Retrieval baseline is functional on this sample; reranker and full test split are still unmeasured |
| BEIR/NFCorpus | 50 dev queries, 3,633 documents, BM25 title+text | recall@5 **0.580**, recall@10 **0.660**, recall@20 **0.700**, MRR **0.505**, nDCG@10 **0.314** | Biomedical retrieval is materially harder than SciFact for this baseline; reranking/adaptive retrieval remains unmeasured |
| QASPER dev | first 100 questions, BM25 paragraph retrieval | evidence recall@5 **0.565**, @10 **0.761**, @20 **0.891**, MRR **0.348**, nDCG@10 **0.346** | Evidence retrieval works but has substantial headroom, especially ranking the first supporting paragraph |
| API-Bank structural smoke | 264 JSONL files, 2,582 dialogue records, 101 API rows | **PASS** (0 invalid JSONL) | Dataset is locally usable; an adapter is still required before end-to-end agent scoring |
| Local live matrix after routing/key binding rebuild | `ai_service_live_v1`, 4 cases, 120 s timeout | **3/4 PASS (75%)**; direct cases 2/2, RAG cases 1/2 | Role-key binding and direct routing work; one RAG request still hangs at the client timeout and must be isolated at retrieval/agent level |

## Earlier live failure evidence

The readiness endpoint remained healthy. API logs showed:

- the expected direct question invoked `rag_agent` and web-search work;
- the first Qdrant `points/query` call timed out inside `retrieve`;
- the specialist failed with `httpx.ReadTimeout` wrapped by Qdrant;
- subsequent Qdrant queries returned HTTP 200.

That earlier failure was a routing/configuration defect. It was corrected by
making simple explanatory inputs hard-direct and binding the three LLM roles to
their explicit keys. The corrected case passed once after rebuilding the API
container; the full live matrix still needs repeated cold/warm runs.

The current live evidence is:

1. `direct_001`: pass, route `direct`, 15.1 s;
2. `direct_002`: pass, route `direct`, 12.4 s;
3. `rag_001`: timeout at 120 s, no HTTP response;
4. `rag_002`: pass, but correctly short-circuits to `direct` because its input lacks a concrete document-backed question.

The next correction is therefore limited to the `rag_001` path: capture the
retrieval/tool trace, enforce an internal per-stage deadline below the client
deadline, and return a bounded insufficient-evidence result instead of holding
the request for 120 seconds.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m evals.rag.official_benchmarks `
  --dataset qasper `
  --qasper evals/external/community/qasper/qasper-dev-v0.3.json `
  --limit 100 `
  --output .cache/community_qasper_bm25_100.json

.\.venv\Scripts\python.exe scripts/run_ai_service_dataset.py `
  --dataset evals/datasets/fixtures/ai_service_live_v1.jsonl `
  --url http://127.0.0.1:18420 `
  --env .env --limit 1 --timeout-seconds 120
```
