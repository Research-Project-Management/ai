# Community dataset experiment — 2026-12-18
Historical result only. The external snapshots used below have been removed from the repository, so these scores are not reproducible from the current checkout and are not an official baseline.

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
| Local live matrix after bounded retrieval/deadline policy | `ai_service_live_v1`, 4 cases, 45 s client timeout | **4/4 PASS (100%)**; direct 2/2, RAG 2/2 | Direct routing, role-key binding, RAG deadline, and evidence-aware abstention all behave within the contract; RAG cases complete at about 30 s when evidence is unavailable |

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

The final live evidence is:

1. `direct_001`: pass, route `direct`, 9.5 s;
2. `direct_002`: pass, route `direct`, 19.3 s;
3. `rag_001`: pass, bounded at 30.0 s with the concise insufficient-evidence response;
4. `rag_002`: pass, bounded at 30.0 s under the same evidence-safe contract.

The closed-loop correction is now in place: retrieval has a bounded per-query
timeout and no request-time retry, embedding retries are disabled for the read
path, the RAG graph has a deadline, and the specialist retry policy treats a
deadline as terminal. The live comparator accepts abstention when the fixture
explicitly requires abstaining on unsupported evidence.

## Reproduction

Only the checked-in synthetic live fixture remains runnable. QASPER, SciFact, NFCorpus, and API-Bank depended on snapshots that are no longer retained.

```powershell
.\.venv\Scripts\python.exe scripts/run_ai_service_dataset.py `
  --dataset evals/datasets/fixtures/ai_service_live_v1.jsonl `
  --url http://127.0.0.1:18420 `
  --env .env --limit 1 --timeout-seconds 120
```
