# RAG structure survey and Flux correction

Date: 2026-12-12. Design review only; no application code changed.

## Survey conclusion

The surveyed systems separate three concerns rather than creating a folder for every concept:

- LangGraph models workflows as state, nodes and edges. Deterministic parsing and retrieval do not need to become graph nodes unless that boundary is useful. [Graph API](https://langchain-ai.github.io/langgraph/concepts/multi_agent/)
- LlamaIndex separates ingestion/nodes, retrieval, query engines and response synthesis. Its citation query engine keeps source nodes with the response. [Querying](https://github.com/run-llama/llama_index/blob/main/docs/src/content/docs/framework/understanding/rag/querying/index.mdx), [citation query engine](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/query_engine/citation_query_engine.py)
- Haystack separates indexing pipelines from query pipelines, with components connected through declared inputs/outputs. Its Document Store is persistence used by components, not a pipeline node. [Pipelines](https://docs.haystack.deepset.ai/docs/creating-pipelines), [Document Store](https://docs.haystack.deepset.ai/docs/document-store)
- Microsoft GraphRAG separates indexing transformations from query-time operations. This supports an indexing/query split; it does not justify adding GraphRAG to Flux. [Indexing architecture](https://microsoft.github.io/graphrag//index/architecture/)

## Critical comparison with Flux

Flux already contains these boundaries:

```text
Library/backend source and extraction
        ↓
RAG ingestion/indexing
        ↓
RAG retrieval
        ↓
RAG LangGraph workflow
        ↓
shared AgentResult/citation output
        ↓
orchestrator and webapp presentation
```

The current `capabilities/` directory is not inherently wrong. It contains the two reusable RAG capabilities visible in code: ingestion and retrieval. The actual problems are that ingestion mixes parsing, indexing and job/runtime concerns, while retrieval mixes ranking with hot cache, structure reading and temporal filtering.

The larger problem is source identity: frontend carries `itemId`, `fileId`, `ragDocId` and source type; backend resolves Library item/attachment/file and access; AI receives `source_id`; Qdrant stores `source_id`. A folder tree cannot solve that. It needs one explicit source mapping contract.

Frontend reader context is page/context hydration, not RAG retrieval. Backend Library extraction/search remains Library-owned. Neither should be moved into `ai/agents/rag`.

## Retracted previous proposal

The previous proposal added `contracts/`, `adapters/`, `evidence/`, `artifacts.py`, `quality.py` and `locators.py` before concrete implementations existed. That was over-design and would make the code more scattered. Do not create a folder for every future record such as Evidence or Claim.

`Evidence`, `Claim` and `Coverage` should first be typed records at the RAG workflow/result boundary. A separate package is justified only when multiple concrete operations and tests exist around that boundary.

## Minimal target structure

This is the target after normalization, not an instruction to move files immediately:

```text
src/ai/agents/rag/
├── manifest.py
├── module.py                 # composition root
├── entrypoint.py             # AgentDefinition boundary
├── cache/                    # RAG cache only
│   ├── port.py
│   ├── service.py
│   └── redis.py
├── indexing/                 # document/file → searchable index
│   ├── contracts.py
│   ├── parsers.py
│   ├── chunker.py
│   ├── pipeline.py
│   ├── file_fetcher.py
│   ├── lazy_indexer.py
│   ├── digest.py
│   ├── job_store.py
│   ├── job_runner.py
│   └── queue.py
├── retrieval/                # query → ranked passages/context
│   ├── contracts.py
│   ├── engine.py
│   ├── reranker.py
│   ├── fusion.py
│   ├── coverage_matrix.py
│   ├── window_expansion.py
│   ├── structure_reader.py
│   ├── temporal.py
│   ├── hot_cache.py
│   └── reader_context.py
└── workflow/                 # LangGraph control flow only
    ├── graph.py
    ├── state.py
    ├── contracts.py
    ├── prompts.py
    ├── nodes/
    │   ├── prepare.py
    │   ├── retrieve.py
    │   ├── grade.py
    │   ├── answer.py
    │   └── verify.py
    └── policies/
        ├── complexity.py
        ├── confidence.py
        ├── coverage.py
        ├── grading.py
        └── verification.py
```

The first normalization is deliberately small:

```text
capabilities/ingestion → indexing
capabilities/retrieval → retrieval
workflow                → stays workflow
cache                   → stays cache
```

No new `evidence/`, `adapters/`, `claims/`, `locator/` or `agent_runtime/` package is created at this stage.

## Contract placement

- `shared.contracts.sources`: transport-level attached-source and source identity mapping used by backend, API, frontend and RAG.
- `shared.contracts.citations`: transport/display citation reference used by agents and orchestrator.
- `shared.contracts.knowledge*`: knowledge-store ports and index records.
- `rag/indexing/contracts.py`: parsed document, chunk and index preparation records.
- `rag/retrieval/contracts.py`: retrieval query, ranked passage and retrieval batch records.
- `rag/workflow/contracts.py`: RAG config, grading/verification and workflow-local records.

Only after claim-to-evidence operations exist should a RAG-specific evidence contract be split into a new package. Its location should follow actual dependency direction.

## Decisions

1. Keep RAG as one specialist and one graph.
2. Keep indexing, retrieval and workflow as the three visible RAG groups.
3. Keep cache as RAG infrastructure, not a workflow node.
4. Keep Library extraction/search and frontend reader context outside the RAG agent.
5. Do not add an internal agent runtime.
6. Normalize names only after an import/dependency map and migration diff are prepared.

This smaller structure follows the surveyed indexing/query/workflow split and the ownership already present in Flux. It does not claim that current extraction or claim verification already meets the planned scientific evidence requirements.
