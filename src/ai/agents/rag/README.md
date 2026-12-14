# RAG agent module

`rag/` is one specialist agent. Its external interface is the shared
`AgentDefinition`/`AgentResult` contract; the orchestrator does not import its
workflow nodes or retrieval internals.

## Directory contract

```text
rag/
├── manifest.py              # Stable identity and capability metadata
├── module.py                # Composition root and dependency assembly
├── entrypoint.py            # AgentDefinition adapter
├── cache/                   # Response-cache seam and Redis adapter
├── capabilities/
│   ├── ingestion/           # Fetch, parse, chunk, index, and job execution
│   └── retrieval/           # Search, fusion, reranking, context, and coverage
├── grounding/               # Claims, evidence, support, and citations
└── workflow/
    ├── graph.py             # Workflow compiler
    ├── state.py             # Per-invocation state
    ├── nodes/               # One execution responsibility per node
    └── policies/            # Deterministic grading and verification policy
```

`cache/`, `capabilities/`, `grounding/`, and `workflow/` are implementation
packages. Only `entrypoint.py`, `module.py`, and the shared agent contracts are
cross-module seams. `__pycache__`, benchmark outputs, and local service data
are runtime artifacts and do not belong in this source tree.

## Current responsibility map

| Package | Responsibility |
|---|---|
| `manifest.py` | Stable name, description, and capability metadata |
| `module.py` | Composition root for RAG dependencies |
| `entrypoint.py` | External handler adapter from root state to the RAG graph |
| `workflow/graph.py` | Compile the RAG graph only |
| `workflow/state.py` | State private to one RAG invocation |
| `workflow/nodes/` | One workflow node per execution responsibility |
| `grounding/` | Scientific claim, evidence, support, and citation projection models |
| `capabilities/retrieval/` | Retrieval capability and evidence preparation |
| `capabilities/ingestion/` | Document ingestion and indexing capability |
| shared contracts | Cross-agent task/result interface |

The RAG execution spine is `prepare → retrieve → grade → answer → verify_answer
→ extract_claims → link_evidence → assess_support → build_citations`.

## Invocation boundary

```text
orchestrator
    → AgentDefinition.handler
        → RAG entrypoint
            → RAG workflow graph
            → capabilities/ingestion and capabilities/retrieval
            → AgentResult
```

The RAG workflow may retry retrieval or abstain, but it does not route to a
sibling agent. Web escalation is reported as result metadata for the
orchestrator to decide.

## Grounding status

The agent keeps three related concepts separate:

| Concept | Meaning |
|---|---|
| `claim` | A discrete statement extracted from the answer |
| `evidence` | A located passage, table, figure, or equation from a versioned source |
| `citation` | The shared transport projection of evidence for the caller/UI |

`AgentResult.artifacts.grounding_status` is authoritative for claim-level
support:

| Status | Meaning |
|---|---|
| `grounded` | Every extracted claim has supported or partial support links |
| `partial` | Some claims have support and some do not |
| `unsupported` | No extracted claim has usable support |
| `not_assessed` | Claim-level assessment was unavailable or incomplete; no citation is emitted |

The workflow emits citations only for evidence linked to a claim whose support
verdict is `supported` or `partial`. If claim assessment is incomplete, the
workflow emits no citations and reports `not_assessed`; a retrieved source is
never promoted to a citation merely because it was available.

## Citation ownership

There are two separate citation businesses in Flux:

| Owner | Responsibility |
|---|---|
| `rag/grounding/` | Evidence provenance and claim support for one RAG answer |
| `ai/shared/contracts/citation.py` | Transport shape crossing specialist/orchestrator/API boundaries |
| Backend `pages/citations` module | Persisted BibTeX/DOI bibliography entries and Library synchronization |
| Frontend AI source rendering | Displaying citation/source cards; it does not determine support |

The RAG agent does not persist bibliography records, and the bibliography
module does not decide whether a generated claim is supported by retrieved
evidence.

## Refactoring rule

Keep `entrypoint.py` and `workflow/graph.py` separate: the former is the
external seam and the latter is the graph compiler. Each node remains in
`workflow/nodes/` with one responsibility and its policy dependencies remain
under `workflow/policies/`; do not reintroduce a monolithic legacy node module.

## Local release gate

The RAG module is considered locally release-ready only when all of these pass:

```text
python scripts/verify.py subsystem rag
pytest tests/unit -q
pytest tests/integration -q
ruff check src tests
python scripts/gates/run_gates.py --strict-stale
uv pip check
pip-audit --local
```

Capacity evidence is produced separately by
`evals/bench/sse_load_bench.py`. It is a local, reproducible serving-path
measurement; it must not be confused with a production deployment check.
