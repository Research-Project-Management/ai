"""Run a small real-provider RAG smoke evaluation against the local stack.

The script reads provider credentials through the normal settings loader, indexes
the CC-BY Europe PMC abstract corpus into the configured local Qdrant, and calls
the registered ``rag_agent`` handler. Queries run against the complete indexed
corpus; the expected source is used only for scoring, not as a retrieval filter.
Secrets are never written to the report.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ai.main import create_app
from ai.shared.config.settings import load_settings
from ai.shared.contracts.knowledge_ports import IngestDocumentRequest

CORPUS_METADATA = Path(__file__).parent / "corpus" / "europmc_rag_oa_sample_2026-12-14.json"
DEFAULT_OUTPUT = Path("evals/rag/results/rag-live-smoke-2026-12-14.json")
SPACE_ID = "rag-live-smoke-2026-12-14"
_PROVIDER_BLOCK_MARKERS = (
    "window_quota_exceeded",
    "rate_limit_exceeded",
    "quota_exceeded",
    "upstream_quota_exceeded",
    "insufficient balance",
    "model_temporarily_unavailable",
)
def _run_async(coro: Any) -> Any:
    """Run the smoke coroutine with psycopg-compatible I/O on Windows."""
    if sys.platform == "win32":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            return runner.run(coro)
    return asyncio.run(coro)


def _is_provider_blocked(error: Exception) -> bool:
    """Identify provider availability failures that must not be scored as RAG failures."""
    message = str(error).lower()
    return any(marker in message for marker in _PROVIDER_BLOCK_MARKERS)


def _load_documents() -> list[dict[str, Any]]:
    raw = json.loads(CORPUS_METADATA.read_text(encoding="utf-8"))
    rows = raw.get("resultList", {}).get("result", [])
    return [row for row in rows if row.get("license") == "cc by" and row.get("abstractText")]


def _queries(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {row["pmcid"]: row for row in documents}
    cases = [
        {
            "query_id": "live-single-paper-task",
            "question": "What task does the study titled "
            f"'{documents[0]['title']}' address? Answer only from the indexed evidence.",
            "expected_source_id": documents[0]["pmcid"],
        },
        {
            "query_id": "live-comparison-methods",
            "question": "Which three approaches are compared in the study titled "
            "'Graph-Enhanced Retrieval-Augmented Generation for Postoperative Patient "
            "Question Answering'? Answer only from the indexed evidence.",
            "expected_source_id": "PMC13701952",
        },
        {
            "query_id": "live-benchmark-focus",
            "question": "What robustness problem does the study titled "
            "'Benchmarking retrieval augmented generation LLMs for Arabic noise robustness' "
            "investigate? Answer only from the indexed evidence.",
            "expected_source_id": "PMC13526670",
        },
    ]
    missing = [
        case["expected_source_id"] for case in cases if case["expected_source_id"] not in by_id
    ]
    if missing:
        raise RuntimeError(f"Smoke query sources are missing from the corpus: {missing}")
    return cases


async def run(output: Path) -> None:
    documents = _load_documents()
    if not documents:
        raise RuntimeError("The corpus contains no CC-BY documents with abstracts")

    app = create_app(settings=load_settings())
    report: dict[str, Any] = {
        "space_id": SPACE_ID,
        "corpus_documents": len(documents),
        "queries": [],
        "status": "completed",
    }
    async with app.router.lifespan_context(app):
        container = app.state.container
        for row in documents:
            await container.ingestion_pipeline.ingest(
                IngestDocumentRequest(
                    space_id=SPACE_ID,
                    source_type="paper",
                    source_id=row["pmcid"],
                    title=row["title"],
                    content=row["abstractText"],
                    url=f"https://europepmc.org/articles/{row['pmcid']}",
                    metadata={
                        "doi": row.get("doi", ""),
                        "license": row.get("license", ""),
                        "source_revision": row.get("dateOfRevision", ""),
                    },
                )
            )

        agent = container.agent_registry.get("rag_agent")
        if agent is None:
            raise RuntimeError("rag_agent is not registered in the local application")
        for case in _queries(documents):
            try:
                raw = await agent.handler(
                    {
                        "messages": [HumanMessage(content=case["question"])],
                        "context": {"space_id": SPACE_ID},
                    },
                    RunnableConfig(configurable={"space_id": SPACE_ID}),
                )
            except Exception as exc:
                if not _is_provider_blocked(exc):
                    raise
                report["status"] = "environment_blocked"
                report["environment_blocked"] = {
                    "query_id": case["query_id"],
                    "reason": "upstream provider quota or availability",
                    "error_type": type(exc).__name__,
                }
                break
            citations = [citation.model_dump(mode="json") for citation in raw.citations]
            report["queries"].append(
                {
                    "query_id": case["query_id"],
                    "expected_source_id": case["expected_source_id"],
                    "answer": raw.content,
                    "answer_outcome": raw.artifacts.get("answer_outcome"),
                    "grounding_status": raw.artifacts.get("grounding_status"),
                    "abstained": raw.artifacts.get("abstained", False),
                    "citations": citations,
                    "expected_source_cited": any(
                        citation.get("source_id") == case["expected_source_id"]
                        for citation in citations
                    ),
                }
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "queries": len(report["queries"])}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-provider local RAG smoke evaluation")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    _run_async(run(args.output))


if __name__ == "__main__":
    main()
