"""Run real-provider answer/citation evaluation on a bounded QASPER slice."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from evals.rag.run_qasper_hybrid_benchmark import (
    DEFAULT_QASPER,
    SPACE_ID,
    _load_slice,
)
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ai.main import create_app
from ai.shared.config.settings import load_settings
from ai.shared.contracts.knowledge import KnowledgeChunkInput, KnowledgeDocumentInput

DEFAULT_OUTPUT = Path("evals/rag/results/qasper-generation-eval-20q.json")
TOKEN_RE = re.compile(r"\w+")


def _tokens(text: str) -> set[str]:
    return {token for token in TOKEN_RE.findall(text.lower()) if len(token) > 1}


def _gold_answers(question: dict[str, Any]) -> tuple[bool, list[str], list[str]]:
    answers = [
        item.get("answer", {})
        for item in question.get("answers", [])
        if not item.get("answer", {}).get("unanswerable", False)
    ]
    if not answers:
        return False, [], []
    answer_texts: list[str] = []
    evidence_texts: list[str] = []
    for answer in answers:
        free_form = str(answer.get("free_form_answer") or "").strip()
        extractive = str(answer.get("extractive_spans") or "").strip()
        if free_form:
            answer_texts.append(free_form)
        if extractive:
            answer_texts.append(extractive)
        evidence = answer.get("evidence", "")
        values = evidence if isinstance(evidence, list) else [evidence]
        evidence_texts.extend(str(value) for value in values if value)
    return True, answer_texts, evidence_texts


def _max_token_f1(predicted: str, references: list[str]) -> float:
    pred_tokens = _tokens(predicted)
    if not pred_tokens or not references:
        return 0.0
    best = 0.0
    for reference in references:
        ref_tokens = _tokens(reference)
        overlap = len(pred_tokens & ref_tokens)
        precision = overlap / max(1, len(pred_tokens))
        recall = overlap / max(1, len(ref_tokens))
        best = max(best, 2 * precision * recall / max(1e-12, precision + recall))
    return round(best, 6)


def _evidence_overlap(
    citations: list[dict[str, Any]],
    evidence: list[str],
    *,
    paragraphs: list[str] | None = None,
) -> float:
    gold = set().union(*(_tokens(item) for item in evidence)) if evidence else set()
    if not gold or not citations:
        return 0.0
    cited_texts: list[str] = []
    for item in citations:
        locator = str(item.get("locator", ""))
        match = re.fullmatch(r"chunk:(\d+)", locator)
        if match and paragraphs is not None:
            index = int(match.group(1))
            if 0 <= index < len(paragraphs):
                cited_texts.append(str(paragraphs[index]))
                continue
        cited_texts.append(str(item.get("snippet", "")))
    cited = set().union(*(_tokens(item) for item in cited_texts))
    return round(len(gold & cited) / len(gold), 6)


def _write_checkpoint(output: Path, report: dict[str, Any]) -> None:
    """Persist progress so a slow provider cannot erase completed observations."""
    checkpoint = {
        **report,
        "status": "RUNNING",
        "completed_rows": len(report.get("per_query", [])),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


async def _invoke_with_retries(
    invoke: Callable[[], Awaitable[Any]],
    *,
    attempts: int,
    timeout_seconds: float,
    retry_backoff_seconds: float,
) -> tuple[Any | None, list[str]]:
    errors: list[str] = []
    for attempt in range(1, max(1, attempts) + 1):
        try:
            return await asyncio.wait_for(invoke(), timeout=timeout_seconds), errors
        except Exception as exc:  # noqa: BLE001 - evaluation records provider/runtime failures.
            errors.append(type(exc).__name__)
            if attempt < max(1, attempts):
                await asyncio.sleep(retry_backoff_seconds * (2 ** (attempt - 1)))
    return None, errors


async def run(
    *,
    path: Path,
    output: Path,
    max_papers: int,
    max_questions: int,
    question_id: str | None,
    query_attempts: int,
    query_timeout: float,
    retry_backoff: float,
) -> None:
    papers, questions = _load_slice(path, max_papers=max_papers, max_questions=max_questions)
    if question_id:
        questions = [item for item in questions if str(item["question"].get("question_id")) == question_id]
        paper_ids = {item["paper_id"] for item in questions}
        papers = [paper for paper in papers if paper["paper_id"] in paper_ids]
    if not papers or not questions:
        raise RuntimeError("QASPER slice is empty after question-id filtering")
    run_space_id = f"{SPACE_ID}:{output.stem}:{uuid.uuid4().hex[:12]}"
    report: dict[str, Any] = {
        "dataset": "qasper",
        "method": "real_provider_rag_agent",
        "papers": len(papers),
        "queries": len(questions),
        "space_id": run_space_id,
        "per_query": [],
    }
    _write_checkpoint(output, report)
    app = create_app(settings=load_settings())
    async with app.router.lifespan_context(app):
        container = app.state.container
        try:
            for item in papers:
                paper = item["paper"]
                chunks = tuple(
                    KnowledgeChunkInput(
                        chunk_index=index,
                        content=paragraph,
                        metadata={"section": paragraph.split(": ", 1)[0]},
                    )
                    for index, paragraph in enumerate(item["paragraphs"])
                )
                await container.knowledge_store.upsert(
                    KnowledgeDocumentInput(
                        space_id=run_space_id,
                        source_type="paper",
                        source_id=item["paper_id"],
                        title=str(paper.get("title", "")),
                        chunks=chunks,
                        metadata={"benchmark": "qasper", "split": "dev"},
                    )
                )

            agent = container.agent_registry.get("rag_agent")
            if agent is None:
                raise RuntimeError("rag_agent is not registered")
            for item in questions:
                question = item["question"]
                answerable, answer_refs, evidence_refs = _gold_answers(question)
                request = {
                    "messages": [HumanMessage(content=str(question.get("question", "")))],
                        "context": {"space_id": run_space_id},
                }
                request_config = RunnableConfig(
                    configurable={
                                "space_id": run_space_id,
                        "document_ids": [item["paper_id"]],
                    }
                )
                raw, errors = await _invoke_with_retries(
                    lambda request=request, request_config=request_config: agent.handler(
                        request, request_config
                    ),
                    attempts=query_attempts,
                    timeout_seconds=query_timeout,
                    retry_backoff_seconds=retry_backoff,
                )
                if raw is None:
                    report["per_query"].append(
                        {
                            "paper_id": item["paper_id"],
                            "question_id": question.get("question_id"),
                            "question": question.get("question", ""),
                            "answerable": answerable,
                            "error": errors[-1] if errors else "UnknownError",
                            "attempts": len(errors),
                            "errors": errors,
                        }
                    )
                    _write_checkpoint(output, report)
                    continue
                citations = [citation.model_dump(mode="json") for citation in raw.citations]
                report["per_query"].append(
                    {
                        "paper_id": item["paper_id"],
                        "question_id": question.get("question_id"),
                        "question": question.get("question", ""),
                        "answerable": answerable,
                        "answer": raw.content,
                        "answer_f1": _max_token_f1(raw.content, answer_refs)
                        if answerable
                        else None,
                        "abstained": bool(raw.artifacts.get("abstained", False)),
                        "grounding_status": raw.artifacts.get("grounding_status"),
                        "answer_outcome": raw.artifacts.get("answer_outcome"),
                        "expected_source_cited": any(
                            citation.get("source_id") == item["paper_id"] for citation in citations
                        ),
                        "citation_evidence_overlap": _evidence_overlap(
                            citations,
                            evidence_refs,
                            paragraphs=item["paragraphs"],
                        ),
                        "citations": citations,
                        "attempts": 1 + len(errors),
                        "citation_markers_requested": int(
                            raw.artifacts.get("citation_markers_requested", 0)
                        ),
                        "citation_markers_emitted": int(
                            raw.artifacts.get("citation_markers_emitted", len(citations))
                        ),
                        "citation_markers_removed": int(
                            raw.artifacts.get("citation_markers_removed", 0)
                        ),
                    }
                )
                _write_checkpoint(output, report)
        finally:
            await container.knowledge_store.delete_space(space_id=run_space_id)

    answerable = [row for row in report["per_query"] if row["answerable"] and "answer_f1" in row]
    unanswerable = [
        row for row in report["per_query"] if not row["answerable"] and "answer_f1" in row
    ]
    report["metrics"] = {
        "completed_queries": len(answerable) + len(unanswerable),
        "provider_error_rate": round(
            sum("error" in row for row in report["per_query"]) / max(1, len(report["per_query"])), 6
        ),
        "answerable_queries": len(answerable),
        "unanswerable_queries": len(unanswerable),
        "answer_token_f1": round(
            sum(row["answer_f1"] for row in answerable) / max(1, len(answerable)), 6
        ),
        "expected_source_citation_recall": round(
            sum(bool(row["expected_source_cited"]) for row in answerable) / max(1, len(answerable)),
            6,
        ),
        "citation_evidence_overlap": round(
            sum(row["citation_evidence_overlap"] for row in answerable) / max(1, len(answerable)), 6
        ),
        "answerable_abstention_rate": round(
            sum(bool(row["abstained"]) for row in answerable) / max(1, len(answerable)), 6
        ),
        "unanswerable_abstention_rate": round(
            sum(bool(row["abstained"]) for row in unanswerable) / max(1, len(unanswerable)), 6
        ),
        "evaluation_note": "Source citation recall is scoped to the known QASPER paper; paragraph evidence overlap is the meaningful citation signal.",
        "evaluation_config": {
            "query_attempts": query_attempts,
            "query_timeout_seconds": query_timeout,
            "retry_backoff_seconds": retry_backoff,
        },
    }
    report["status"] = "COMPLETE"
    report["completed_rows"] = len(report["per_query"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), **report["metrics"]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate real-provider RAG answers and citations on QASPER"
    )
    parser.add_argument("--qasper", type=Path, default=DEFAULT_QASPER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-papers", type=int, default=10)
    parser.add_argument("--max-questions", type=int, default=20)
    parser.add_argument("--question-id", type=str, default=None)
    parser.add_argument("--query-attempts", type=int, default=2)
    parser.add_argument("--query-timeout", type=float, default=180.0)
    parser.add_argument("--retry-backoff", type=float, default=2.0)
    args = parser.parse_args()
    asyncio.run(
        run(
            path=args.qasper,
            output=args.output,
            max_papers=max(1, args.max_papers),
            max_questions=max(1, args.max_questions),
            question_id=args.question_id,
            query_attempts=max(1, args.query_attempts),
            query_timeout=max(1.0, args.query_timeout),
            retry_backoff=max(0.0, args.retry_backoff),
        )
    )


if __name__ == "__main__":
    main()
