"""Offline evaluation adapters for official scientific RAG benchmarks.

The raw datasets are intentionally kept outside source control. This module
loads local SciFact and QASPER releases, runs deterministic BM25 baselines,
and reports retrieval metrics without an LLM judge.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai.agents.rag.capabilities.retrieval.reranker import LexicalHybridReranker
from ai.shared.contracts.knowledge import KnowledgeHit

TOKEN_RE = re.compile(r"\w+")
DEFAULT_ROOT = Path(".tmp/rag-benchmarks/data")
DEFAULT_OUTPUT = Path("evals/rag/results/scifact-bm25-dev.json")
DEFAULT_QASPER = Path(".tmp/rag-benchmarks/qasper-dev-v0.3.json")
DEFAULT_QASPER_OUTPUT = Path("evals/rag/results/qasper-bm25-dev.json")


def _tokens(text: str) -> list[str]:
    return [token for token in TOKEN_RE.findall(text.lower()) if len(token) > 1]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@dataclass(frozen=True)
class _Bm25Index:
    docs: tuple[tuple[int, Counter[str], int], ...]
    document_frequency: Counter[str]
    avg_length: float

    @classmethod
    def build(cls, docs: list[tuple[int, str]]) -> _Bm25Index:
        tokenized = [(doc_id, Counter(_tokens(text))) for doc_id, text in docs]
        frequencies = Counter(term for _, counts in tokenized for term in counts)
        avg_length = sum(sum(counts.values()) for _, counts in tokenized) / max(1, len(tokenized))
        return cls(
            docs=tuple((doc_id, counts, sum(counts.values())) for doc_id, counts in tokenized),
            document_frequency=frequencies,
            avg_length=avg_length,
        )

    def rank(self, query: str) -> list[tuple[int, float]]:
        query_terms = set(_tokens(query))
        if not query_terms:
            return [(doc_id, 0.0) for doc_id, _, _ in self.docs]
        total_docs = len(self.docs)
        avg_length = max(1.0, self.avg_length)
        document_frequency = self.document_frequency
        scored: list[tuple[int, float]] = []
        for doc_id, counts, raw_length in self.docs:
            length = max(1, raw_length)
            score = 0.0
            for term in query_terms:
                frequency = counts.get(term, 0)
                if frequency == 0:
                    continue
                df = document_frequency.get(term, 0)
                idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
                denominator = frequency + 1.2 * (1.0 - 0.75 + 0.75 * length / max(1.0, avg_length))
                score += idf * (frequency * 2.2 / denominator)
            scored.append((doc_id, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored


def _ndcg_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = sum(
        1.0 / math.log2(index + 2) for index, doc_id in enumerate(ranked[:k]) if doc_id in relevant
    )
    ideal = sum(1.0 / math.log2(index + 2) for index in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def run_scifact(*, root: Path, limit: int | None = None) -> dict[str, Any]:
    corpus_rows = _load_jsonl(root / "corpus.jsonl")
    claims = _load_jsonl(root / "claims_dev.jsonl")
    if limit is not None:
        claims = claims[: max(1, limit)]
    docs = [
        (int(row["doc_id"]), " ".join([str(row.get("title", "")), *row.get("abstract", [])]))
        for row in corpus_rows
    ]
    index = _Bm25Index.build(docs)
    per_query: list[dict[str, Any]] = []
    for claim in claims:
        relevant = {int(doc_id) for doc_id in claim.get("cited_doc_ids", [])}
        ranked = index.rank(str(claim["claim"]))
        ranked_ids = [doc_id for doc_id, _ in ranked]
        first_rank = next(
            (index + 1 for index, doc_id in enumerate(ranked_ids) if doc_id in relevant), None
        )
        per_query.append(
            {
                "claim_id": claim["id"],
                "relevant_doc_ids": sorted(relevant),
                "evidence_labels": sorted(
                    {
                        str(item.get("label"))
                        for evidence in claim.get("evidence", {}).values()
                        for item in evidence
                        if item.get("label")
                    }
                ),
                "ranked_doc_ids": ranked_ids[:20],
                "recall_at_5": int(bool(relevant & set(ranked_ids[:5]))),
                "recall_at_10": int(bool(relevant & set(ranked_ids[:10]))),
                "recall_at_20": int(bool(relevant & set(ranked_ids[:20]))),
                "reciprocal_rank": round(1.0 / first_rank, 6) if first_rank else 0.0,
                "ndcg_at_10": round(_ndcg_at_k(ranked_ids, relevant, 10), 6),
            }
        )

    total = len(per_query)
    with_evidence = [item for item in per_query if item["evidence_labels"]]

    def mean(key: str, rows: list[dict[str, Any]] = per_query) -> float:
        return round(sum(float(row[key]) for row in rows) / max(1, len(rows)), 6)

    return {
        "dataset": "scifact",
        "split": "dev",
        "corpus_documents": len(docs),
        "queries": total,
        "queries_with_evidence_labels": len(with_evidence),
        "baseline": "bm25_title_abstract_k1.2_b0.75",
        "metrics": {
            "recall_at_5": mean("recall_at_5"),
            "recall_at_10": mean("recall_at_10"),
            "recall_at_20": mean("recall_at_20"),
            "mrr": mean("reciprocal_rank"),
            "ndcg_at_10": mean("ndcg_at_10"),
            "recall_at_10_with_evidence_labels": mean("recall_at_10", with_evidence),
        },
        "per_query": per_query,
    }


def _normalise(text: str) -> str:
    return " ".join(str(text).lower().split())


def _qasper_paragraphs(paper: dict[str, Any]) -> list[str]:
    paragraphs: list[str] = []
    for section in paper.get("full_text", []):
        section_name = str(section.get("section_name", ""))
        for paragraph in section.get("paragraphs", []):
            text = str(paragraph).strip()
            if text:
                paragraphs.append(f"{section_name}: {text}")
    return paragraphs


def _match_qasper_evidence(evidence: str, paragraphs: list[str]) -> set[int]:
    """Map an annotated evidence string to paragraph ids conservatively.

    QASPER stores evidence as text rather than paragraph ids. Exact and
    containment matches are preferred; token overlap is only used as a
    fallback for annotations spanning or lightly normalising paragraphs.
    """
    target = _normalise(evidence)
    if not target:
        return set()
    target_tokens = set(_tokens(target))
    matches: set[int] = set()
    for index, paragraph in enumerate(paragraphs):
        candidate = _normalise(paragraph)
        if target in candidate or candidate in target and len(candidate) >= 80:
            matches.add(index)
            continue
        candidate_tokens = set(_tokens(candidate))
        overlap = len(target_tokens & candidate_tokens) / max(1, len(target_tokens))
        if overlap >= 0.72 and len(target_tokens) >= 12:
            matches.add(index)
    return matches


async def _rank_qasper(
    question: str,
    paragraphs: list[str],
    *,
    method: str,
) -> list[int]:
    index = _Bm25Index.build(list(enumerate(paragraphs)))
    lexical_ranked = index.rank(question)
    if method == "bm25":
        return [doc_id for doc_id, _ in lexical_ranked]
    if method != "production_reranker":
        raise ValueError(f"Unsupported QASPER method: {method}")
    candidates = [
        KnowledgeHit(
            source_id="qasper",
            source_type="paper",
            title="",
            content=paragraphs[doc_id],
            score=score,
            chunk_index=doc_id,
        )
        for doc_id, score in lexical_ranked[:100]
    ]
    reranked = await LexicalHybridReranker().rerank(question, candidates, top_k=len(candidates))
    return [passage.chunk_index for passage in reranked] + [
        doc_id for doc_id, _ in lexical_ranked[100:]
    ]


async def run_qasper(
    *,
    path: Path,
    limit: int | None = None,
    method: str = "bm25",
    question_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate paragraph retrieval on QASPER development questions.

    QASPER's official end-to-end numbers include answer generation. This
    adapter intentionally reports only evidence retrieval, making it suitable
    for diagnosing the RAG retriever before adding an answer judge.
    """
    papers = json.loads(path.read_text(encoding="utf-8"))
    questions: list[tuple[str, dict[str, Any], list[str]]] = []
    for paper_id, paper in papers.items():
        paragraphs = _qasper_paragraphs(paper)
        if not paragraphs:
            continue
        for question in paper.get("qas", []):
            questions.append((str(paper_id), question, paragraphs))
    if limit is not None:
        questions = questions[: max(1, limit)]
    if question_ids is not None:
        questions = [
            item for item in questions if str(item[1].get("question_id", "")) in question_ids
        ]

    per_query: list[dict[str, Any]] = []
    for paper_id, question, paragraphs in questions:
        annotations = question.get("answers", [])
        answerable = [
            item.get("answer", {})
            for item in annotations
            if not item.get("answer", {}).get("unanswerable", False)
        ]
        if not answerable:
            per_query.append(
                {
                    "paper_id": paper_id,
                    "question_id": question.get("question_id"),
                    "question": question.get("question", ""),
                    "answerable": False,
                }
            )
            continue
        relevant: set[int] = set()
        for answer in answerable:
            for evidence in [answer.get("evidence", ""), answer.get("highlighted_evidence", "")]:
                if isinstance(evidence, list):
                    evidence_items = evidence
                else:
                    evidence_items = [evidence]
                for item in evidence_items:
                    relevant.update(_match_qasper_evidence(str(item), paragraphs))
        ranked_ids = await _rank_qasper(
            str(question.get("question", "")), paragraphs, method=method
        )
        first_rank = next(
            (rank + 1 for rank, doc_id in enumerate(ranked_ids) if doc_id in relevant), None
        )
        per_query.append(
            {
                "paper_id": paper_id,
                "question_id": question.get("question_id"),
                "question": question.get("question", ""),
                "answerable": True,
                "gold_paragraph_ids": sorted(relevant),
                "ranked_paragraph_ids": ranked_ids[:20],
                "recall_at_5": int(bool(relevant & set(ranked_ids[:5]))),
                "recall_at_10": int(bool(relevant & set(ranked_ids[:10]))),
                "recall_at_20": int(bool(relevant & set(ranked_ids[:20]))),
                "reciprocal_rank": round(1.0 / first_rank, 6) if first_rank else 0.0,
                "ndcg_at_10": round(_ndcg_at_k(ranked_ids, relevant, 10), 6),
                "gold_evidence_matched": bool(relevant),
            }
        )

    answerable_rows = [
        item for item in per_query if item.get("answerable") and item.get("gold_evidence_matched")
    ]

    def mean(key: str) -> float:
        return round(
            sum(float(row[key]) for row in answerable_rows) / max(1, len(answerable_rows)),
            6,
        )

    return {
        "dataset": "qasper",
        "split": "dev",
        "source": str(path),
        "papers": len({paper_id for paper_id, _, _ in questions}),
        "queries": len(per_query),
        "answerable_queries": sum(bool(item.get("answerable")) for item in per_query),
        "unanswerable_queries": sum(not bool(item.get("answerable")) for item in per_query),
        "answerable_queries_with_matched_evidence": len(answerable_rows),
        "baseline": method,
        "metrics": {
            "evidence_recall_at_5": mean("recall_at_5"),
            "evidence_recall_at_10": mean("recall_at_10"),
            "evidence_recall_at_20": mean("recall_at_20"),
            "evidence_mrr": mean("reciprocal_rank"),
            "evidence_ndcg_at_10": mean("ndcg_at_10"),
        },
        "per_query": per_query,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run deterministic scientific RAG retrieval baselines"
    )
    parser.add_argument("--dataset", choices=("scifact", "qasper"), default="scifact")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--qasper", type=Path, default=DEFAULT_QASPER)
    parser.add_argument("--method", choices=("bm25", "production_reranker"), default="bm25")
    parser.add_argument("--question-ids-report", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or (DEFAULT_OUTPUT if args.dataset == "scifact" else DEFAULT_QASPER_OUTPUT)
    if args.dataset == "scifact":
        report = run_scifact(root=args.root, limit=args.limit)
    else:
        question_ids = None
        if args.question_ids_report is not None:
            source_report = json.loads(args.question_ids_report.read_text(encoding="utf-8"))
            question_ids = {
                str(row["question_id"])
                for row in source_report.get("per_query", [])
                if row.get("question_id")
            }
        report = asyncio.run(
            run_qasper(
                path=args.qasper,
                limit=args.limit,
                method=args.method,
                question_ids=question_ids,
            )
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), **report["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
