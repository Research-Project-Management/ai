"""Evaluation contracts and metrics for the scientific RAG agent."""

from evals.rag.acceptance import (
    RagAcceptanceCase,
    RagAcceptanceResult,
    RagAcceptanceSummary,
    load_acceptance_cases,
    run_rag_acceptance_suite,
    score_rag_result,
    summarize_rag_acceptance,
)

__all__ = [
    "RagAcceptanceCase",
    "RagAcceptanceResult",
    "RagAcceptanceSummary",
    "load_acceptance_cases",
    "run_rag_acceptance_suite",
    "score_rag_result",
    "summarize_rag_acceptance",
]
