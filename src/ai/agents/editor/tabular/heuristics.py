"""Heuristic rules for inferring metric polarities and method roles."""

from __future__ import annotations

import re

from ai.agents.editor.tabular.contracts import MetricDirection

_MAXIMIZE_PATTERNS = frozenset(
    {
        "acc",
        "accuracy",
        "top1",
        "top-1",
        "top5",
        "top-5",
        "f1",
        "f1-score",
        "f1_score",
        "precision",
        "recall",
        "bleu",
        "rouge",
        "map",
        "mrr",
        "ndcg",
        "auc",
        "roc",
        "pr-auc",
        "throughput",
        "reward",
        "psnr",
        "ssim",
        "snr",
        "iou",
        "miou",
        "dice",
        "pass@1",
        "pass@5",
        "exact_match",
        "em",
    }
)

_MINIMIZE_PATTERNS = frozenset(
    {
        "loss",
        "train_loss",
        "val_loss",
        "test_loss",
        "perplexity",
        "ppl",
        "latency",
        "runtime",
        "delay",
        "duration",
        "time",
        "error",
        "err",
        "error_rate",
        "wer",
        "cer",
        "mse",
        "mae",
        "rmse",
        "std",
        "var",
        "params",
        "parameters",
        "flops",
        "macs",
        "vram",
        "memory",
    }
)

_HEADER_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_\-@]")
_SUBTOKEN_SPLIT_RE = re.compile(r"[\s_\-/()@]+")
_PROPOSED_METHOD_REGEX = re.compile(
    r"\b(ours|proposed|our\s+model|our\s+framework|our\s+method)\b",
    re.IGNORECASE,
)


def infer_metric_direction(header: str) -> MetricDirection:
    """Infer whether higher or lower values are optimal based on standard ML literature conventions."""
    if "↑" in header or r"\uparrow" in header:
        return MetricDirection.MAXIMIZE
    if "↓" in header or r"\downarrow" in header:
        return MetricDirection.MINIMIZE

    clean = _HEADER_SANITIZE_RE.sub(" ", header).lower().strip()
    tokens = {t.strip() for t in clean.split() if t.strip()}
    sub_tokens = {
        sub for tok in tokens for sub in _SUBTOKEN_SPLIT_RE.split(tok) if sub
    }
    all_tokens = tokens | sub_tokens

    has_max = bool(all_tokens & _MAXIMIZE_PATTERNS)
    has_min = bool(all_tokens & _MINIMIZE_PATTERNS)
    if has_max and not has_min:
        return MetricDirection.MAXIMIZE
    if has_min and not has_max:
        return MetricDirection.MINIMIZE

    return MetricDirection.NEUTRAL


def is_proposed_method_name(name: str) -> bool:
    """Detect if method name represents the author's proposed model (e.g. 'Ours', 'Flux-Net')."""
    return bool(_PROPOSED_METHOD_REGEX.search(name))
