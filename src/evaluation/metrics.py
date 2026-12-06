"""Evaluation metrics for retrieval, citation accuracy, and refusal detection."""

from __future__ import annotations

from dataclasses import dataclass


def _article_matches(retrieved_id: str, expected_id: str) -> bool:
    """Match exact or hierarchical article IDs (e.g., Article 5.1 matches Article 5.1.1)."""
    r = retrieved_id.strip().lower()
    e = expected_id.strip().lower()
    return r == e or r.startswith(e + ".") or e.startswith(r + ".")


def hit_at_k(retrieved_articles: list[str], expected_articles: list[str], k: int = 5) -> float:
    """1.0 if at least one expected article appears in the top-k retrieved articles."""
    if not expected_articles:
        return 0.0
    top_k = retrieved_articles[:k]
    for ret in top_k:
        if any(_article_matches(ret, exp) for exp in expected_articles):
            return 1.0
    return 0.0


def mrr_at_k(retrieved_articles: list[str], expected_articles: list[str], k: int = 5) -> float:
    """Reciprocal rank of the first relevant article in top-k."""
    if not expected_articles:
        return 0.0
    for rank, ret in enumerate(retrieved_articles[:k], start=1):
        if any(_article_matches(ret, exp) for exp in expected_articles):
            return 1.0 / rank
    return 0.0


def recall_at_k(retrieved_articles: list[str], expected_articles: list[str], k: int = 5) -> float:
    """Fraction of expected articles covered by the top-k retrieved articles."""
    if not expected_articles:
        return 0.0
    top_k = retrieved_articles[:k]
    matched = sum(
        1
        for exp in expected_articles
        if any(_article_matches(ret, exp) for ret in top_k)
    )
    return matched / len(expected_articles)


@dataclass
class RefusalMetrics:
    """Precision, Recall, F1, and False Refusal Rate for unanswerable detection."""

    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    false_refusal_rate: float


def compute_refusal_metrics(
    y_true_refuse: list[bool],
    y_pred_refuse: list[bool],
) -> RefusalMetrics:
    """Compute refusal detection quality across answerable and unanswerable queries."""
    tp = sum(1 for t, p in zip(y_true_refuse, y_pred_refuse) if t and p)
    fp = sum(1 for t, p in zip(y_true_refuse, y_pred_refuse) if not t and p)
    fn = sum(1 for t, p in zip(y_true_refuse, y_pred_refuse) if t and not p)
    tn = sum(1 for t, p in zip(y_true_refuse, y_pred_refuse) if not t and not p)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    total_answerable = fp + tn
    false_refusal_rate = fp / total_answerable if total_answerable > 0 else 0.0

    return RefusalMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        false_refusal_rate=round(false_refusal_rate, 4),
    )
