"""Pure, deterministic retrieval metrics over exact source-path line ranges."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import log2


@dataclass(frozen=True, slots=True)
class SourceSpan:
    """A normalized 1-based inclusive source range."""

    path: str
    start_line: int
    end_line: int

    def __post_init__(self) -> None:
        """Reject malformed result ranges at their boundary."""
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("source span path must be a non-empty string")
        if (
            isinstance(self.start_line, bool)
            or not isinstance(self.start_line, int)
            or isinstance(self.end_line, bool)
            or not isinstance(self.end_line, int)
        ):
            raise ValueError("source span line numbers must be integers, not booleans")
        if self.start_line < 1 or self.end_line < self.start_line:
            raise ValueError("source span must have a valid 1-based inclusive range")


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    """One-query retrieval metrics evaluated at the configured cutoff."""

    hit_at_k: float
    file_recall_at_k: float
    mrr: float
    ndcg_at_k: float


def _range_key(span: SourceSpan) -> tuple[str, int, int]:
    """Return an exact source-range identity."""
    return (span.path, span.start_line, span.end_line)


def _unique_gold_ranges(gold_spans: Iterable[SourceSpan]) -> set[tuple[str, int, int]]:
    """Deduplicate repeated annotations and require at least one relevant range."""
    unique_ranges = {_range_key(span) for span in gold_spans}
    if not unique_ranges:
        raise ValueError("retrieval metrics require at least one gold span")
    return unique_ranges


def _validate_k(k: int) -> None:
    """Require a positive integer cutoff, excluding bool's integer subtype."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")


def hit_at_k(retrieved: Sequence[SourceSpan], gold_spans: Iterable[SourceSpan], k: int) -> float:
    """Return one when an exact gold range occurs in the first k results."""
    _validate_k(k)
    gold_ranges = _unique_gold_ranges(gold_spans)
    return float(any(_range_key(span) in gold_ranges for span in retrieved[:k]))


def file_recall_at_k(
    retrieved: Sequence[SourceSpan], gold_spans: Iterable[SourceSpan], k: int
) -> float:
    """Return the fraction of unique gold files present in the first k results."""
    _validate_k(k)
    gold_ranges = _unique_gold_ranges(gold_spans)
    gold_files = {path for path, _start, _end in gold_ranges}
    retrieved_files = {span.path for span in retrieved[:k]}
    return len(gold_files.intersection(retrieved_files)) / len(gold_files)


def span_recall_at_k(
    retrieved: Sequence[SourceSpan], gold_spans: Iterable[SourceSpan], k: int
) -> float:
    """Return the fraction of unique exact gold source ranges present in top k."""
    _validate_k(k)
    gold_ranges = _unique_gold_ranges(gold_spans)
    retrieved_ranges = {_range_key(span) for span in retrieved[:k]}
    return len(gold_ranges.intersection(retrieved_ranges)) / len(gold_ranges)


def mean_reciprocal_rank(
    retrieved: Sequence[SourceSpan], gold_spans: Iterable[SourceSpan]
) -> float:
    """Return the reciprocal rank of the first exact gold-range result, or zero."""
    gold_ranges = _unique_gold_ranges(gold_spans)
    for rank, span in enumerate(retrieved, start=1):
        if _range_key(span) in gold_ranges:
            return 1.0 / rank
    return 0.0


def binary_ndcg_at_k(
    retrieved: Sequence[SourceSpan], gold_spans: Iterable[SourceSpan], k: int
) -> float:
    """Return binary nDCG@k; duplicate gold or retrieved ranges gain at most once."""
    _validate_k(k)
    gold_ranges = _unique_gold_ranges(gold_spans)
    seen_retrieved: set[tuple[str, int, int]] = set()
    seen_relevant: set[tuple[str, int, int]] = set()
    dcg = 0.0
    for rank, span in enumerate(retrieved[:k], start=1):
        range_key = _range_key(span)
        if range_key in seen_retrieved:
            continue
        seen_retrieved.add(range_key)
        if range_key in gold_ranges and range_key not in seen_relevant:
            dcg += 1.0 / log2(rank + 1)
            seen_relevant.add(range_key)

    ideal_relevant_count = min(k, len(gold_ranges))
    ideal_dcg = sum(1.0 / log2(rank + 1) for rank in range(1, ideal_relevant_count + 1))
    return dcg / ideal_dcg if ideal_dcg else 0.0


def compute_retrieval_metrics(
    retrieved: Sequence[SourceSpan], gold_spans: Iterable[SourceSpan], k: int
) -> RetrievalMetrics:
    """Compute hit@k, file recall@k, MRR@k, and binary nDCG@k."""
    _validate_k(k)
    gold_range_list = list(gold_spans)
    top_k = retrieved[:k]
    return RetrievalMetrics(
        hit_at_k=hit_at_k(top_k, gold_range_list, k),
        file_recall_at_k=file_recall_at_k(top_k, gold_range_list, k),
        mrr=mean_reciprocal_rank(top_k, gold_range_list),
        ndcg_at_k=binary_ndcg_at_k(top_k, gold_range_list, k),
    )


def aggregate_answerable_metrics(
    per_question_metrics: Iterable[tuple[bool, RetrievalMetrics]],
) -> dict[str, float]:
    """Average retrieval scores over answerable questions only."""
    answerable_metrics = [metrics for answerable, metrics in per_question_metrics if answerable]
    if not answerable_metrics:
        raise ValueError("cannot aggregate retrieval metrics without answerable questions")

    metric_names = ("hit_at_k", "file_recall_at_k", "mrr", "ndcg_at_k")
    aggregates = {
        metric_name: sum(getattr(metrics, metric_name) for metrics in answerable_metrics)
        / len(answerable_metrics)
        for metric_name in metric_names
    }
    return aggregates
