"""Hand-checked examples for pure retrieval metrics and split-safe aggregates."""

from __future__ import annotations

from math import log2

import pytest

from app.evaluation.metrics import (
    RetrievalMetrics,
    SourceSpan,
    aggregate_answerable_metrics,
    binary_ndcg_at_k,
    compute_retrieval_metrics,
    file_recall_at_k,
    hit_at_k,
    mean_reciprocal_rank,
    span_recall_at_k,
)


def test_hit_file_recall_mrr_and_ndcg_match_hand_calculated_example() -> None:
    irrelevant = SourceSpan("src/other.py", 1, 3)
    first_gold = SourceSpan("src/auth.py", 4, 6)
    second_gold = SourceSpan("tests/test_auth.py", 10, 12)
    gold = [first_gold, second_gold]
    retrieved = [irrelevant, first_gold, second_gold]

    assert hit_at_k(retrieved, gold, 2) == 1.0
    assert hit_at_k(retrieved, gold, 1) == 0.0
    assert file_recall_at_k(retrieved, gold, 2) == 0.5
    assert file_recall_at_k(retrieved, gold, 3) == 1.0
    assert span_recall_at_k(retrieved, gold, 2) == 0.5
    assert span_recall_at_k(retrieved, gold, 3) == 1.0
    assert mean_reciprocal_rank(retrieved, gold) == 0.5
    assert binary_ndcg_at_k(retrieved, gold, 3) == pytest.approx(
        (1.0 / log2(3) + 1.0 / log2(4)) / (1.0 + 1.0 / log2(3))
    )


def test_duplicate_gold_and_retrieved_ranges_are_counted_once() -> None:
    first_gold = SourceSpan("src/auth.py", 4, 6)
    second_gold = SourceSpan("tests/test_auth.py", 10, 12)
    irrelevant = SourceSpan("src/other.py", 1, 3)
    gold = [first_gold, first_gold, second_gold]
    retrieved = [irrelevant, first_gold, first_gold, second_gold]

    metrics = compute_retrieval_metrics(retrieved, gold, k=4)

    expected_dcg = 1.0 / log2(3) + 1.0 / log2(5)
    expected_idcg = 1.0 + 1.0 / log2(3)
    assert metrics.hit_at_k == 1.0
    assert metrics.file_recall_at_k == 1.0
    assert metrics.mrr == 0.5
    assert metrics.ndcg_at_k == pytest.approx(expected_dcg / expected_idcg)
    assert binary_ndcg_at_k([first_gold, first_gold], [first_gold, first_gold], 2) == 1.0


def test_empty_results_score_zero_but_gold_set_must_be_nonempty() -> None:
    gold = [SourceSpan("src/auth.py", 4, 6)]

    metrics = compute_retrieval_metrics([], gold, k=5)

    assert metrics == RetrievalMetrics(0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="at least one gold span"):
        hit_at_k([], [], 5)


def test_cutoff_must_be_a_positive_non_boolean_integer() -> None:
    gold = [SourceSpan("src/auth.py", 1, 1)]

    for invalid_k in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            hit_at_k([], gold, invalid_k)  # type: ignore[arg-type]


def test_aggregate_uses_answerable_questions_only() -> None:
    perfect = RetrievalMetrics(1.0, 0.75, 0.5, 0.25)
    unanswerable = RetrievalMetrics(0.0, 0.0, 0.0, 0.0)

    aggregate = aggregate_answerable_metrics([(True, perfect), (False, unanswerable)])

    assert aggregate == {
        "hit_at_k": 1.0,
        "file_recall_at_k": 0.75,
        "mrr": 0.5,
        "ndcg_at_k": 0.25,
    }
    with pytest.raises(ValueError, match="without answerable questions"):
        aggregate_answerable_metrics([(False, unanswerable)])


def test_source_span_rejects_invalid_runtime_line_types() -> None:
    with pytest.raises(ValueError, match="integers"):
        SourceSpan("src/auth.py", True, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1-based inclusive"):
        SourceSpan("src/auth.py", 2, 1)
