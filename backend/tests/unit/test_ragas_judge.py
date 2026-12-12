"""Unit tests for bounded RAGAS scoring, retry rules, and invalid-value handling."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest

from app.core.config import Settings
from app.evaluation.ragas_judge import MetricScore, RagasEvaluator, _normalize_metric_result


@dataclass
class FakeMetricResult:
    value: object
    reason: str | None = None


class FakeFaithfulness:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls = 0

    async def ascore(
        self,
        user_input: str,
        response: str,
        retrieved_contexts: list[str],
    ) -> FakeMetricResult:
        del user_input, response, retrieved_contexts
        self.calls += 1
        result = self.responses.pop(0)
        if isinstance(result, BaseException):
            raise result
        if isinstance(result, asyncio.Event):
            await result.wait()
            return FakeMetricResult(0.4)
        return result  # type: ignore[return-value]


class FakeContextRecall:
    def __init__(self, result: FakeMetricResult | None = None) -> None:
        self.result = result or FakeMetricResult(0.8)
        self.calls = 0

    async def ascore(
        self,
        user_input: str,
        retrieved_contexts: list[str],
        reference: str,
    ) -> FakeMetricResult:
        del user_input, retrieved_contexts, reference
        self.calls += 1
        return self.result


class RateLimitError(Exception):
    status_code = 429


async def _score_collector(scores: dict[str, MetricScore], name: str, score: MetricScore) -> None:
    scores[name] = score


def test_metric_normalization_rejects_nonfinite_boolean_and_out_of_range_values() -> None:
    assert _normalize_metric_result(FakeMetricResult(0.75)).score == 0.75
    assert _normalize_metric_result(FakeMetricResult(float("nan"))).reason == (
        "ragas_score_non_finite"
    )
    assert _normalize_metric_result(FakeMetricResult(float("inf"))).score is None
    assert _normalize_metric_result(FakeMetricResult(True)).reason == "ragas_score_not_numeric"
    assert _normalize_metric_result(FakeMetricResult(1.01)).reason == "ragas_score_out_of_range"


@pytest.mark.asyncio
async def test_scores_both_metrics_concurrently_and_marks_unanswerable_recall_n_a() -> None:
    faithfulness = FakeFaithfulness([FakeMetricResult(0.75)])
    context_recall = FakeContextRecall(FakeMetricResult(0.625))
    evaluator = RagasEvaluator(faithfulness, context_recall, concurrency=2)
    scores: dict[str, MetricScore] = {}

    result = await evaluator.score_question(
        question_id="question-1",
        user_input="Where is the function?",
        response="It is in app.py [1].",
        retrieved_contexts=["Source 1: function source"],
        reference="It is in app.py.",
        on_score=lambda name, score: _score_collector(scores, name, score),
    )

    assert result["faithfulness"].score == 0.75
    assert result["context_recall"].score == 0.625
    assert set(scores) == {"faithfulness", "context_recall"}
    assert faithfulness.calls == context_recall.calls == 1

    unanswerable_scores: dict[str, MetricScore] = {}
    await evaluator.score_question(
        question_id="question-2",
        user_input="Which database does the package use?",
        response="The sources do not specify a database.",
        retrieved_contexts=["unrelated code"],
        reference=None,
        on_score=lambda name, score: _score_collector(unanswerable_scores, name, score),
    )
    assert context_recall.calls == 1
    assert unanswerable_scores["context_recall"].score is None
    assert unanswerable_scores["context_recall"].reason == "not_applicable_unanswerable"


@pytest.mark.asyncio
async def test_only_rate_limit_errors_are_retried_with_bounded_backoff() -> None:
    faithfulness = FakeFaithfulness([RateLimitError("busy"), FakeMetricResult(0.5)])
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    evaluator = RagasEvaluator(
        faithfulness,
        FakeContextRecall(),
        rate_limit_retries=2,
        retry_backoff_seconds=0.25,
        max_backoff_seconds=0.3,
        sleeper=sleep,
    )
    scores: dict[str, MetricScore] = {}
    await evaluator.score_question(
        question_id="rate-limit",
        user_input="question",
        response="response [1]",
        retrieved_contexts=["context"],
        reference="reference",
        on_score=lambda name, score: _score_collector(scores, name, score),
    )
    assert faithfulness.calls == 2
    assert delays == [0.25]
    assert scores["faithfulness"].score == 0.5

    failed = FakeFaithfulness([ValueError("not rate limited")])
    no_retry = RagasEvaluator(failed, FakeContextRecall(), rate_limit_retries=5, sleeper=sleep)
    failed_scores: dict[str, MetricScore] = {}
    await no_retry.score_question(
        question_id="non-retryable",
        user_input="question",
        response="response",
        retrieved_contexts=["context"],
        reference="reference",
        on_score=lambda name, score: _score_collector(failed_scores, name, score),
    )
    assert failed.calls == 1
    assert failed_scores["faithfulness"].score is None
    assert failed_scores["faithfulness"].reason == "judge_error:ValueError"


@pytest.mark.asyncio
async def test_per_question_timeout_cancels_pending_metric_and_persists_null_score() -> None:
    never = asyncio.Event()
    faithfulness = FakeFaithfulness([never])
    context_recall = FakeContextRecall()
    evaluator = RagasEvaluator(
        faithfulness,
        context_recall,
        question_timeout_seconds=0.02,
    )
    scores: dict[str, MetricScore] = {}

    result = await evaluator.score_question(
        question_id="slow-question",
        user_input="question",
        response="response [1]",
        retrieved_contexts=["context"],
        reference="reference",
        on_score=lambda name, score: _score_collector(scores, name, score),
    )

    assert result["faithfulness"].score is None
    assert result["faithfulness"].reason == "question_timeout_after_0.02s"
    assert result["context_recall"].score == 0.8
    assert set(scores) == {"faithfulness", "context_recall"}


@pytest.mark.asyncio
async def test_ragas_044_factory_constructs_but_does_not_call_judge_endpoint() -> None:
    from app.evaluation.ragas_judge import create_ragas_evaluator

    settings = Settings(
        DATABASE_URL="postgresql+asyncpg://test:test@localhost:5432/test",
        REDIS_URL="redis://localhost:6379/0",
        QDRANT_URL="http://localhost:6333",
        RERANKER_ENABLED=False,
    )
    evaluator, client = create_ragas_evaluator(settings)
    try:
        assert evaluator.faithfulness is not None
        assert evaluator.context_recall is not None
        assert client.base_url.host == "localhost"
    finally:
        await client.close()
