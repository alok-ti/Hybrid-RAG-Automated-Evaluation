"""RAGAS 0.4.4 judge construction, bounded scoring, and safe failure values."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Protocol

from app.core.config import Settings

if TYPE_CHECKING:
    from openai import AsyncOpenAI

LOGGER = logging.getLogger(__name__)

MetricName = str


class MetricResultLike(Protocol):
    """Narrow result shape returned by the inspected RAGAS collection metrics."""

    @property
    def value(self) -> object: ...

    @property
    def reason(self) -> str | None: ...


class FaithfulnessMetric(Protocol):
    """Async RAGAS faithfulness call signature in the pinned 0.4.4 package."""

    async def ascore(
        self,
        user_input: str,
        response: str,
        retrieved_contexts: list[str],
    ) -> MetricResultLike: ...


class ContextRecallMetric(Protocol):
    """Async RAGAS context-recall call signature in the pinned 0.4.4 package."""

    async def ascore(
        self,
        user_input: str,
        retrieved_contexts: list[str],
        reference: str,
    ) -> MetricResultLike: ...


@dataclass(frozen=True, slots=True)
class MetricScore:
    """One normalized 0..1 result, or null with a reason when judging failed."""

    score: float | None
    reason: str | None

    def as_payload(self) -> dict[str, float | str | None]:
        """Return JSON-safe values; failed judge scores are never converted to zero."""
        return {"score": self.score, "reason": self.reason}


ScoreWriter = Callable[[MetricName, MetricScore], Awaitable[None]]


class RagasEvaluator:
    """Evaluate per-question faithfulness and context recall with bounded concurrency."""

    def __init__(
        self,
        faithfulness: FaithfulnessMetric,
        context_recall: ContextRecallMetric,
        *,
        concurrency: int = 4,
        question_timeout_seconds: float = 180.0,
        rate_limit_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 8.0,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
            raise ValueError("judge concurrency must be a positive integer")
        if not math.isfinite(question_timeout_seconds) or question_timeout_seconds <= 0:
            raise ValueError("question timeout must be finite and positive")
        if (
            isinstance(rate_limit_retries, bool)
            or not isinstance(rate_limit_retries, int)
            or rate_limit_retries < 0
        ):
            raise ValueError("rate-limit retries must be a non-negative integer")
        if not math.isfinite(retry_backoff_seconds) or retry_backoff_seconds < 0:
            raise ValueError("retry backoff must be finite and non-negative")
        if not math.isfinite(max_backoff_seconds) or max_backoff_seconds <= 0:
            raise ValueError("maximum retry backoff must be finite and positive")
        if max_backoff_seconds < retry_backoff_seconds:
            raise ValueError("maximum retry backoff must not be below the base backoff")
        self.faithfulness = faithfulness
        self.context_recall = context_recall
        self.concurrency = concurrency
        self.question_timeout_seconds = question_timeout_seconds
        self.rate_limit_retries = rate_limit_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self._semaphore = asyncio.Semaphore(concurrency)
        self._sleep = sleeper

    async def score_question(
        self,
        *,
        question_id: str,
        user_input: str,
        response: str,
        retrieved_contexts: Sequence[str],
        reference: str | None,
        on_score: ScoreWriter,
        skip_faithfulness_reason: str | None = None,
    ) -> dict[str, MetricScore]:
        """Persist completed scores; null non-applicable or timed-out metrics safely."""
        if not question_id.strip():
            raise ValueError("question_id must not be empty")
        completed: dict[str, MetricScore] = {}

        async def score_one(name: str, call: Callable[[], Awaitable[MetricResultLike]]) -> None:
            try:
                async with self._semaphore:
                    raw_result = await self._with_rate_limit_retry(call, question_id, name)
                score = _normalize_metric_result(raw_result)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                score = _metric_failure(exc)
                LOGGER.warning(
                    "ragas_metric_failed",
                    extra={
                        "question_id": question_id,
                        "metric": name,
                        "error_type": type(exc).__name__,
                        "reason": score.reason,
                    },
                )
            await on_score(name, score)
            completed[name] = score

        tasks: list[asyncio.Task[None]] = []
        if skip_faithfulness_reason is not None:
            skipped = MetricScore(score=None, reason=skip_faithfulness_reason)
            await on_score("faithfulness", skipped)
            completed["faithfulness"] = skipped
        else:
            tasks.append(
                asyncio.create_task(
                    score_one(
                        "faithfulness",
                        lambda: self.faithfulness.ascore(
                            user_input,
                            response,
                            list(retrieved_contexts),
                        ),
                    )
                )
            )
        if reference is None:
            skipped = MetricScore(score=None, reason="not_applicable_unanswerable")
            await on_score("context_recall", skipped)
            completed["context_recall"] = skipped
        else:
            tasks.append(
                asyncio.create_task(
                    score_one(
                        "context_recall",
                        lambda: self.context_recall.ascore(
                            user_input,
                            list(retrieved_contexts),
                            reference,
                        ),
                    )
                )
            )

        if not tasks:
            return completed
        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks),
                timeout=self.question_timeout_seconds,
            )
        except TimeoutError:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            timeout_reason = f"question_timeout_after_{self.question_timeout_seconds:g}s"
            for name in ("faithfulness", "context_recall"):
                if name not in completed:
                    score = MetricScore(score=None, reason=timeout_reason)
                    await on_score(name, score)
                    completed[name] = score
            LOGGER.warning(
                "ragas_question_timed_out",
                extra={
                    "question_id": question_id,
                    "timeout_seconds": self.question_timeout_seconds,
                },
            )
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return completed

    async def _with_rate_limit_retry(
        self,
        call: Callable[[], Awaitable[MetricResultLike]],
        question_id: str,
        metric: str,
    ) -> MetricResultLike:
        """Retry only explicit rate-limit responses with bounded exponential delays."""
        for attempt in range(self.rate_limit_retries + 1):
            try:
                return await call()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not _is_rate_limited(exc) or attempt >= self.rate_limit_retries:
                    raise
                delay = min(
                    self.retry_backoff_seconds * (2**attempt),
                    self.max_backoff_seconds,
                )
                LOGGER.warning(
                    "ragas_rate_limit_retry",
                    extra={
                        "question_id": question_id,
                        "metric": metric,
                        "attempt": attempt + 1,
                        "retry_delay_seconds": delay,
                    },
                )
                await self._sleep(delay)
        raise RuntimeError("unreachable judge retry state")


def create_ragas_evaluator(settings: Settings) -> tuple[RagasEvaluator, AsyncOpenAI]:
    """Construct the separate OpenAI-compatible judge using the inspected RAGAS API."""
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextRecall, Faithfulness

    api_key = settings.JUDGE_API_KEY.get_secret_value()
    client = AsyncOpenAI(
        api_key=api_key or "local-no-key-required",
        base_url=settings.JUDGE_BASE_URL,
        timeout=settings.JUDGE_TIMEOUT_SECONDS,
        max_retries=0,
    )
    llm = llm_factory(
        settings.JUDGE_MODEL,
        provider="openai",
        client=client,
        temperature=0.0,
    )
    evaluator = RagasEvaluator(
        Faithfulness(llm),
        ContextRecall(llm),
        concurrency=settings.EVAL_JUDGE_CONCURRENCY,
        question_timeout_seconds=settings.EVAL_QUESTION_TIMEOUT_SECONDS,
        rate_limit_retries=settings.EVAL_JUDGE_RATE_LIMIT_RETRIES,
        retry_backoff_seconds=settings.EVAL_JUDGE_RETRY_BACKOFF_SECONDS,
        max_backoff_seconds=settings.EVAL_JUDGE_MAX_BACKOFF_SECONDS,
    )
    return evaluator, client


def _normalize_metric_result(result: MetricResultLike) -> MetricScore:
    """Reject NaN, infinities, booleans, and scores outside RAGAS's 0..1 range."""
    value = result.value
    if isinstance(value, bool) or not isinstance(value, Real):
        return MetricScore(score=None, reason="ragas_score_not_numeric")
    score = float(value)
    if not math.isfinite(score):
        return MetricScore(score=None, reason="ragas_score_non_finite")
    if not 0.0 <= score <= 1.0:
        return MetricScore(score=None, reason="ragas_score_out_of_range")
    reason = (
        result.reason.strip() if isinstance(result.reason, str) and result.reason.strip() else None
    )
    return MetricScore(score=score, reason=reason)


def _metric_failure(error: Exception) -> MetricScore:
    """Convert a judge failure into null and a safe, stable reason code."""
    if _is_rate_limited(error):
        reason = "rate_limit_retries_exhausted"
    elif isinstance(error, TimeoutError) or "timeout" in type(error).__name__.casefold():
        reason = "judge_request_timeout"
    else:
        reason = f"judge_error:{type(error).__name__}"
    return MetricScore(score=None, reason=reason)


def _is_rate_limited(error: BaseException) -> bool:
    """Recognize OpenAI-compatible 429 errors, including wrapped causes/contexts."""
    pending: list[BaseException] = [error]
    visited: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        if type(current).__name__.casefold() in {"ratelimiterror", "toomanyrequests"}:
            return True
        for attribute in ("status_code", "status"):
            status = getattr(current, attribute, None)
            if status == 429 or status == "429":
                return True
        response = getattr(current, "response", None)
        if getattr(response, "status_code", None) == 429:
            return True
        for nested in (current.__cause__, current.__context__):
            if isinstance(nested, BaseException):
                pending.append(nested)
    return False
