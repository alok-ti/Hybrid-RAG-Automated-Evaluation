"""Question-level grounded-answer evaluation over the fixed golden dataset."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol

from app.core.enums import RetrievalMode
from app.core.errors import AppError
from app.db.registry import RepoRecord
from app.evaluation.dataset import GoldenQuestion
from app.evaluation.metrics import (
    SourceSpan,
    binary_ndcg_at_k,
    mean_reciprocal_rank,
    span_recall_at_k,
)
from app.evaluation.ragas_judge import MetricScore, RagasEvaluator
from app.retrieval.context_builder import ContextBundle
from app.retrieval.pipeline import RetrievalResult
from app.schemas.query import QueryRequest


class EvaluationQuestionWriter(Protocol):
    """Persistence callbacks used to save one completed item and refresh progress."""

    async def save_result(
        self,
        *,
        question_id: str,
        answerable: bool,
        metrics: dict[str, Any],
        ranked_evidence: list[dict[str, Any]],
    ) -> None: ...


class RetrievalAnswerService(Protocol):
    """Narrow async event interface consumed from the shared production RAG service."""

    def answer(
        self,
        request: QueryRequest,
        *,
        repo_record: RepoRecord,
        on_retrieval: Callable[[RetrievalResult, ContextBundle], Awaitable[None]],
    ) -> Any: ...


async def evaluate_question(
    *,
    question: GoldenQuestion,
    repo_id: str,
    repo_record: RepoRecord,
    mode: RetrievalMode,
    top_k: int,
    generation_timeout_seconds: float,
    rag_service: RetrievalAnswerService,
    judge: RagasEvaluator,
    writer: EvaluationQuestionWriter,
) -> dict[str, Any]:
    """Run one production query uncached, judge its evidence, and persist safe metrics."""
    if not math.isfinite(generation_timeout_seconds) or generation_timeout_seconds <= 0:
        raise ValueError("generation timeout must be finite and positive")
    retrieval_capture: tuple[RetrievalResult, ContextBundle] | None = None
    response_parts: list[str] = []
    citations: list[dict[str, Any]] = []
    refused = False
    stream_error: str | None = None
    stream_completed = False
    query_started = time.perf_counter()

    async def capture_retrieval(result: RetrievalResult, context: ContextBundle) -> None:
        nonlocal retrieval_capture
        retrieval_capture = result, context

    request = QueryRequest(
        repo_id=repo_id,
        query=question.question,
        mode=mode,
        top_k=top_k,
        use_cache=False,
        history=None,
    )

    async def consume_events() -> None:
        nonlocal refused, stream_error, stream_completed
        async for event in rag_service.answer(
            request,
            repo_record=repo_record,
            on_retrieval=capture_retrieval,
        ):
            if event.name == "token" and isinstance(event.data, dict):
                text = event.data.get("t")
                if isinstance(text, str):
                    response_parts.append(text)
            elif event.name == "citations" and isinstance(event.data, list):
                citations.extend(item for item in event.data if isinstance(item, dict))
            elif event.name == "done" and isinstance(event.data, dict):
                refused = event.data.get("refused") is True
                stream_completed = True
            elif event.name == "error" and isinstance(event.data, dict):
                code = event.data.get("code")
                stream_error = code if isinstance(code, str) else "query_stream_error"

    try:
        await asyncio.wait_for(consume_events(), timeout=generation_timeout_seconds)
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        stream_error = "generation_timeout"
    except AppError as exc:
        stream_error = exc.code
    except Exception as exc:
        stream_error = f"generation_error:{type(exc).__name__}"

    query_ms = max(0.0, (time.perf_counter() - query_started) * 1000.0)
    response = "".join(response_parts).strip()
    if not stream_completed and stream_error is None:
        stream_error = "query_stream_incomplete"

    ranked_evidence: list[dict[str, Any]] = []
    retrieved_contexts: list[str] = []
    result: RetrievalResult | None = None
    context: ContextBundle | None = None
    if retrieval_capture is not None:
        result, context = retrieval_capture
        for rank, (source, chunk) in enumerate(
            zip(context.sources, context.chunks, strict=True),
            start=1,
        ):
            ranked_evidence.append(
                {
                    "rank": rank,
                    "chunk_id": source.chunk_id,
                    "path": source.path,
                    "start_line": source.start_line,
                    "end_line": source.end_line,
                    "score": source.score,
                    "citation_number": source.number,
                }
            )
            text = chunk.hit.text
            if isinstance(text, str) and text.strip():
                retrieved_contexts.append(
                    f"Source {source.number}: {source.path} lines "
                    f"{source.start_line}-{source.end_line}\n{text}"
                )

    metric_scores: dict[str, MetricScore] = {}

    async def capture_score(name: str, score: MetricScore) -> None:
        metric_scores[name] = score

    judge_started = time.perf_counter()
    skip_faithfulness_reason = None
    if refused:
        skip_faithfulness_reason = "generation_refused"
    elif stream_error is not None:
        skip_faithfulness_reason = stream_error
    elif not response:
        skip_faithfulness_reason = "empty_generation"
    await judge.score_question(
        question_id=question.question_id,
        user_input=question.question,
        response=response,
        retrieved_contexts=retrieved_contexts,
        reference=question.reference_answer,
        on_score=capture_score,
        skip_faithfulness_reason=skip_faithfulness_reason,
    )
    judge_ms = max(0.0, (time.perf_counter() - judge_started) * 1000.0)

    metrics: dict[str, Any] = {
        "faithfulness": metric_scores.get(
            "faithfulness",
            MetricScore(score=None, reason="metric_not_run"),
        ).as_payload(),
        "context_recall": metric_scores.get(
            "context_recall",
            MetricScore(score=None, reason="metric_not_run"),
        ).as_payload(),
        "retrieval": _retrieval_metrics(question, context),
        "answerable": question.answerable,
        "refused": refused,
        "citation_count": len(citations),
        "generation_error": stream_error,
        "timing_ms": {
            "query": query_ms,
            "judge": judge_ms,
            "total": query_ms + judge_ms,
        },
        "response_excerpt": response[:2000] if response else None,
    }
    if result is not None:
        metrics["retrieval_source_mode"] = result.source_mode.value
        metrics["raw_candidate_count"] = result.raw_candidate_count
        metrics["stage_timings_ms"] = {
            name: value for name, value in result.stage_timings_ms.items()
        }
    await writer.save_result(
        question_id=question.question_id,
        answerable=question.answerable,
        metrics=metrics,
        ranked_evidence=ranked_evidence,
    )
    return metrics


def summarize_question_metrics(
    *,
    metrics_by_question: Sequence[tuple[GoldenQuestion, dict[str, Any]]],
    dataset_id: str,
    dataset_sha256: str,
    commit_sha: str,
    split: str,
    mode: RetrievalMode,
) -> dict[str, Any]:
    """Aggregate only finite available RAGAS values and preserve manual-review status."""
    scores_by_metric: dict[str, list[float]] = {
        "faithfulness": [],
        "context_recall": [],
    }
    answerable_count = sum(question.answerable for question, _metrics in metrics_by_question)
    refused_answerable_count = 0
    refused_unanswerable_count = 0
    judged_error_count = 0
    for question, metrics in metrics_by_question:
        if metrics.get("refused") is True:
            if question.answerable:
                refused_answerable_count += 1
            else:
                refused_unanswerable_count += 1
        if metrics.get("generation_error") is not None:
            judged_error_count += 1
        for metric_name in scores_by_metric:
            raw_metric = metrics.get(metric_name)
            raw_score = raw_metric.get("score") if isinstance(raw_metric, dict) else None
            if isinstance(raw_score, int | float) and not isinstance(raw_score, bool):
                score = float(raw_score)
                if math.isfinite(score) and 0.0 <= score <= 1.0:
                    scores_by_metric[metric_name].append(score)
    reviewed_count = sum(question.reviewed for question, _metrics in metrics_by_question)
    return {
        "dataset_id": dataset_id,
        "dataset_sha256": dataset_sha256,
        "commit_sha": commit_sha,
        "split": split,
        "mode": mode.value,
        "question_count": len(metrics_by_question),
        "answerable_question_count": answerable_count,
        "unanswerable_question_count": len(metrics_by_question) - answerable_count,
        "refused_answerable_count": refused_answerable_count,
        "refused_unanswerable_count": refused_unanswerable_count,
        "question_error_count": judged_error_count,
        "manual_review_required": reviewed_count != len(metrics_by_question),
        "reviewed_question_count": reviewed_count,
        "unreviewed_question_count": len(metrics_by_question) - reviewed_count,
        "ragas": {
            name: {
                "mean": sum(values) / len(values) if values else None,
                "scored_count": len(values),
                "excluded_count": len(metrics_by_question) - len(values),
            }
            for name, values in scores_by_metric.items()
        },
    }


def _retrieval_metrics(
    question: GoldenQuestion,
    context: ContextBundle | None,
) -> dict[str, float | int | None]:
    """Compute deterministic exact-range recall and ranking metrics for answerable items."""
    retrieved_count = len(context.sources) if context is not None else 0
    if not question.answerable:
        return {
            "retrieved_source_count": retrieved_count,
            "gold_span_exact_recall_at_5": None,
            "gold_span_exact_mrr": None,
            "gold_span_exact_ndcg_at_10": None,
        }
    gold_spans = [
        SourceSpan(span.path, span.start_line, span.end_line) for span in question.gold_spans
    ]
    retrieved_spans = (
        [SourceSpan(source.path, source.start_line, source.end_line) for source in context.sources]
        if context is not None
        else []
    )
    return {
        "retrieved_source_count": retrieved_count,
        "gold_span_exact_recall_at_5": span_recall_at_k(retrieved_spans, gold_spans, 5),
        "gold_span_exact_mrr": mean_reciprocal_rank(retrieved_spans, gold_spans),
        "gold_span_exact_ndcg_at_10": binary_ndcg_at_k(retrieved_spans, gold_spans, 10),
    }
