"""Tests for cache-bypassed production query orchestration and per-question judging."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from app.core.enums import RetrievalMode
from app.db.registry import RepoRecord
from app.evaluation.dataset import GoldenQuestion, load_golden_dataset
from app.evaluation.metrics import SourceSpan
from app.evaluation.ragas_judge import MetricResultLike, RagasEvaluator
from app.evaluation.runner import evaluate_question
from app.generation.service import QueryEvent
from app.retrieval.context_builder import ContextBuilder, ContextBundle
from app.retrieval.dense_search import DenseSearchHit
from app.retrieval.pipeline import PipelineChunk, RetrievalResult
from app.schemas.query import QueryRequest

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DATASET_PATH = REPOSITORY_ROOT / "evals" / "golden_dataset.json"


class FakeFaithfulness:
    def __init__(self) -> None:
        self.calls = 0

    async def ascore(
        self, user_input: str, response: str, retrieved_contexts: list[str]
    ) -> MetricResultLike:
        del user_input, response, retrieved_contexts
        self.calls += 1
        return _MetricResult(0.9)


class FakeContextRecall:
    def __init__(self) -> None:
        self.calls = 0

    async def ascore(
        self, user_input: str, retrieved_contexts: list[str], reference: str
    ) -> MetricResultLike:
        del user_input, retrieved_contexts, reference
        self.calls += 1
        return _MetricResult(0.8)


class _MetricResult:
    def __init__(self, value: object) -> None:
        self.value = value
        self.reason: str | None = None


class FakeWriter:
    def __init__(self) -> None:
        self.saved: dict[str, Any] | None = None

    async def save_result(
        self,
        *,
        question_id: str,
        answerable: bool,
        metrics: dict[str, Any],
        ranked_evidence: list[dict[str, Any]],
    ) -> None:
        self.saved = {
            "question_id": question_id,
            "answerable": answerable,
            "metrics": metrics,
            "ranked_evidence": ranked_evidence,
        }


class FakeRagService:
    def __init__(self, question: GoldenQuestion, *, refused: bool = False) -> None:
        self.question = question
        self.refused = refused
        self.request: QueryRequest | None = None

    async def answer(
        self,
        request: QueryRequest,
        *,
        repo_record: RepoRecord,
        on_retrieval: Callable[[RetrievalResult, ContextBundle], Awaitable[None]],
    ):
        self.request = request
        span = self.question.gold_spans[0]
        hit = DenseSearchHit(
            point_id="11111111-1111-4111-8111-111111111111",
            score=0.95,
            repo_id=repo_record.repo_id,
            commit_sha=repo_record.last_indexed_sha or "0" * 40,
            span=SourceSpan(span.path, span.start_line, span.end_line),
            text="def full_dispatch_request(): return self.finalize_request(rv)",
            header="# src/flask/app.py | Flask.full_dispatch_request",
        )
        chunk = PipelineChunk(
            hit=hit,
            score=0.95,
            raw_score=0.95,
            probability_score=0.95,
            source_mode=RetrievalMode.HYBRID_RERANK,
        )
        result = RetrievalResult(
            mode=request.mode,
            source_mode=RetrievalMode.HYBRID,
            query=request.query,
            clean_query=request.query,
            chunks=(chunk,),
            stage_timings_ms={"retrieval": 0.5, "total": 0.8},
            raw_candidate_count=1,
            top_dense_score=0.95,
        )
        context = ContextBuilder(lambda text: len(text.split()), 500).build([chunk])
        await on_retrieval(result, context)
        if self.refused:
            yield QueryEvent("citations", [])
            yield QueryEvent("done", {"refused": True})
            return
        yield QueryEvent("token", {"t": "The method is in app.py [1]."})
        yield QueryEvent(
            "citations",
            [{"n": 1, "path": span.path, "start_line": span.start_line, "end_line": span.end_line}],
        )
        yield QueryEvent("done", {"refused": False})


def _repo_record() -> RepoRecord:
    return RepoRecord(
        repo_id="624472f2-43b0-50ba-9afc-4ca2e5fbbff6",
        canonical_url="https://github.com/pallets/flask",
        owner="pallets",
        name="flask",
        last_indexed_sha="22d924701a6ae2e4cd01e9a15bbaf3946094af65",
        embed_model="BAAI/bge-small-en-v1.5",
        chunker_version="ast-v1",
    )


@pytest.mark.asyncio
async def test_evaluation_runs_cache_bypassed_query_persists_ranked_evidence() -> None:
    dataset, _digest = load_golden_dataset(DATASET_PATH)
    question = next(item for item in dataset.questions if item.question_id == "loc-full-dispatch")
    service = FakeRagService(question)
    writer = FakeWriter()
    evaluator = RagasEvaluator(FakeFaithfulness(), FakeContextRecall())

    metrics = await evaluate_question(
        question=question,
        repo_id=dataset.repo.repo_id,
        repo_record=_repo_record(),
        mode=RetrievalMode.HYBRID_RERANK,
        top_k=8,
        generation_timeout_seconds=1.0,
        rag_service=service,
        judge=evaluator,
        writer=writer,
    )

    assert service.request is not None
    assert service.request.use_cache is False
    assert service.request.mode is RetrievalMode.HYBRID_RERANK
    assert service.request.query == question.question
    assert metrics["faithfulness"]["score"] == 0.9
    assert metrics["context_recall"]["score"] == 0.8
    assert metrics["retrieval"]["gold_span_exact_recall_at_5"] == 1.0
    assert writer.saved is not None
    assert writer.saved["question_id"] == question.question_id
    assert writer.saved["ranked_evidence"][0]["chunk_id"] == (
        "11111111-1111-4111-8111-111111111111"
    )


@pytest.mark.asyncio
async def test_refusal_skips_faithfulness_but_keeps_answerable_context_recall() -> None:
    dataset, _digest = load_golden_dataset(DATASET_PATH)
    question = next(item for item in dataset.questions if item.answerable)
    service = FakeRagService(question, refused=True)
    writer = FakeWriter()
    faithfulness = FakeFaithfulness()
    context_recall = FakeContextRecall()
    evaluator = RagasEvaluator(faithfulness, context_recall)

    metrics = await evaluate_question(
        question=question,
        repo_id=dataset.repo.repo_id,
        repo_record=_repo_record(),
        mode=RetrievalMode.HYBRID_RERANK,
        top_k=8,
        generation_timeout_seconds=1.0,
        rag_service=service,
        judge=evaluator,
        writer=writer,
    )

    assert metrics["refused"] is True
    assert metrics["faithfulness"] == {"score": None, "reason": "generation_refused"}
    assert metrics["context_recall"]["score"] == 0.8
    assert faithfulness.calls == 0
    assert context_recall.calls == 1


@pytest.mark.asyncio
async def test_unanswerable_question_marks_reference_metric_not_applicable() -> None:
    dataset, _digest = load_golden_dataset(DATASET_PATH)
    question = next(item for item in dataset.questions if not item.answerable)
    service = FakeRagService(question, refused=True)
    evaluator = RagasEvaluator(FakeFaithfulness(), FakeContextRecall())
    writer = FakeWriter()

    metrics = await evaluate_question(
        question=question,
        repo_id=dataset.repo.repo_id,
        repo_record=_repo_record(),
        mode=RetrievalMode.DENSE,
        top_k=8,
        generation_timeout_seconds=1.0,
        rag_service=service,
        judge=evaluator,
        writer=writer,
    )

    assert metrics["context_recall"] == {
        "score": None,
        "reason": "not_applicable_unanswerable",
    }
    assert metrics["retrieval"]["gold_span_exact_recall_at_5"] is None
