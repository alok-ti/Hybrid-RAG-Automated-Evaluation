"""ARQ task and lazily loaded production dependencies for Phase 7 evaluations."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.enums import RetrievalMode
from app.core.errors import AppError
from app.core.logging import get_logger
from app.db.pg_registry import PgRepoRegistry
from app.db.repositories import (
    create_eval_result,
    get_eval_run,
    get_repo,
    list_stale_active_eval_runs,
    mark_eval_run_failed,
    mark_eval_run_running,
    mark_eval_run_succeeded,
    update_eval_run_progress,
)
from app.evaluation.dataset import (
    DatasetValidationError,
    GoldenQuestion,
    canonical_dataset_sha256,
    load_golden_dataset,
    validate_fixture_spans,
)
from app.evaluation.ragas_judge import RagasEvaluator, create_ragas_evaluator
from app.evaluation.runner import evaluate_question, summarize_question_metrics
from app.generation.service import RAGService
from app.ingestion.embedder import Embedder
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.dense_search import DenseSearcher
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.pipeline import RetrievalPipeline
from app.retrieval.query_rewriter import OpenAIHistoryCondensor
from app.retrieval.reranker import Reranker

logger = get_logger(__name__)


class EvaluationRuntime:
    """Long-lived worker resources shared across requested evaluation runs."""

    def __init__(self, rag_service: RAGService, judge: RagasEvaluator) -> None:
        self.rag_service = rag_service
        self.judge = judge


class _DatabaseQuestionWriter:
    """Commit one question result and its progress heartbeat in the same transaction."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        run_id: UUID,
        *,
        progress_total: int,
        completed: int = 0,
    ) -> None:
        if progress_total < 1 or not 0 <= completed <= progress_total:
            raise ValueError("evaluation progress is invalid")
        self.session_factory = session_factory
        self.run_id = run_id
        self.progress_total = progress_total
        self.completed = completed

    async def save_result(
        self,
        *,
        question_id: str,
        answerable: bool,
        metrics: dict[str, Any],
        ranked_evidence: list[dict[str, Any]],
    ) -> None:
        """Insert the durable result and update completed count/heartbeat atomically."""
        next_completed = self.completed + 1
        async with self.session_factory() as session, session.begin():
            await create_eval_result(
                session,
                eval_run_id=self.run_id,
                question_id=question_id,
                answerable=answerable,
                metrics=metrics,
                ranked_evidence=ranked_evidence,
            )
            updated = await update_eval_run_progress(
                session,
                self.run_id,
                completed=next_completed,
                total=self.progress_total,
                now=datetime.now(UTC),
            )
            if not updated:
                raise RuntimeError("Evaluation run stopped before result persistence")
        self.completed = next_completed


async def run_evaluation(ctx: dict[str, Any], run_id: str) -> dict[str, object]:
    """Validate, generate, judge, and durably persist one fixed-dataset run."""
    try:
        selected_run_id = UUID(run_id)
    except (ValueError, TypeError) as exc:
        raise ValueError("ARQ evaluation argument must be a UUID") from exc

    settings = _context_value(ctx, "settings", Settings)
    session_factory = _context_value(ctx, "session_factory", async_sessionmaker)
    try:
        async with session_factory() as session:
            run = await get_eval_run(session, selected_run_id)
            if run is None or run.status != "queued":
                return {"status": "ignored"}
            repo_id = run.repo_id
            config = dict(run.config)
            repo = await get_repo(session, repo_id)
        if repo is None:
            raise LookupError("Evaluation repository no longer exists")

        dataset, dataset_sha256 = load_golden_dataset(settings.EVAL_DATASET_PATH)
        if (
            run.dataset_name != dataset.dataset_id
            or run.dataset_sha256 != dataset_sha256
            or config.get("dataset_id") != dataset.dataset_id
            or config.get("dataset_sha256") != dataset_sha256
            or canonical_dataset_sha256(dataset) != dataset_sha256
        ):
            raise DatasetValidationError("evaluation dataset identity changed after enqueue")
        if repo.canonical_url != dataset.repo.url:
            raise DatasetValidationError("registered repository identity differs from the dataset")
        if repo.last_indexed_sha != dataset.repo.commit_sha:
            raise DatasetValidationError("repository index is not at the dataset's pinned commit")
        await asyncio.to_thread(
            validate_fixture_spans,
            dataset,
            settings.REPOS_DIR / str(repo_id),
        )

        split = config.get("split")
        mode_text = config.get("mode")
        if split not in {"dev", "test"} or not isinstance(mode_text, str):
            raise ValueError("persisted evaluation configuration is invalid")
        mode = RetrievalMode(mode_text)
        questions = [question for question in dataset.questions if question.split == split]
        question_ids = config.get("question_ids")
        expected_question_ids = [question.question_id for question in questions]
        if question_ids != expected_question_ids or config.get("question_count") != len(questions):
            raise DatasetValidationError("persisted evaluation question membership is invalid")
        if mode is RetrievalMode.HYBRID_RERANK and not settings.RERANKER_ENABLED:
            raise ValueError("hybrid-rerank evaluation requires the configured reranker")
        if any(not question.reviewed for question in questions):
            logger.warning(
                "evaluation_dataset_manual_review_required",
                run_id=str(selected_run_id),
                dataset_id=dataset.dataset_id,
                unreviewed_count=sum(not question.reviewed for question in questions),
                total_questions=len(questions),
            )

        async with session_factory() as session, session.begin():
            started_run = await mark_eval_run_running(
                session,
                selected_run_id,
                total=len(questions),
            )
            if started_run is None:
                return {"status": "ignored"}

        repo_registry = _context_value(ctx, "repo_registry", PgRepoRegistry)
        repo_record = await repo_registry.get(str(repo_id))
        if (
            repo_record is None
            or repo_record.canonical_url != dataset.repo.url
            or repo_record.last_indexed_sha != dataset.repo.commit_sha
        ):
            raise DatasetValidationError(
                "repository registry is not at the dataset's pinned commit"
            )

        runtime = await _evaluation_runtime(ctx)
        top_k = config.get("final_k", settings.FINAL_K)
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
            or top_k > settings.RETRIEVE_K
        ):
            raise ValueError("persisted evaluation result limit is invalid")
        writer = _DatabaseQuestionWriter(
            session_factory,
            selected_run_id,
            progress_total=len(questions),
        )
        metrics_by_question: list[tuple[GoldenQuestion, dict[str, Any]]] = []
        for question in questions:
            metrics = await evaluate_question(
                question=question,
                repo_id=str(repo_id),
                repo_record=repo_record,
                mode=mode,
                top_k=top_k,
                generation_timeout_seconds=settings.EVAL_GENERATION_TIMEOUT_SECONDS,
                rag_service=runtime.rag_service,
                judge=runtime.judge,
                writer=writer,
            )
            metrics_by_question.append((question, metrics))

        summary = summarize_question_metrics(
            metrics_by_question=metrics_by_question,
            dataset_id=dataset.dataset_id,
            dataset_sha256=dataset_sha256,
            commit_sha=dataset.repo.commit_sha,
            split=split,
            mode=mode,
        )
        async with session_factory() as session, session.begin():
            await mark_eval_run_succeeded(session, selected_run_id, summary=summary)
        logger.info(
            "evaluation_run_succeeded",
            run_id=str(selected_run_id),
            repo_id=str(repo_id),
            split=split,
            mode=mode.value,
            question_count=len(questions),
            dataset_sha256=dataset_sha256,
        )
        return {"status": "succeeded", "run_id": str(selected_run_id), "summary": summary}
    except asyncio.CancelledError:
        await _fail_eval_run(
            session_factory,
            selected_run_id,
            error_code="worker_cancelled",
            error_message="The evaluation worker stopped before completion.",
        )
        raise
    except Exception as exc:
        error_code = exc.code if isinstance(exc, AppError) else "evaluation_failed"
        await _fail_eval_run(
            session_factory,
            selected_run_id,
            error_code=error_code,
            error_message="Evaluation failed. Check server logs for the recorded run ID.",
        )
        logger.error(
            "evaluation_run_failed",
            run_id=str(selected_run_id),
            error_type=type(exc).__name__,
            error_code=error_code,
        )
        return {"status": "failed", "run_id": str(selected_run_id), "error_code": error_code}


async def recover_stuck_evaluations(ctx: dict[str, Any]) -> int:
    """Fail queued/running evaluations without an updated heartbeat beyond the limit."""
    settings = _context_value(ctx, "settings", Settings)
    session_factory = _context_value(ctx, "session_factory", async_sessionmaker)
    cutoff = datetime.now(UTC) - timedelta(seconds=settings.EVAL_RUN_STUCK_SECONDS)
    recovered = 0
    async with session_factory() as session, session.begin():
        stale_runs = await list_stale_active_eval_runs(session, updated_before=cutoff)
        for run in stale_runs:
            failed = await mark_eval_run_failed(
                session,
                run.id,
                error_code="worker_stuck",
                error_message="The evaluation worker stopped reporting progress.",
                now=datetime.now(UTC),
            )
            if failed is not None and failed.status == "failed":
                recovered += 1
    if recovered:
        logger.warning("stuck_evaluation_runs_recovered", recovered_count=recovered)
    return recovered


async def _evaluation_runtime(ctx: dict[str, Any]) -> EvaluationRuntime:
    """Lazily construct shared retrieval, generation, and RAGAS judge dependencies."""
    existing = ctx.get("evaluation_runtime")
    if isinstance(existing, EvaluationRuntime):
        return existing

    settings = _context_value(ctx, "settings", Settings)
    resources = _context_value(ctx, "resources", AsyncExitStack)
    embedder = _context_value(ctx, "embedder", Embedder)
    repo_registry = _context_value(ctx, "repo_registry", PgRepoRegistry)
    qdrant = ctx.get("qdrant")
    if qdrant is None:
        raise RuntimeError("ARQ worker context is missing qdrant")

    from app.clients.llm import OpenAICompatibleClient
    from app.generation.guardrails import GuardrailPolicy
    from app.generation.prompts import load_answer_prompt
    from app.ingestion.indexer import collection_name_for_model

    reranker = await Reranker.from_settings(settings)
    resources.push_async_callback(reranker.aclose)
    condensor = (
        OpenAIHistoryCondensor.from_settings(settings) if settings.QUERY_REWRITE_LLM else None
    )
    if condensor is not None:
        resources.push_async_callback(condensor.aclose)
    llm_client = OpenAICompatibleClient.from_settings(settings)
    resources.push_async_callback(llm_client.aclose)

    collection_name = collection_name_for_model(settings.EMBEDDING_MODEL, settings.EMBEDDING_DIM)
    dense_searcher = DenseSearcher(
        qdrant,
        collection_name,
        default_limit=settings.RETRIEVE_K,
        exact_search=True,
    )
    hybrid_searcher = HybridSearcher(
        qdrant,
        collection_name,
        retrieve_k=settings.RETRIEVE_K,
        exact_search=True,
    )
    retriever = RetrievalPipeline(
        embedder=embedder,
        dense_searcher=dense_searcher,
        hybrid_searcher=hybrid_searcher,
        reranker=reranker,
        retrieve_k=settings.RETRIEVE_K,
        final_k=settings.FINAL_K,
        query_rewrite_enabled=settings.QUERY_REWRITE_LLM,
        condensor=condensor,
    )
    context_builder = ContextBuilder(
        token_counter=embedder.token_counter.count,
        max_tokens=settings.CONTEXT_MAX_TOKENS,
    )
    rag_service = RAGService(
        settings=settings,
        registry=repo_registry,
        retriever=retriever,
        context_builder=context_builder,
        prompt=load_answer_prompt("answer_v1"),
        llm=llm_client,
        guardrail=GuardrailPolicy.from_file(settings.GUARDRAIL_CALIBRATION_PATH),
    )
    judge, judge_client = create_ragas_evaluator(settings)
    resources.push_async_callback(judge_client.close)
    runtime = EvaluationRuntime(rag_service, judge)
    ctx["evaluation_runtime"] = runtime
    return runtime


async def _fail_eval_run(
    session_factory: async_sessionmaker[AsyncSession],
    run_id: UUID,
    *,
    error_code: str,
    error_message: str,
) -> None:
    """Persist a sanitized failure state in its own transaction."""
    try:
        async with session_factory() as session, session.begin():
            await mark_eval_run_failed(
                session,
                run_id,
                error_code=error_code,
                error_message=error_message,
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.error(
            "evaluation_failure_state_write_failed",
            run_id=str(run_id),
            error_type=type(exc).__name__,
        )


def _context_value(ctx: dict[str, Any], key: str, expected_type: type[Any]) -> Any:
    """Validate worker lifecycle dependencies before calling the database or APIs."""
    value = ctx.get(key)
    if value is None or not isinstance(value, expected_type):
        raise RuntimeError(f"ARQ worker context is missing {key}")
    return value
