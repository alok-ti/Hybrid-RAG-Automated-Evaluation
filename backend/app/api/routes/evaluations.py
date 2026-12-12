"""Authenticated enqueue and polling APIs for immutable golden-dataset evaluations."""

from __future__ import annotations

import asyncio
from typing import cast
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.enums import RetrievalMode
from app.core.errors import (
    AppError,
    BadRequestError,
    ConflictError,
    NotFoundError,
    QueueUnavailableError,
)
from app.core.logging import get_logger
from app.core.rate_limit import enforce_evaluation_rate_limit
from app.core.security import require_api_key
from app.db.models import EvalResult, EvalRun, Repo
from app.db.repositories import (
    create_eval_run,
    get_eval_run,
    get_repo,
    list_eval_results,
    list_eval_runs,
    mark_eval_run_failed,
)
from app.evaluation.dataset import (
    DatasetValidationError,
    GoldenDataset,
    load_golden_dataset,
    validate_fixture_spans,
)
from app.ingestion.queue import ArqEnqueueClient
from app.schemas.evaluation import (
    EvalResultResponse,
    EvalRunAccepted,
    EvalRunCreate,
    EvalRunListResponse,
    EvalRunResponse,
    EvaluationStatus,
)

logger = get_logger(__name__)
router = APIRouter(tags=["evaluation"], dependencies=[Depends(require_api_key)])


@router.post(
    "/evals",
    response_model=EvalRunAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(enforce_evaluation_rate_limit)],
)
async def enqueue_evaluation(payload: EvalRunCreate, request: Request) -> EvalRunAccepted:
    """Queue a fixed-dataset run only against its exact indexed Git commit."""
    settings = cast(Settings, request.app.state.settings)
    session_factory = cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)
    try:
        dataset, dataset_sha256 = load_golden_dataset(settings.EVAL_DATASET_PATH)
    except (DatasetValidationError, OSError) as exc:
        logger.error("evaluation_dataset_invalid", error_type=type(exc).__name__)
        raise AppError(
            "The configured evaluation dataset is invalid",
            code="evaluation_dataset_invalid",
            http_status=500,
        ) from exc

    async with session_factory() as session:
        repo = await get_repo(session, payload.repo_id)
    if repo is None:
        raise NotFoundError("Repository is not registered")
    _validate_repo_pin(repo, dataset)
    if payload.mode is RetrievalMode.HYBRID_RERANK and not settings.RERANKER_ENABLED:
        raise BadRequestError("hybrid-rerank evaluation requires the configured reranker")

    repository_path = settings.REPOS_DIR / str(payload.repo_id)
    try:
        await asyncio.to_thread(validate_fixture_spans, dataset, repository_path)
    except (DatasetValidationError, OSError, ValueError) as exc:
        logger.error(
            "evaluation_fixture_validation_failed",
            repo_id=str(payload.repo_id),
            error_type=type(exc).__name__,
        )
        raise ConflictError("The pinned evaluation source is unavailable or invalid") from exc

    questions = [question for question in dataset.questions if question.split == payload.split]
    if not questions:
        raise ConflictError("The fixed dataset contains no questions for this split")

    run_id = uuid4()
    mode = payload.mode
    prompt = getattr(request.app.state, "answer_prompt", None)
    config: dict[str, object] = {
        "dataset_id": dataset.dataset_id,
        "dataset_sha256": dataset_sha256,
        "commit_sha": dataset.repo.commit_sha,
        "split": payload.split,
        "mode": mode.value,
        "question_count": len(questions),
        "question_ids": [question.question_id for question in questions],
        "generation_model": settings.LLM_MODEL,
        "judge_model": settings.JUDGE_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL,
        "embedding_dimension": settings.EMBEDDING_DIM,
        "reranker_provider": settings.RERANKER_PROVIDER
        if mode is RetrievalMode.HYBRID_RERANK
        else "none",
        "reranker_model": settings.RERANKER_MODEL
        if mode is RetrievalMode.HYBRID_RERANK
        else "none",
        "retrieve_k": settings.RETRIEVE_K,
        "final_k": settings.FINAL_K,
        "prompt_version": getattr(prompt, "prompt_version", None),
        "judge_timeout_seconds": settings.JUDGE_TIMEOUT_SECONDS,
        "question_timeout_seconds": settings.EVAL_QUESTION_TIMEOUT_SECONDS,
    }
    try:
        async with session_factory() as session, session.begin():
            run = await create_eval_run(
                session,
                repo_id=payload.repo_id,
                dataset_name=dataset.dataset_id,
                dataset_sha256=dataset_sha256,
                config=config,
                run_id=run_id,
            )
    except Exception as exc:
        logger.error(
            "evaluation_run_create_failed",
            repo_id=str(payload.repo_id),
            run_id=str(run_id),
            error_type=type(exc).__name__,
        )
        raise AppError(
            "The evaluation run could not be created", code="evaluation_create_failed"
        ) from exc

    arq = cast(ArqEnqueueClient, request.app.state.arq_pool)
    try:
        queued = await arq.enqueue_job(
            "run_evaluation",
            str(run_id),
            _job_id=str(run_id),
            _queue_name=settings.ARQ_QUEUE_NAME,
            _expires=settings.EVAL_RUN_TIMEOUT_SECONDS * 2,
        )
    except Exception as exc:
        logger.error(
            "evaluation_arq_enqueue_failed",
            run_id=str(run_id),
            error_type=type(exc).__name__,
        )
        await _mark_enqueue_failure(session_factory, run_id)
        raise QueueUnavailableError("The evaluation run could not be queued") from exc
    if queued is None:
        await _mark_enqueue_failure(session_factory, run_id)
        raise QueueUnavailableError("The evaluation run could not be queued")

    return EvalRunAccepted(run_id=run.id, repo_id=run.repo_id)


@router.get("/evals", response_model=EvalRunListResponse)
async def list_evaluation_history(
    request: Request,
    repo_id: UUID | None = None,
    limit: int = Query(default=50, ge=1, le=100),
) -> EvalRunListResponse:
    """Return a bounded newest-first evaluation history with summaries only."""
    session_factory = cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)
    async with session_factory() as session:
        runs = await list_eval_runs(session, repo_id=repo_id, limit=limit)
    return EvalRunListResponse(runs=[_run_response(run, [], include_results=False) for run in runs])


@router.get("/evals/{run_id}", response_model=EvalRunResponse)
async def poll_evaluation(run_id: UUID, request: Request) -> EvalRunResponse:
    """Return durable run progress, summary, failures, and stored question results."""
    session_factory = cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)
    async with session_factory() as session:
        run = await get_eval_run(session, run_id)
        if run is None:
            raise NotFoundError("Evaluation run was not found")
        results = await list_eval_results(session, run_id)
    return _run_response(run, results)


def _validate_repo_pin(repo: Repo, dataset: GoldenDataset) -> None:
    """Refuse to evaluate a mutable checkout or a different repository identity."""
    if repo.canonical_url != dataset.repo.url:
        raise ConflictError("The repository does not match the fixed evaluation dataset")
    if repo.last_indexed_sha is None:
        raise ConflictError("The pinned evaluation repository has not been indexed")
    if repo.last_indexed_sha != dataset.repo.commit_sha:
        raise ConflictError("The repository must be fully indexed at the dataset's pinned commit")


def _result_response(result: EvalResult) -> EvalResultResponse:
    """Convert a relational result row to the strict public response schema."""
    return EvalResultResponse(
        question_id=result.question_id,
        answerable=result.answerable,
        metrics=result.metrics,
        ranked_evidence=result.ranked_evidence,
        created_at=result.created_at,
        updated_at=result.updated_at,
    )


def _run_response(
    run: EvalRun,
    results: list[EvalResult],
    *,
    include_results: bool = True,
) -> EvalRunResponse:
    """Build a response with results in the originally requested split order."""
    question_ids = run.config.get("question_ids")
    if isinstance(question_ids, list) and all(isinstance(value, str) for value in question_ids):
        order = {question_id: index for index, question_id in enumerate(question_ids)}
        results.sort(key=lambda result: order.get(result.question_id, len(order)))
    return EvalRunResponse(
        run_id=run.id,
        repo_id=run.repo_id,
        status=cast(EvaluationStatus, run.status),
        dataset_name=run.dataset_name,
        dataset_sha256=run.dataset_sha256,
        config=run.config,
        progress_completed=run.progress_completed,
        progress_total=run.progress_total,
        summary=run.summary,
        error_code=run.error_code,
        error_message=run.error_message,
        started_at=run.started_at,
        finished_at=run.finished_at,
        created_at=run.created_at,
        updated_at=run.updated_at,
        results=[_result_response(result) for result in results] if include_results else None,
    )


async def _mark_enqueue_failure(
    session_factory: async_sessionmaker[AsyncSession], run_id: UUID
) -> None:
    """Mark the committed row as failed when ARQ does not accept its job."""
    try:
        async with session_factory() as session, session.begin():
            await mark_eval_run_failed(
                session,
                run_id,
                error_code="queue_unavailable",
                error_message="The evaluation run could not be queued.",
            )
    except Exception as exc:
        logger.error(
            "evaluation_queue_failure_state_write_failed",
            run_id=str(run_id),
            error_type=type(exc).__name__,
        )
