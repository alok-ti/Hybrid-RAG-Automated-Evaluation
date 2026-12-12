"""Typed asynchronous database queries; transaction ownership stays with callers."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import EvalResult, EvalRun, IngestionJob, QueryLog, Repo


async def get_repo(
    session: AsyncSession,
    repo_id: UUID,
    *,
    for_update: bool = False,
) -> Repo | None:
    """Load a repository by its deterministic C3 UUID, optionally locking the row."""
    statement = select(Repo).where(Repo.id == repo_id)
    if for_update:
        statement = statement.with_for_update()
    return cast(Repo | None, await session.scalar(statement))


async def get_repo_by_url(session: AsyncSession, canonical_url: str) -> Repo | None:
    """Load a repository by its normalized URL."""
    result: object = await session.scalar(select(Repo).where(Repo.canonical_url == canonical_url))
    return cast(Repo | None, result)


async def upsert_repo_identity(
    session: AsyncSession,
    *,
    repo_id: UUID,
    canonical_url: str,
    owner: str,
    name: str,
) -> Repo:
    """Insert repository identity or update its URL-derived descriptive fields."""
    repo = await get_repo(session, repo_id, for_update=True)
    if repo is None:
        repo = Repo(
            id=repo_id,
            canonical_url=canonical_url,
            owner=owner,
            name=name,
        )
        session.add(repo)
        await session.flush()
        return repo
    if repo.canonical_url != canonical_url:
        raise ValueError("Repository UUID does not match its canonical URL")
    repo.owner = owner
    repo.name = name
    await session.flush()
    return repo


async def list_repos(session: AsyncSession) -> list[Repo]:
    """Return registered repositories in stable canonical-URL order."""
    result = await session.scalars(select(Repo).order_by(Repo.canonical_url))
    return list(result.all())


async def delete_repo(session: AsyncSession, repo_id: UUID) -> bool:
    """Delete one repository row; database foreign keys cascade owned records."""
    repo = await get_repo(session, repo_id, for_update=True)
    if repo is None:
        return False
    await session.delete(repo)
    await session.flush()
    return True


async def create_ingestion_job(
    session: AsyncSession,
    *,
    repo_id: UUID,
    force_full: bool,
    job_id: UUID | None = None,
) -> IngestionJob:
    """Add a queued ingestion record without committing the caller's transaction."""
    job = IngestionJob(
        id=job_id or uuid4(),
        repo_id=repo_id,
        status="queued",
        force_full=force_full,
    )
    session.add(job)
    await session.flush()
    return job


async def get_ingestion_job(
    session: AsyncSession,
    job_id: UUID,
    *,
    for_update: bool = False,
) -> IngestionJob | None:
    """Load an ingestion job by ID, optionally taking a row lock."""
    statement = select(IngestionJob).where(IngestionJob.id == job_id)
    if for_update:
        statement = statement.with_for_update()
    return cast(IngestionJob | None, await session.scalar(statement))


async def get_active_ingestion_jobs(
    session: AsyncSession,
    repo_id: UUID,
    *,
    for_update: bool = False,
) -> list[IngestionJob]:
    """Return queued/running jobs for one repository in creation order."""
    statement = (
        select(IngestionJob)
        .where(IngestionJob.repo_id == repo_id, IngestionJob.status.in_(("queued", "running")))
        .order_by(IngestionJob.created_at)
    )
    if for_update:
        statement = statement.with_for_update()
    result = await session.scalars(statement)
    return list(result.all())


async def list_stale_active_jobs(
    session: AsyncSession,
    *,
    updated_before: datetime,
    limit: int = 100,
) -> list[IngestionJob]:
    """Return a bounded batch of active jobs with no recent worker heartbeat."""
    result = await session.scalars(
        select(IngestionJob)
        .where(
            IngestionJob.status.in_(("queued", "running")),
            IngestionJob.updated_at < updated_before,
        )
        .order_by(IngestionJob.updated_at)
        .limit(limit)
        .with_for_update(skip_locked=True)
    )
    return list(result.all())


async def mark_ingestion_job_running(
    session: AsyncSession,
    job_id: UUID,
    *,
    now: datetime | None = None,
) -> IngestionJob | None:
    """Transition one queued job to running and retain an existing start time."""
    job = await get_ingestion_job(session, job_id, for_update=True)
    if job is None or job.status != "queued":
        return None
    started = now or datetime.now(UTC)
    job.status = "running"
    job.stage = "cloning"
    job.progress_completed = 0
    job.progress_total = 1
    job.started_at = started
    job.updated_at = started
    await session.flush()
    return job


async def update_ingestion_progress(
    session: AsyncSession,
    job_id: UUID,
    *,
    stage: str,
    completed: int,
    total: int,
    now: datetime | None = None,
) -> bool:
    """Update stage/progress for a running job without managing its transaction."""
    job = await get_ingestion_job(session, job_id, for_update=True)
    if job is None or job.status != "running":
        return False
    updated = now or datetime.now(UTC)
    job.stage = stage
    job.progress_completed = completed
    job.progress_total = total
    job.updated_at = updated
    await session.flush()
    return True


async def mark_ingestion_succeeded(
    session: AsyncSession,
    job_id: UUID,
    *,
    from_sha: str | None,
    to_sha: str,
    embed_model: str,
    chunker_version: str,
    result: dict[str, Any],
    now: datetime | None = None,
) -> tuple[IngestionJob, Repo]:
    """Set job success and repository SHA together in the caller's transaction."""
    job = await get_ingestion_job(session, job_id, for_update=True)
    if job is None:
        raise LookupError("Ingestion job no longer exists")
    if job.status not in {"queued", "running"}:
        raise ValueError("Ingestion job is no longer active")
    repo = await get_repo(session, job.repo_id, for_update=True)
    if repo is None:
        raise LookupError("Ingestion repository no longer exists")
    if len(to_sha) not in {40, 64} or any(char not in "0123456789abcdef" for char in to_sha):
        raise ValueError("Indexed Git revision is invalid")
    if not embed_model or not chunker_version:
        raise ValueError("Indexed model metadata is incomplete")
    completed_at = now or datetime.now(UTC)
    job.status = "succeeded"
    job.stage = "finalizing"
    job.from_sha = from_sha
    job.to_sha = to_sha
    job.progress_completed = 1
    job.progress_total = 1
    job.result = result
    job.error_code = None
    job.error_message = None
    job.finished_at = completed_at
    job.updated_at = completed_at
    repo.last_indexed_sha = to_sha
    repo.embed_model = embed_model
    repo.chunker_version = chunker_version
    repo.updated_at = completed_at
    await session.flush()
    return job, repo


async def mark_ingestion_failed(
    session: AsyncSession,
    job_id: UUID,
    *,
    error_code: str,
    error_message: str,
    now: datetime | None = None,
) -> IngestionJob | None:
    """Set a sanitized terminal failure without changing repository index state."""
    job = await get_ingestion_job(session, job_id, for_update=True)
    if job is None or job.status not in {"queued", "running"}:
        return job
    failed_at = now or datetime.now(UTC)
    job.status = "failed"
    job.error_code = error_code[:64]
    job.error_message = error_message[:255]
    job.finished_at = failed_at
    job.updated_at = failed_at
    await session.flush()
    return job


async def latest_ingestion_job(session: AsyncSession, repo_id: UUID) -> IngestionJob | None:
    """Return the most recently created ingestion job for a repository."""
    result: object = await session.scalar(
        select(IngestionJob)
        .where(IngestionJob.repo_id == repo_id)
        .order_by(IngestionJob.created_at.desc())
        .limit(1)
    )
    return cast(IngestionJob | None, result)


async def list_active_ingestion_jobs_for_repos(
    session: AsyncSession,
) -> list[IngestionJob]:
    """Return active jobs across repositories for API summary decoration."""
    result = await session.scalars(
        select(IngestionJob)
        .where(IngestionJob.status.in_(("queued", "running")))
        .order_by(IngestionJob.created_at.desc())
    )
    return list(result.all())


async def create_query_log(
    session: AsyncSession,
    *,
    query_id: UUID,
    request_id: str,
    repo_id: UUID,
    query_text: str,
    mode: str,
    commit_sha: str,
    outcome: str,
    stage: str | None,
    emitted_characters: int,
    duration_ms: float | None,
    cache_hit: bool,
) -> QueryLog:
    """Insert one query-log row without committing the caller's transaction."""
    record = QueryLog(
        query_id=query_id,
        request_id=request_id[:64],
        repo_id=repo_id,
        query_text=query_text,
        mode=mode,
        commit_sha=commit_sha,
        outcome=outcome,
        stage=stage,
        emitted_characters=emitted_characters,
        duration_ms=duration_ms,
        cache_hit=cache_hit,
    )
    session.add(record)
    await session.flush()
    return record


async def get_query_log_by_query_id(session: AsyncSession, query_id: UUID) -> QueryLog | None:
    """Find a query-log record for the public query ID."""
    result: object = await session.scalar(select(QueryLog).where(QueryLog.query_id == query_id))
    return cast(QueryLog | None, result)


async def set_query_feedback(
    session: AsyncSession,
    query_id: UUID,
    *,
    helpful: bool,
    comment: str | None,
) -> QueryLog | None:
    """Store one feedback submission on its originating query record."""
    record = await get_query_log_by_query_id(session, query_id)
    if record is None:
        return None
    record.feedback_helpful = helpful
    record.feedback_comment = comment
    record.updated_at = datetime.now(UTC)
    await session.flush()
    return record


async def create_eval_run(
    session: AsyncSession,
    *,
    repo_id: UUID,
    dataset_name: str,
    config: dict[str, Any],
    dataset_sha256: str | None = None,
    run_id: UUID | None = None,
) -> EvalRun:
    """Create a queued evaluation-run record without committing."""
    run = EvalRun(
        id=run_id or uuid4(),
        repo_id=repo_id,
        status="queued",
        dataset_name=dataset_name,
        dataset_sha256=dataset_sha256,
        config=config,
    )
    session.add(run)
    await session.flush()
    return run


async def get_eval_run(
    session: AsyncSession,
    run_id: UUID,
    *,
    for_update: bool = False,
) -> EvalRun | None:
    """Load one evaluation run, optionally taking a row lock."""
    statement = select(EvalRun).where(EvalRun.id == run_id)
    if for_update:
        statement = statement.with_for_update()
    return cast(EvalRun | None, await session.scalar(statement))


async def list_eval_runs(
    session: AsyncSession,
    *,
    repo_id: UUID | None = None,
    limit: int = 50,
) -> list[EvalRun]:
    """Return a bounded newest-first evaluation history, optionally for one repository."""
    if isinstance(limit, bool) or not 1 <= limit <= 100:
        raise ValueError("evaluation history limit must be between 1 and 100")
    statement = select(EvalRun).order_by(EvalRun.created_at.desc(), EvalRun.id.desc()).limit(limit)
    if repo_id is not None:
        statement = statement.where(EvalRun.repo_id == repo_id)
    result = await session.scalars(statement)
    return list(result.all())


async def list_eval_results(session: AsyncSession, run_id: UUID) -> list[EvalResult]:
    """Return per-question evaluation rows in stable insertion-independent order."""
    result = await session.scalars(
        select(EvalResult).where(EvalResult.eval_run_id == run_id).order_by(EvalResult.question_id)
    )
    return list(result.all())


async def list_stale_active_eval_runs(
    session: AsyncSession,
    *,
    updated_before: datetime,
    limit: int = 100,
) -> list[EvalRun]:
    """Return a bounded batch of active runs with no recent progress heartbeat."""
    result = await session.scalars(
        select(EvalRun)
        .where(
            EvalRun.status.in_(("queued", "running")),
            EvalRun.updated_at < updated_before,
        )
        .order_by(EvalRun.updated_at)
        .limit(limit)
        .with_for_update(skip_locked=True)
    )
    return list(result.all())


async def mark_eval_run_running(
    session: AsyncSession,
    run_id: UUID,
    *,
    total: int,
    now: datetime | None = None,
) -> EvalRun | None:
    """Transition a queued evaluation run to running and initialize progress."""
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise ValueError("evaluation progress total must be a positive integer")
    run = await get_eval_run(session, run_id, for_update=True)
    if run is None or run.status != "queued":
        return None
    started = now or datetime.now(UTC)
    run.status = "running"
    run.progress_completed = 0
    run.progress_total = total
    run.summary = None
    run.error_code = None
    run.error_message = None
    run.started_at = started
    run.updated_at = started
    await session.flush()
    return run


async def update_eval_run_progress(
    session: AsyncSession,
    run_id: UUID,
    *,
    completed: int,
    total: int,
    now: datetime | None = None,
) -> bool:
    """Refresh the progress heartbeat for one running evaluation."""
    if (
        isinstance(completed, bool)
        or not isinstance(completed, int)
        or isinstance(total, bool)
        or not isinstance(total, int)
        or completed < 0
        or total < 1
        or completed > total
    ):
        raise ValueError("evaluation progress values are invalid")
    run = await get_eval_run(session, run_id, for_update=True)
    if run is None or run.status != "running":
        return False
    run.progress_completed = completed
    run.progress_total = total
    run.updated_at = now or datetime.now(UTC)
    await session.flush()
    return True


async def mark_eval_run_succeeded(
    session: AsyncSession,
    run_id: UUID,
    *,
    summary: dict[str, Any],
    now: datetime | None = None,
) -> EvalRun:
    """Persist the aggregate summary and successful terminal state atomically."""
    run = await get_eval_run(session, run_id, for_update=True)
    if run is None:
        raise LookupError("Evaluation run no longer exists")
    if run.status != "running":
        raise ValueError("Evaluation run is no longer active")
    if run.progress_total < 1 or run.progress_completed != run.progress_total:
        raise ValueError("Evaluation run cannot succeed before all questions are complete")
    completed_at = now or datetime.now(UTC)
    run.status = "succeeded"
    run.summary = summary
    run.error_code = None
    run.error_message = None
    run.finished_at = completed_at
    run.updated_at = completed_at
    await session.flush()
    return run


async def mark_eval_run_failed(
    session: AsyncSession,
    run_id: UUID,
    *,
    error_code: str,
    error_message: str,
    now: datetime | None = None,
) -> EvalRun | None:
    """Set a sanitized evaluation failure without changing already stored results."""
    run = await get_eval_run(session, run_id, for_update=True)
    if run is None or run.status not in {"queued", "running"}:
        return run
    failed_at = now or datetime.now(UTC)
    run.status = "failed"
    run.error_code = error_code[:64]
    run.error_message = error_message[:255]
    run.finished_at = failed_at
    run.updated_at = failed_at
    await session.flush()
    return run


async def create_eval_result(
    session: AsyncSession,
    *,
    eval_run_id: UUID,
    question_id: str,
    answerable: bool,
    metrics: dict[str, Any],
    ranked_evidence: list[dict[str, Any]],
) -> EvalResult:
    """Create one per-question evaluation result without committing."""
    result = EvalResult(
        eval_run_id=eval_run_id,
        question_id=question_id,
        answerable=answerable,
        metrics=metrics,
        ranked_evidence=ranked_evidence,
    )
    session.add(result)
    await session.flush()
    return result
