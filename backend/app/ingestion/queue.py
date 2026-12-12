"""Race-safe durable enqueueing for repository ingestion jobs."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.errors import ConflictError, QueueUnavailableError
from app.core.logging import get_logger
from app.db.ingestion_lock import RedisIngestionLock, RedisLockClient
from app.db.repositories import (
    create_ingestion_job,
    get_active_ingestion_jobs,
    mark_ingestion_failed,
    upsert_repo_identity,
)
from app.ingestion.url_validator import parse_github_url

logger = get_logger(__name__)


class ArqEnqueueClient(Protocol):
    """ARQ enqueue interface used by the API and deterministic unit tests."""

    async def enqueue_job(
        self,
        function: str,
        *args: Any,
        _job_id: str | None = None,
        _queue_name: str | None = None,
        _expires: int | float | None = None,
        **kwargs: Any,
    ) -> object | None: ...


async def enqueue_ingestion_job(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    redis: RedisLockClient,
    arq: ArqEnqueueClient,
    settings: Settings,
    url: str,
    force_full: bool,
) -> tuple[UUID, UUID]:
    """Create a repo/job transaction and enqueue one owner-token ARQ task.

    Redis ``SET NX`` is the concurrency authority. Existing active database
    rows without the lease are recovered as interrupted before a new row is
    inserted; the partial unique index is a final consistency guard.
    """
    repository = parse_github_url(url)
    repo_id = UUID(repository.repo_id)
    job_id = uuid4()
    owner_token = str(job_id)
    lock = RedisIngestionLock(redis)
    acquired = await lock.acquire(
        repository.repo_id,
        owner_token,
        ttl_seconds=settings.INGEST_LOCK_TTL_SECONDS,
    )
    if not acquired:
        raise ConflictError("An ingestion job is already queued or running for this repository")

    enqueued = False
    try:
        async with session_factory() as session, session.begin():
            active_jobs = await get_active_ingestion_jobs(session, repo_id, for_update=True)
            recovered_at = datetime.now(UTC)
            for active_job in active_jobs:
                await mark_ingestion_failed(
                    session,
                    active_job.id,
                    error_code="worker_recovered",
                    error_message="Previous ingestion lease expired before the job completed.",
                    now=recovered_at,
                )
            await upsert_repo_identity(
                session,
                repo_id=repo_id,
                canonical_url=repository.canonical_url,
                owner=repository.owner,
                name=repository.name,
            )
            await create_ingestion_job(
                session,
                repo_id=repo_id,
                force_full=force_full,
                job_id=job_id,
            )

        try:
            arq_job = await arq.enqueue_job(
                "run_ingestion",
                str(job_id),
                _job_id=owner_token,
                _queue_name=settings.ARQ_QUEUE_NAME,
                _expires=settings.INGEST_JOB_TIMEOUT_SECONDS * 2,
            )
        except Exception as exc:
            logger.error(
                "ingestion_arq_enqueue_failed",
                repo_id=repository.repo_id,
                job_id=owner_token,
                error_type=type(exc).__name__,
            )
            await _mark_enqueue_failure(session_factory, job_id)
            raise QueueUnavailableError("The ingestion job could not be queued") from exc
        if arq_job is None:
            await _mark_enqueue_failure(session_factory, job_id)
            raise QueueUnavailableError("The ingestion job could not be queued")
        enqueued = True
        return job_id, repo_id
    finally:
        if not enqueued:
            await lock.release(repository.repo_id, owner_token)


async def _mark_enqueue_failure(
    session_factory: async_sessionmaker[AsyncSession], job_id: UUID
) -> None:
    """Store a sanitized terminal error when ARQ rejected a committed job."""
    async with session_factory() as session, session.begin():
        await mark_ingestion_failed(
            session,
            job_id,
            error_code="queue_unavailable",
            error_message="The ingestion job could not be queued.",
        )
