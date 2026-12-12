"""ARQ worker lifecycle, ingestion task, rate-limited progress, and crash recovery."""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import AsyncExitStack, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar
from uuid import UUID

from arq.connections import RedisSettings
from arq.cron import cron
from arq.worker import func
from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.cache.semantic import SemanticAnswerCache
from app.clients.qdrant import create_qdrant_client
from app.clients.redis import create_redis_client
from app.core.config import Settings, get_settings
from app.core.enums import JobStage
from app.core.errors import AppError
from app.core.logging import configure_logging, get_logger
from app.db.ingestion_lock import RedisIngestionLock
from app.db.legacy_import import import_legacy_registry
from app.db.models import IngestionJob
from app.db.pg_registry import PgRepoRegistry
from app.db.repositories import (
    get_ingestion_job,
    get_repo,
    list_stale_active_jobs,
    mark_ingestion_failed,
    mark_ingestion_job_running,
    mark_ingestion_succeeded,
    update_ingestion_progress,
)
from app.db.session import create_engine, create_worker_session_factory
from app.evaluation.worker import recover_stuck_evaluations, run_evaluation
from app.ingestion.chunker import CHUNKER_VERSION
from app.ingestion.embedder import Embedder
from app.ingestion.git_loader import GitLoader
from app.ingestion.indexer import QdrantIndexer
from app.ingestion.pipeline import IndexResult, IngestionPipeline

logger = get_logger(__name__)
PROGRESS_WRITE_INTERVAL_SECONDS = 1.0


class RateLimitedProgressWriter:
    """Persist job progress at most once per second, retaining the latest state."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        job_id: UUID,
        *,
        interval_seconds: float = PROGRESS_WRITE_INTERVAL_SECONDS,
    ) -> None:
        if interval_seconds < PROGRESS_WRITE_INTERVAL_SECONDS:
            raise ValueError("progress write interval must be at least one second")
        self.session_factory = session_factory
        self.job_id = job_id
        self.interval_seconds = interval_seconds
        self._last_write: float | None = None
        self._pending: tuple[str, int, int] = (JobStage.CLONING.value, 0, 1)
        self._lock = asyncio.Lock()

    async def update(self, stage: JobStage, completed: int, total: int) -> None:
        """Retain a new progress value and write it if the minimum interval elapsed."""
        if completed < 0 or total < 0:
            raise ValueError("job progress values must be non-negative")
        async with self._lock:
            self._pending = (stage.value, completed, total)
            await self._flush_locked()

    async def heartbeat(self) -> None:
        """Refresh the job heartbeat without bypassing the one-second write limit."""
        async with self._lock:
            await self._flush_locked()

    async def _flush_locked(self) -> None:
        now_monotonic = time.monotonic()
        if (
            self._last_write is not None
            and now_monotonic - self._last_write < self.interval_seconds
        ):
            return
        stage, completed, total = self._pending
        async with self.session_factory() as session, session.begin():
            written = await update_ingestion_progress(
                session,
                self.job_id,
                stage=stage,
                completed=completed,
                total=total,
                now=datetime.now(UTC),
            )
        if written:
            self._last_write = now_monotonic


async def worker_startup(ctx: dict[str, Any]) -> None:
    """Create worker-owned database, Qdrant, Redis, and embedding resources once."""
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)
    resources = AsyncExitStack()
    await resources.__aenter__()
    try:
        engine = create_engine(settings)
        resources.push_async_callback(engine.dispose)
        session_factory = create_worker_session_factory(engine)
        await import_legacy_registry(session_factory, settings.DATA_DIR / "repo_registry.json")

        qdrant = create_qdrant_client(settings)
        resources.push_async_callback(qdrant.close)
        redis = create_redis_client(settings)
        resources.push_async_callback(redis.aclose)
        embedder = await Embedder.from_settings(settings)
        answer_cache = (
            SemanticAnswerCache(
                redis,
                embedding_dimension=settings.EMBEDDING_DIM,
                ttl_seconds=settings.SEMANTIC_CACHE_TTL_SECONDS,
                max_cosine_distance=settings.SEMANTIC_CACHE_MAX_COSINE_DISTANCE,
            )
            if settings.SEMANTIC_CACHE_ENABLED
            else None
        )
        ctx.update(
            settings=settings,
            resources=resources,
            engine=engine,
            session_factory=session_factory,
            repo_registry=PgRepoRegistry(session_factory),
            qdrant=qdrant,
            redis_client=redis,
            embedder=embedder,
            answer_cache=answer_cache,
        )
        logger.info("arq_worker_started", queue=settings.ARQ_QUEUE_NAME)
    except BaseException:
        await resources.aclose()
        raise


async def worker_shutdown(ctx: dict[str, Any]) -> None:
    """Close all lifecycle-owned worker resources in reverse creation order."""
    resources = ctx.pop("resources", None)
    if isinstance(resources, AsyncExitStack):
        await resources.aclose()
    for name in (
        "settings",
        "engine",
        "session_factory",
        "repo_registry",
        "qdrant",
        "redis_client",
        "embedder",
        "answer_cache",
    ):
        ctx.pop(name, None)
    logger.info("arq_worker_stopped")


async def run_ingestion(ctx: dict[str, Any], job_id: str) -> dict[str, object]:
    """Run one repository indexing task and atomically commit its terminal state."""
    try:
        selected_job_id = UUID(job_id)
    except (ValueError, TypeError) as exc:
        raise ValueError("ARQ job argument must be a UUID") from exc

    settings = _context_value(ctx, "settings", Settings)
    session_factory = _context_value(ctx, "session_factory", async_sessionmaker)
    redis = ctx["redis_client"]
    lock = RedisIngestionLock(redis)
    started_job: IngestionJob | None = None
    repo_id: UUID | None = None
    owner_token = str(selected_job_id)

    async with session_factory() as session:
        job = await get_ingestion_job(session, selected_job_id)
        if job is None or job.status != "queued":
            return {"status": "ignored"}
        repo_id = job.repo_id

    try:
        owned = await lock.ensure_owned(
            str(repo_id), owner_token, ttl_seconds=settings.INGEST_LOCK_TTL_SECONDS
        )
        if not owned:
            await _fail_job(
                session_factory,
                selected_job_id,
                error_code="ingestion_lock_lost",
                error_message="The ingestion job no longer owns the repository lease.",
            )
            return {"status": "failed", "reason": "lock_lost"}

        async with session_factory() as session, session.begin():
            started_job = await mark_ingestion_job_running(session, selected_job_id)
            if started_job is None:
                return {"status": "ignored"}
            repo = await get_repo(session, repo_id, for_update=True)
            if repo is None:
                raise LookupError("Ingestion repository no longer exists")
            canonical_url = repo.canonical_url
            force_full = started_job.force_full

        progress_writer = RateLimitedProgressWriter(session_factory, selected_job_id)
        repo_registry = _context_value(ctx, "repo_registry", PgRepoRegistry)
        embedder = ctx["embedder"]
        qdrant = ctx["qdrant"]
        git_loader = GitLoader(settings)
        indexer = QdrantIndexer(qdrant, embedder)
        pipeline = IngestionPipeline(
            settings,
            repo_registry,
            git_loader,
            embedder,
            indexer,
        )

        async def progress_callback(stage: JobStage, completed: int, total: int) -> None:
            if not await lock.renew(
                str(repo_id), owner_token, ttl_seconds=settings.INGEST_LOCK_TTL_SECONDS
            ):
                raise RuntimeError("Ingestion repository lease ownership was lost")
            await progress_writer.update(stage, completed, total)

        result = await _run_with_lease_heartbeat(
            pipeline.index_repo(
                canonical_url,
                force_full=force_full,
                progress_cb=progress_callback,
                advance_registry=False,
            ),
            lock=lock,
            progress_writer=progress_writer,
            repo_id=str(repo_id),
            owner_token=owner_token,
            ttl_seconds=settings.INGEST_LOCK_TTL_SECONDS,
        )
        if not isinstance(result, IndexResult):
            raise TypeError("Ingestion pipeline returned an invalid result")

        async with session_factory() as session, session.begin():
            await mark_ingestion_succeeded(
                session,
                selected_job_id,
                from_sha=result.from_sha,
                to_sha=result.to_sha,
                embed_model=embedder.model_name,
                chunker_version=CHUNKER_VERSION,
                result=result.to_dict(),
            )
        answer_cache = ctx.get("answer_cache")
        if isinstance(answer_cache, SemanticAnswerCache):
            try:
                await answer_cache.purge_stale_commits(str(repo_id), result.to_sha)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "semantic_cache_post_ingestion_purge_failed",
                    repo_id=str(repo_id),
                    job_id=owner_token,
                    error_type=type(exc).__name__,
                )
        logger.info(
            "ingestion_job_succeeded",
            repo_id=str(repo_id),
            job_id=owner_token,
            mode=result.mode,
            full_reindex_reasons=list(result.full_reindex_reasons),
            to_sha=result.to_sha,
        )
        return {"status": "succeeded", "repo_id": str(repo_id), "to_sha": result.to_sha}
    except asyncio.CancelledError:
        await _fail_job(
            session_factory,
            selected_job_id,
            error_code="worker_cancelled",
            error_message="The ingestion worker stopped before completion.",
        )
        raise
    except Exception as exc:
        error_code = exc.code if isinstance(exc, AppError) else "ingestion_failed"
        safe_message = "Ingestion failed. Check server logs for the recorded job ID."
        await _fail_job(
            session_factory,
            selected_job_id,
            error_code=error_code,
            error_message=safe_message,
        )
        logger.error(
            "ingestion_job_failed",
            repo_id=str(repo_id) if repo_id is not None else None,
            job_id=owner_token,
            stage=started_job.stage if started_job is not None else None,
            error_type=type(exc).__name__,
            error_code=error_code,
        )
        return {"status": "failed", "error_code": error_code}
    finally:
        if repo_id is not None:
            try:
                await lock.release(str(repo_id), owner_token)
            except Exception as exc:
                logger.error(
                    "ingestion_lock_release_failed",
                    repo_id=str(repo_id),
                    job_id=owner_token,
                    error_type=type(exc).__name__,
                )


async def recover_stuck_jobs(ctx: dict[str, Any]) -> int:
    """Fail jobs whose worker heartbeat and Redis lease have both expired."""
    settings = _context_value(ctx, "settings", Settings)
    session_factory = _context_value(ctx, "session_factory", async_sessionmaker)
    lock = RedisIngestionLock(ctx["redis_client"])
    cutoff = datetime.now(UTC) - timedelta(seconds=settings.INGEST_JOB_STUCK_SECONDS)
    recovered = 0
    async with session_factory() as session, session.begin():
        stale_jobs = await list_stale_active_jobs(session, updated_before=cutoff)
        for job in stale_jobs:
            if await lock.owner(str(job.repo_id)) == str(job.id):
                continue
            failed = await mark_ingestion_failed(
                session,
                job.id,
                error_code="worker_stuck",
                error_message="The ingestion worker stopped reporting progress.",
                now=datetime.now(UTC),
            )
            if failed is not None and failed.status == "failed":
                recovered += 1
    if recovered:
        logger.warning("stuck_ingestion_jobs_recovered", recovered_count=recovered)
    return recovered


async def _run_with_lease_heartbeat(
    operation: Any,
    *,
    lock: RedisIngestionLock,
    progress_writer: RateLimitedProgressWriter,
    repo_id: str,
    owner_token: str,
    ttl_seconds: int,
) -> object:
    """Renew the Redis lease during long model/Git work and stop on ownership loss."""
    interval = max(1.0, min(30.0, ttl_seconds / 3.0))

    async def maintain_lease() -> None:
        while True:
            await asyncio.sleep(interval)
            if not await lock.renew(repo_id, owner_token, ttl_seconds=ttl_seconds):
                raise RuntimeError("Ingestion repository lease ownership was lost")
            await progress_writer.heartbeat()

    operation_task = asyncio.create_task(operation)
    heartbeat_task = asyncio.create_task(maintain_lease())
    try:
        done, _pending = await asyncio.wait(
            {operation_task, heartbeat_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if heartbeat_task in done:
            operation_task.cancel()
            with suppress(asyncio.CancelledError):
                await operation_task
            await heartbeat_task
            raise RuntimeError("Ingestion repository lease ownership was lost")
        heartbeat_task.cancel()
        with suppress(asyncio.CancelledError):
            await heartbeat_task
        return operation_task.result()
    finally:
        if not operation_task.done():
            operation_task.cancel()
        if not heartbeat_task.done():
            heartbeat_task.cancel()
        await asyncio.gather(operation_task, heartbeat_task, return_exceptions=True)


async def _fail_job(
    session_factory: async_sessionmaker[AsyncSession],
    job_id: UUID,
    *,
    error_code: str,
    error_message: str,
) -> None:
    """Persist a sanitized failure state in its own transaction."""
    try:
        async with session_factory() as session, session.begin():
            await mark_ingestion_failed(
                session,
                job_id,
                error_code=error_code,
                error_message=error_message,
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.error(
            "ingestion_failure_state_write_failed",
            job_id=str(job_id),
            error_type=type(exc).__name__,
        )


def _context_value(ctx: dict[str, Any], key: str, expected_type: type[Any]) -> Any:
    """Validate lifecycle-injected ARQ context values at the worker boundary."""
    value = ctx.get(key)
    if value is None or not isinstance(value, expected_type):
        raise RuntimeError(f"ARQ worker context is missing {key}")
    return value


load_dotenv(Path(__file__).resolve().parents[3] / ".env", override=False)
_QUEUE_NAME = os.environ.get("ARQ_QUEUE_NAME", "arq:queue")
_REDIS_DSN = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
_JOB_TIMEOUT = int(os.environ.get("INGEST_JOB_TIMEOUT_SECONDS", "3600"))
_EVAL_JOB_TIMEOUT = int(os.environ.get("EVAL_RUN_TIMEOUT_SECONDS", "28800"))


class WorkerSettings:
    """ARQ's pinned settings contract: one worker attempt, one queue, and recovery."""

    functions: ClassVar[list[Any]] = [
        func(run_ingestion, name="run_ingestion", timeout=_JOB_TIMEOUT, max_tries=1),
        func(run_evaluation, name="run_evaluation", timeout=_EVAL_JOB_TIMEOUT, max_tries=1),
    ]
    cron_jobs: ClassVar[list[Any]] = [
        cron(
            recover_stuck_jobs,
            name="recover_stuck_ingestion_jobs",
            minute=set(range(60)),
            run_at_startup=True,
            timeout=60,
            max_tries=1,
        ),
        cron(
            recover_stuck_evaluations,
            name="recover_stuck_evaluation_runs",
            minute=set(range(60)),
            run_at_startup=True,
            timeout=60,
            max_tries=1,
        ),
    ]
    redis_settings = RedisSettings.from_dsn(_REDIS_DSN)
    queue_name = _QUEUE_NAME
    job_timeout = max(_JOB_TIMEOUT, _EVAL_JOB_TIMEOUT)
    max_tries = 1
    max_jobs = 1
    retry_jobs = False
    handle_signals = True
