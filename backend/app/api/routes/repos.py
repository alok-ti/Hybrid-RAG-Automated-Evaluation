"""Authenticated repository, ingestion-job, source-context, and feedback APIs."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Mapping
from contextlib import suppress
from typing import Protocol, cast
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Query, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.cache.semantic import SemanticAnswerCache
from app.core.config import Settings
from app.core.errors import AppError, ConflictError, GitOperationError, NotFoundError
from app.core.logging import get_logger
from app.core.rate_limit import enforce_ingestion_rate_limit
from app.core.security import require_api_key
from app.db.ingestion_lock import RedisIngestionLock
from app.db.models import IngestionJob, Repo
from app.db.repositories import (
    delete_repo,
    get_ingestion_job,
    get_repo,
    latest_ingestion_job,
    list_active_ingestion_jobs_for_repos,
    list_repos,
    set_query_feedback,
)
from app.ingestion.git_loader import GitLoader, validate_repository_path
from app.ingestion.indexer import delete_repo_points
from app.ingestion.queue import ArqEnqueueClient, enqueue_ingestion_job
from app.retrieval.filters import build_filter
from app.schemas.management import (
    ChunkContextResponse,
    ContextLine,
    EnqueueResponse,
    FeedbackRequest,
    FeedbackResponse,
    IngestRequest,
    JobResponse,
    JobSummary,
    RepoListResponse,
    RepoResponse,
    SyncRequest,
)

logger = get_logger(__name__)
router = APIRouter(tags=["repository management"], dependencies=[Depends(require_api_key)])
MAX_CHUNK_RANGE_LINES = 1000


class GitContextReader(Protocol):
    """Safe Git reader used to reconstruct a chunk at its indexed commit."""

    async def read_file_at_sha(self, repo_id: str, sha: str, path: str) -> bytes:
        """Read one validated tracked blob from an immutable commit."""
        raise NotImplementedError


@router.post(
    "/repos/ingest",
    response_model=EnqueueResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(enforce_ingestion_rate_limit)],
)
async def enqueue_repository_ingestion(payload: IngestRequest, request: Request) -> EnqueueResponse:
    """Register a GitHub repository and enqueue one durable ingestion job."""
    settings = cast(Settings, request.app.state.settings)
    session_factory = cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)
    redis = request.app.state.redis
    arq = cast(ArqEnqueueClient, request.app.state.arq_pool)
    job_id, repo_id = await enqueue_ingestion_job(
        session_factory=session_factory,
        redis=redis,
        arq=arq,
        settings=settings,
        url=payload.url,
        force_full=payload.force_full,
    )
    return EnqueueResponse(job_id=job_id, repo_id=repo_id)


@router.post(
    "/repos/{repo_id}/sync",
    response_model=EnqueueResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(enforce_ingestion_rate_limit)],
)
async def enqueue_repository_sync(
    repo_id: UUID,
    request: Request,
    payload: SyncRequest | None = None,
) -> EnqueueResponse:
    """Enqueue an incremental sync or an explicit full reindex for a repo."""
    factory = cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)
    async with factory() as session:
        repo = await get_repo(session, repo_id)
        if repo is None:
            raise NotFoundError("Repository is not registered")
        canonical_url = repo.canonical_url
    ingest = IngestRequest(
        url=canonical_url,
        force_full=payload.force_full if payload is not None else False,
    )
    return await enqueue_repository_ingestion(ingest, request)


@router.get("/jobs/{job_id}", response_model=JobResponse)
async def poll_ingestion_job(job_id: UUID, request: Request) -> JobResponse:
    """Return durable job status, progress, result, and sanitized failure fields."""
    factory = cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)
    async with factory() as session:
        job = await get_ingestion_job(session, job_id)
    if job is None:
        raise NotFoundError("Ingestion job was not found")
    return _job_response(job)


@router.get("/repos", response_model=RepoListResponse)
async def list_registered_repositories(request: Request) -> RepoListResponse:
    """List repositories and their newest active job, if any."""
    factory = cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)
    async with factory() as session:
        repos = await list_repos(session)
        jobs = await list_active_ingestion_jobs_for_repos(session)
    active_by_repo: dict[UUID, IngestionJob] = {}
    for job in jobs:
        active_by_repo.setdefault(job.repo_id, job)
    return RepoListResponse(
        repos=[_repo_response(repo, active_by_repo.get(repo.id)) for repo in repos]
    )


@router.get("/repos/{repo_id}", response_model=RepoResponse)
async def repository_detail(repo_id: UUID, request: Request) -> RepoResponse:
    """Return one repository and its latest ingestion job."""
    factory = cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)
    async with factory() as session:
        repo = await get_repo(session, repo_id)
        if repo is None:
            raise NotFoundError("Repository is not registered")
        latest = await latest_ingestion_job(session, repo_id)
    return _repo_response(repo, latest)


@router.get(
    "/repos/{repo_id}/chunks/{chunk_id}",
    response_model=ChunkContextResponse,
)
async def safe_chunk_context(
    repo_id: UUID,
    chunk_id: UUID,
    request: Request,
    context_lines: int = Query(default=3, ge=0, le=20),
) -> ChunkContextResponse:
    """Look up a tenant-scoped point and reconstruct context from its Git commit."""
    factory = cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)
    async with factory() as session:
        repo = await get_repo(session, repo_id)
    if repo is None:
        raise NotFoundError("Repository is not registered")
    if repo.last_indexed_sha is None:
        raise ConflictError("Repository has not been indexed")

    qdrant = request.app.state.qdrant
    collection_name = cast(str, request.app.state.collection_name)
    try:
        points, _next_offset = await qdrant.scroll(
            collection_name=collection_name,
            scroll_filter=build_filter(str(repo_id), point_ids=[str(chunk_id)]),
            limit=1,
            with_payload=True,
            with_vectors=False,
        )
    except Exception as exc:
        logger.error(
            "chunk_context_lookup_failed",
            repo_id=str(repo_id),
            error_type=type(exc).__name__,
        )
        raise AppError(
            "Chunk context could not be loaded", code="chunk_lookup_failed", http_status=502
        ) from exc
    if not points:
        raise NotFoundError("Chunk was not found in this repository")
    return await build_chunk_context_response(
        repo_id=repo_id,
        chunk_id=chunk_id,
        commit_sha=repo.last_indexed_sha,
        payload=points[0].payload,
        git_loader=cast(GitLoader, request.app.state.git_loader),
        context_lines=context_lines,
    )


async def build_chunk_context_response(
    *,
    repo_id: UUID,
    chunk_id: UUID,
    commit_sha: str,
    payload: object,
    git_loader: GitContextReader,
    context_lines: int,
) -> ChunkContextResponse:
    """Validate untrusted point metadata and reconstruct a bounded Git excerpt."""
    if not isinstance(payload, Mapping):
        raise NotFoundError("Chunk was not found in this repository")
    if payload.get("repo_id") != str(repo_id) or payload.get("commit_sha") != commit_sha:
        raise NotFoundError("Chunk was not found in this repository")
    path = payload.get("path")
    start_line = payload.get("start_line")
    end_line = payload.get("end_line")
    if (
        not isinstance(path, str)
        or len(path) > 4096
        or isinstance(start_line, bool)
        or not isinstance(start_line, int)
        or isinstance(end_line, bool)
        or not isinstance(end_line, int)
        or start_line < 1
        or end_line < start_line
        or end_line - start_line + 1 > MAX_CHUNK_RANGE_LINES
    ):
        raise NotFoundError("Chunk was not found in this repository")
    try:
        validate_repository_path(path)
    except GitOperationError as exc:
        raise NotFoundError("Chunk was not found in this repository") from exc

    try:
        source_bytes = await git_loader.read_file_at_sha(str(repo_id), commit_sha, path)
        source = source_bytes.decode("utf-8", errors="strict")
    except (UnicodeDecodeError, ValueError, GitOperationError) as exc:
        raise NotFoundError("Chunk context was not available at the indexed revision") from exc
    except Exception as exc:
        logger.warning(
            "chunk_git_context_unavailable",
            repo_id=str(repo_id),
            error_type=type(exc).__name__,
        )
        raise NotFoundError("Chunk context was not available at the indexed revision") from exc

    source_lines = source.splitlines()
    if end_line > len(source_lines):
        raise NotFoundError("Chunk context was not available at the indexed revision")
    first_line = max(1, start_line - context_lines)
    last_line = min(len(source_lines), end_line + context_lines)
    lines = [
        ContextLine(
            line_number=line_number,
            text=source_lines[line_number - 1],
            is_chunk_line=start_line <= line_number <= end_line,
        )
        for line_number in range(first_line, last_line + 1)
    ]
    return ChunkContextResponse(
        repo_id=repo_id,
        chunk_id=chunk_id,
        commit_sha=commit_sha,
        path=path,
        start_line=start_line,
        end_line=end_line,
        lines=lines,
    )


@router.delete("/repos/{repo_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_repository(repo_id: UUID, request: Request) -> Response:
    """Remove Qdrant, checkout, cache, and relational records under a Redis lease."""
    settings = cast(Settings, request.app.state.settings)
    lock = RedisIngestionLock(request.app.state.redis)
    owner_token = f"delete:{uuid4()}"
    acquired = await lock.acquire(
        str(repo_id), owner_token, ttl_seconds=settings.INGEST_LOCK_TTL_SECONDS
    )
    if not acquired:
        raise ConflictError("Repository ingestion is active and prevents deletion")

    factory = cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)

    async def cleanup_repository() -> None:
        async with factory() as session:
            repo = await get_repo(session, repo_id)
        if repo is None:
            raise NotFoundError("Repository is not registered")

        await delete_repo_points(request.app.state.qdrant, str(repo_id))
        git_loader = cast(GitLoader, request.app.state.git_loader)
        await git_loader.remove_clone(str(repo_id))
        answer_cache = request.app.state.answer_cache
        if isinstance(answer_cache, SemanticAnswerCache):
            try:
                await answer_cache.purge_repo(str(repo_id))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "semantic_cache_repo_purge_failed",
                    repo_id=str(repo_id),
                    error_type=type(exc).__name__,
                )
        async with factory() as session, session.begin():
            removed = await delete_repo(session, repo_id)
        if not removed:
            raise NotFoundError("Repository is not registered")

    try:
        await _run_with_lock_heartbeat(
            cleanup_repository(),
            lock=lock,
            repo_id=str(repo_id),
            owner_token=owner_token,
            ttl_seconds=settings.INGEST_LOCK_TTL_SECONDS,
        )
        logger.info("repository_deleted", repo_id=str(repo_id))
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    finally:
        await lock.release(str(repo_id), owner_token)


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_query_feedback(
    payload: FeedbackRequest,
    request: Request,
) -> FeedbackResponse:
    """Attach one helpfulness vote and optional comment to a query log."""
    factory = cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)
    async with factory() as session, session.begin():
        record = await set_query_feedback(
            session,
            payload.query_id,
            helpful=payload.helpful,
            comment=payload.comment,
        )
    if record is None:
        raise NotFoundError("Query was not found")
    return FeedbackResponse(query_id=payload.query_id)


async def _run_with_lock_heartbeat(
    operation: Awaitable[None],
    *,
    lock: RedisIngestionLock,
    repo_id: str,
    owner_token: str,
    ttl_seconds: int,
) -> None:
    """Renew a repository lease during potentially slow external cleanup work."""
    interval = max(1.0, min(30.0, ttl_seconds / 3.0))

    async def maintain_lease() -> None:
        while True:
            await asyncio.sleep(interval)
            if not await lock.renew(repo_id, owner_token, ttl_seconds=ttl_seconds):
                raise RuntimeError("Repository cleanup lease ownership was lost")

    operation_task = asyncio.ensure_future(operation)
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
            raise RuntimeError("Repository cleanup lease ownership was lost")
        heartbeat_task.cancel()
        with suppress(asyncio.CancelledError):
            await heartbeat_task
        await operation_task
    finally:
        if not operation_task.done():
            operation_task.cancel()
        if not heartbeat_task.done():
            heartbeat_task.cancel()
        await asyncio.gather(operation_task, heartbeat_task, return_exceptions=True)


def _job_response(job: IngestionJob) -> JobResponse:
    return JobResponse(
        job_id=job.id,
        repo_id=job.repo_id,
        status=job.status,  # type: ignore[arg-type]
        stage=job.stage,
        progress_completed=job.progress_completed,
        progress_total=job.progress_total,
        force_full=job.force_full,
        from_sha=job.from_sha,
        to_sha=job.to_sha,
        result=job.result,
        error_code=job.error_code,
        error_message=job.error_message,
        created_at=job.created_at,
        updated_at=job.updated_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


def _job_summary(job: IngestionJob) -> JobSummary:
    return JobSummary(
        job_id=job.id,
        status=job.status,  # type: ignore[arg-type]
        stage=job.stage,
        progress_completed=job.progress_completed,
        progress_total=job.progress_total,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


def _repo_response(repo: Repo, job: IngestionJob | None) -> RepoResponse:
    return RepoResponse(
        repo_id=repo.id,
        canonical_url=repo.canonical_url,
        owner=repo.owner,
        name=repo.name,
        last_indexed_sha=repo.last_indexed_sha,
        embed_model=repo.embed_model,
        chunker_version=repo.chunker_version,
        created_at=repo.created_at,
        updated_at=repo.updated_at,
        latest_job=_job_summary(job) if job is not None else None,
    )
