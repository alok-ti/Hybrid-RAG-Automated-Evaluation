"""Phase 6 integration coverage against real Postgres, Redis Stack, and Qdrant.

Run with ``make test-integration``. The target starts the pinned Compose
services, migrates Postgres, and sets PHASE6_INTEGRATION=1; no external/model
calls are made by this test.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
import sys
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from arq.connections import RedisSettings, create_pool
from qdrant_client import AsyncQdrantClient, models
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.core.errors import ConflictError
from app.db.ingestion_lock import RedisIngestionLock
from app.db.models import EvalResult, EvalRun, IngestionJob, QueryLog
from app.db.pg_registry import PgRepoRegistry
from app.db.query_logger import PgQueryLogger
from app.db.repositories import (
    create_eval_result,
    create_eval_run,
    delete_repo,
    get_ingestion_job,
    get_repo,
    mark_ingestion_job_running,
    mark_ingestion_succeeded,
    set_query_feedback,
)
from app.db.session import create_engine, create_session_factory
from app.ingestion.indexer import delete_repo_points
from app.ingestion.queue import enqueue_ingestion_job
from app.ingestion.url_validator import parse_github_url

PROJECT_ROOT = Path(__file__).resolve().parents[3]
pytestmark = pytest.mark.skipif(
    os.environ.get("PHASE6_INTEGRATION") != "1",
    reason="run make test-integration with Compose Postgres, Redis Stack, and Qdrant",
)


@pytest.fixture(scope="module")
def services_and_migration() -> Settings:
    """Apply the reviewed Alembic head against the dedicated Compose database."""
    settings = get_settings()
    env = os.environ.copy()
    env.update(
        DATABASE_URL=settings.DATABASE_URL.get_secret_value(),
        REDIS_URL=settings.REDIS_URL.get_secret_value(),
        QDRANT_URL=settings.QDRANT_URL.get_secret_value(),
    )
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=PROJECT_ROOT / "backend",
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return settings


@pytest.mark.asyncio
async def test_migration_enqueue_atomicity_query_logging_and_tenant_cleanup(
    services_and_migration: Settings,
) -> None:
    """Exercise all three real services without loading any model or calling an LLM."""
    settings = services_and_migration
    engine = create_engine(settings)
    session_factory: async_sessionmaker[AsyncSession] = create_session_factory(engine)
    redis: Redis = Redis.from_url(settings.REDIS_URL.get_secret_value(), decode_responses=True)
    arq_pool = await create_pool(
        RedisSettings.from_dsn(settings.REDIS_URL.get_secret_value()),
        default_queue_name=settings.ARQ_QUEUE_NAME,
    )
    api_key = (
        settings.QDRANT_API_KEY.get_secret_value()
        if settings.QDRANT_API_KEY and settings.QDRANT_API_KEY.get_secret_value()
        else None
    )
    qdrant = AsyncQdrantClient(url=settings.QDRANT_URL.get_secret_value(), api_key=api_key)

    unique = uuid4().hex[:12]
    url = f"https://github.com/phase6-tests/repo-{unique}"
    repository = parse_github_url(url)
    repo_id = UUID(repository.repo_id)
    lock = RedisIngestionLock(redis)
    collection_name = f"code_chunks_phase6_{unique}_3"
    accepted_job_id: UUID | None = None

    try:
        results = await asyncio.gather(
            enqueue_ingestion_job(
                session_factory=session_factory,
                redis=redis,
                arq=arq_pool,
                settings=settings,
                url=url,
                force_full=False,
            ),
            enqueue_ingestion_job(
                session_factory=session_factory,
                redis=redis,
                arq=arq_pool,
                settings=settings,
                url=url,
                force_full=False,
            ),
            return_exceptions=True,
        )
        accepted = [result for result in results if not isinstance(result, BaseException)]
        rejected = [result for result in results if isinstance(result, ConflictError)]
        assert len(accepted) == 1
        assert len(rejected) == 1
        accepted_job_id, accepted_repo_id = accepted[0]
        assert accepted_repo_id == repo_id
        assert await lock.owner(str(repo_id)) == str(accepted_job_id)

        registry = PgRepoRegistry(session_factory)
        registered = await registry.get(str(repo_id))
        assert registered is not None
        assert registered.canonical_url == repository.canonical_url
        assert registered.last_indexed_sha is None
        assert any(record.repo_id == str(repo_id) for record in await registry.list())
        await registry.upsert(registered)

        old_sha = "a" * 40
        new_sha = "b" * 40
        await registry.set_indexed(
            str(repo_id), old_sha, settings.EMBEDDING_MODEL, "tree-sitter-v1"
        )
        async with session_factory() as session, session.begin():
            job = await mark_ingestion_job_running(session, accepted_job_id)
            assert job is not None

        with pytest.raises(RuntimeError, match="rollback probe"):
            async with session_factory() as session:
                async with session.begin():
                    await mark_ingestion_succeeded(
                        session,
                        accepted_job_id,
                        from_sha=old_sha,
                        to_sha=new_sha,
                        embed_model=settings.EMBEDDING_MODEL,
                        chunker_version="tree-sitter-v1",
                        result={"mode": "incremental"},
                    )
                    raise RuntimeError("rollback probe")

        async with session_factory() as session:
            repo = await get_repo(session, repo_id)
            job = await get_ingestion_job(session, accepted_job_id)
            assert repo is not None and repo.last_indexed_sha == old_sha
            assert job is not None and job.status == "running"

        query_logger = PgQueryLogger(session_factory)
        query_ids = [uuid4() for _ in range(3)]
        await query_logger.record_completed(
            query_id=str(query_ids[0]),
            request_id="phase6-it",
            repo_id=str(repo_id),
            query="completed question",
            mode="dense",
            commit_sha=old_sha,
            outcome="completed",
            stage="llm_stream",
            emitted_characters=24,
            duration_ms=12.5,
            cache_hit=False,
        )
        await query_logger.record_completed(
            query_id=str(query_ids[1]),
            request_id="phase6-it",
            repo_id=str(repo_id),
            query="refused question",
            mode="hybrid",
            commit_sha=old_sha,
            outcome="refused",
            stage="guardrail",
            emitted_characters=0,
            duration_ms=4.0,
            cache_hit=False,
        )
        await query_logger.record_partial(
            query_id=str(query_ids[2]),
            request_id="phase6-it",
            repo_id=str(repo_id),
            query="interrupted question",
            mode="hybrid_rerank",
            commit_sha=old_sha,
            stage="llm_stream",
            emitted_characters=7,
        )
        async with session_factory() as session:
            async with session.begin():
                feedback = await set_query_feedback(
                    session,
                    query_ids[0],
                    helpful=True,
                    comment="Useful source lines",
                )
                assert feedback is not None
            outcomes = list(
                await session.scalars(select(QueryLog.outcome).where(QueryLog.repo_id == repo_id))
            )
            assert {"completed", "partial", "refused"}.issubset(set(outcomes))

        async with session_factory() as session, session.begin():
            run = await create_eval_run(
                session,
                repo_id=repo_id,
                dataset_name="phase6-integration",
                config={"mode": "dense"},
            )
            await create_eval_result(
                session,
                eval_run_id=run.id,
                question_id="q-1",
                answerable=True,
                metrics={"mrr": 1.0},
                ranked_evidence=[{"path": "src/auth.py"}],
            )

        target_point = str(uuid4())
        other_point = str(uuid4())
        other_repo_id = str(uuid4())
        await qdrant.create_collection(
            collection_name=collection_name,
            vectors_config={"dense": models.VectorParams(size=3, distance=models.Distance.COSINE)},
        )
        await qdrant.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=target_point,
                    vector={"dense": [1.0, 0.0, 0.0]},
                    payload={"repo_id": str(repo_id)},
                ),
                models.PointStruct(
                    id=other_point,
                    vector={"dense": [0.0, 1.0, 0.0]},
                    payload={"repo_id": other_repo_id},
                ),
            ],
            wait=True,
        )
        await delete_repo_points(qdrant, str(repo_id))
        assert (
            await qdrant.retrieve(
                collection_name=collection_name,
                ids=[target_point],
                with_payload=False,
                with_vectors=False,
            )
            == []
        )
        assert (
            len(
                await qdrant.retrieve(
                    collection_name=collection_name,
                    ids=[other_point],
                    with_payload=True,
                    with_vectors=False,
                )
            )
            == 1
        )

        assert await registry.delete(str(repo_id)) is True
        async with session_factory() as session:
            assert await get_repo(session, repo_id) is None
            assert await get_ingestion_job(session, accepted_job_id) is None
            remaining_logs = list(
                await session.scalars(select(QueryLog).where(QueryLog.repo_id == repo_id))
            )
            assert remaining_logs == []
            remaining_jobs = list(
                await session.scalars(select(IngestionJob).where(IngestionJob.repo_id == repo_id))
            )
            assert remaining_jobs == []
            remaining_runs = list(
                await session.scalars(select(EvalRun).where(EvalRun.repo_id == repo_id))
            )
            assert remaining_runs == []
            remaining_results = list(await session.scalars(select(EvalResult)))
            assert all(result.eval_run_id != run.id for result in remaining_results)
    finally:
        if accepted_job_id is not None:
            await lock.release(str(repo_id), str(accepted_job_id))
            await arq_pool.zrem(settings.ARQ_QUEUE_NAME, str(accepted_job_id))
            await arq_pool.delete(
                f"arq:job:{accepted_job_id}",
                f"arq:retry:{accepted_job_id}",
                f"arq:result:{accepted_job_id}",
                f"arq:in-progress:{accepted_job_id}",
            )
            async with session_factory() as session, session.begin():
                await delete_repo(session, repo_id)
        with contextlib.suppress(Exception):
            await qdrant.delete_collection(collection_name)
        await qdrant.close()
        await arq_pool.aclose()
        await redis.aclose()
        await engine.dispose()
