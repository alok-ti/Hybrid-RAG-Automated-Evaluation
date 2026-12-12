"""PostgreSQL-backed query audit writer used at the RAG stream boundary."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.repositories import create_query_log

QueryOutcome = Literal["completed", "partial", "refused"]


class PgQueryLogger:
    """Insert completed/refused/partial query outcomes without swallowing failures."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def record_completed(
        self,
        *,
        query_id: str,
        request_id: str,
        repo_id: str,
        query: str,
        mode: str,
        commit_sha: str,
        outcome: Literal["completed", "refused"],
        stage: str,
        emitted_characters: int,
        duration_ms: float | None,
        cache_hit: bool,
    ) -> None:
        """Persist one terminal successful or refused stream outcome."""
        await self._write(
            query_id=query_id,
            request_id=request_id,
            repo_id=repo_id,
            query=query,
            mode=mode,
            commit_sha=commit_sha,
            outcome=outcome,
            stage=stage,
            emitted_characters=emitted_characters,
            duration_ms=duration_ms,
            cache_hit=cache_hit,
        )

    async def record_partial(
        self,
        *,
        query_id: str,
        request_id: str,
        repo_id: str,
        query: str,
        mode: str,
        commit_sha: str,
        stage: str,
        emitted_characters: int,
    ) -> None:
        """Persist a stream interrupted by client disconnect or cancellation."""
        await self._write(
            query_id=query_id,
            request_id=request_id,
            repo_id=repo_id,
            query=query,
            mode=mode,
            commit_sha=commit_sha,
            outcome="partial",
            stage=stage,
            emitted_characters=emitted_characters,
            duration_ms=None,
            cache_hit=False,
        )

    async def _write(
        self,
        *,
        query_id: str,
        request_id: str,
        repo_id: str,
        query: str,
        mode: str,
        commit_sha: str,
        outcome: QueryOutcome,
        stage: str | None,
        emitted_characters: int,
        duration_ms: float | None,
        cache_hit: bool,
    ) -> None:
        async with self.session_factory() as session, session.begin():
            await create_query_log(
                session,
                query_id=UUID(query_id),
                request_id=request_id,
                repo_id=UUID(repo_id),
                query_text=query,
                mode=mode,
                commit_sha=commit_sha,
                outcome=outcome,
                stage=stage,
                emitted_characters=emitted_characters,
                duration_ms=duration_ms,
                cache_hit=cache_hit,
            )
