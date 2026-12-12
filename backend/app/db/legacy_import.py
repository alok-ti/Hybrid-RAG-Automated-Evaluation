"""One-time, idempotent import of Phase 1 JSON repository records into Postgres."""

from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.errors import RepoRegistryError
from app.db.registry import FileRepoRegistry
from app.db.repositories import get_repo, get_repo_by_url, upsert_repo_identity

_IMPORT_LOCK_ID = 6_321_711_806


async def import_legacy_registry(
    session_factory: async_sessionmaker[AsyncSession],
    legacy_path: Path,
) -> int:
    """Import records once, preserve an archive, and return the number inserted.

    A transaction-scoped advisory lock serializes API and worker startup. Existing
    PostgreSQL index state always wins; imported JSON never overwrites it.
    """
    if not legacy_path.exists():
        return 0
    legacy_registry = FileRepoRegistry(legacy_path)
    records = await legacy_registry.list()
    imported = 0
    async with session_factory() as session, session.begin():
        await session.execute(
            text("SELECT pg_advisory_xact_lock(:lock_id)"), {"lock_id": _IMPORT_LOCK_ID}
        )
        for record in records:
            try:
                repo_id = UUID(record.repo_id)
            except ValueError as exc:
                raise RepoRegistryError("Legacy repository identity is invalid") from exc
            existing = await get_repo(session, repo_id, for_update=True)
            url_owner = await get_repo_by_url(session, record.canonical_url)
            if url_owner is not None and url_owner.id != repo_id:
                raise RepoRegistryError("Legacy repository URL conflicts with PostgreSQL state")
            if existing is not None:
                continue
            repo = await upsert_repo_identity(
                session,
                repo_id=repo_id,
                canonical_url=record.canonical_url,
                owner=record.owner,
                name=record.name,
            )
            if record.last_indexed_sha is not None:
                repo.last_indexed_sha = record.last_indexed_sha.lower()
                repo.embed_model = record.embed_model
                repo.chunker_version = record.chunker_version
            imported += 1

    archive_path = legacy_path.with_name(f"{legacy_path.name}.imported")
    if not archive_path.exists():
        try:
            await asyncio.to_thread(legacy_path.replace, archive_path)
        except FileNotFoundError:
            if legacy_path.exists() or not archive_path.exists():
                raise
    return imported
