"""PostgreSQL implementation of the shared C11 repository-registry contract."""

from __future__ import annotations

import re
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.errors import RepoRegistryError
from app.db.models import Repo
from app.db.registry import RepoRecord, RepoRegistry, _validate_record
from app.db.repositories import delete_repo, get_repo, list_repos, upsert_repo_identity

_SHA_RE = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})\Z")


class PgRepoRegistry(RepoRegistry):
    """Implement C11 over PostgreSQL while committing only at adapter boundaries."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def get(self, repo_id: str) -> RepoRecord | None:
        """Return a C11 record by deterministic UUID, or ``None`` when absent."""
        selected_id = _parse_repo_id(repo_id)
        async with self.session_factory() as session:
            repo = await get_repo(session, selected_id)
            return _to_record(repo) if repo is not None else None

    async def upsert(self, record: RepoRecord) -> None:
        """Insert repository identity or refresh descriptive fields, preserving SHA."""
        try:
            _validate_record(record)
            repo_id = UUID(record.repo_id)
        except (ValueError, TypeError) as exc:
            raise RepoRegistryError("Repository registry record is invalid") from exc
        async with self.session_factory() as session, session.begin():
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

    async def set_indexed(
        self,
        repo_id: str,
        sha: str,
        embed_model: str,
        chunker_version: str,
    ) -> None:
        """Persist the successful indexed revision as one PostgreSQL transaction."""
        if (
            not isinstance(sha, str)
            or _SHA_RE.fullmatch(sha) is None
            or not isinstance(embed_model, str)
            or not embed_model
            or not isinstance(chunker_version, str)
            or not chunker_version
        ):
            raise RepoRegistryError("Indexed repository state is invalid")
        selected_id = _parse_repo_id(repo_id)
        async with self.session_factory() as session, session.begin():
            repo = await get_repo(session, selected_id, for_update=True)
            if repo is None:
                raise RepoRegistryError("Cannot mark an unregistered repository as indexed")
            repo.last_indexed_sha = sha.lower()
            repo.embed_model = embed_model
            repo.chunker_version = chunker_version

    async def list(self) -> list[RepoRecord]:
        """Return all repositories sorted by canonical URL."""
        async with self.session_factory() as session:
            return [_to_record(repo) for repo in await list_repos(session)]

    async def delete(self, repo_id: str) -> bool:
        """Delete a repository and let required foreign keys cascade relational rows."""
        selected_id = _parse_repo_id(repo_id)
        async with self.session_factory() as session, session.begin():
            return await delete_repo(session, selected_id)


def _parse_repo_id(repo_id: str) -> UUID:
    try:
        return UUID(repo_id)
    except (ValueError, TypeError) as exc:
        raise RepoRegistryError("Repository identity must be a UUID") from exc


def _to_record(repo: Repo) -> RepoRecord:
    return RepoRecord(
        repo_id=str(repo.id),
        canonical_url=repo.canonical_url,
        owner=repo.owner,
        name=repo.name,
        last_indexed_sha=repo.last_indexed_sha,
        embed_model=repo.embed_model,
        chunker_version=repo.chunker_version,
    )
