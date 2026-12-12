"""Atomic JSON-backed repository registry for the ingestion phase."""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from app.core.errors import InvalidRepositoryUrlError, RepoRegistryError
from app.core.logging import get_logger
from app.ingestion.url_validator import parse_github_url

logger = get_logger(__name__)
_REGISTRY_SCHEMA_VERSION = 1
_SHA_RE = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})\Z")


@dataclass(frozen=True, slots=True)
class RepoRecord:
    """Persistent identity and last successfully indexed repository revision."""

    repo_id: str
    canonical_url: str
    owner: str
    name: str
    last_indexed_sha: str | None = None
    embed_model: str | None = None
    chunker_version: str | None = None


class RepoRegistry(Protocol):
    """Shared Phase 1 repository-registry contract (C11)."""

    async def get(self, repo_id: str) -> RepoRecord | None: ...

    async def upsert(self, record: RepoRecord) -> None: ...

    async def set_indexed(
        self, repo_id: str, sha: str, embed_model: str, chunker_version: str
    ) -> None: ...

    async def list(self) -> list[RepoRecord]: ...

    async def delete(self, repo_id: str) -> bool: ...


class FileRepoRegistry:
    """Store C11 repository records using serialized atomic JSON writes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = asyncio.Lock()

    async def get(self, repo_id: str) -> RepoRecord | None:
        """Return one repository record, or ``None`` if it is not registered."""
        async with self._lock:
            records = await asyncio.to_thread(self._read_records)
            return records.get(repo_id)

    async def upsert(self, record: RepoRecord) -> None:
        """Insert or update repository metadata without losing indexed state."""
        try:
            _validate_record(record)
        except ValueError as exc:
            raise RepoRegistryError("Repository registry record is invalid") from exc
        async with self._lock:
            records = await asyncio.to_thread(self._read_records)
            previous = records.get(record.repo_id)
            if previous is not None and record.last_indexed_sha is None:
                record = RepoRecord(
                    repo_id=record.repo_id,
                    canonical_url=record.canonical_url,
                    owner=record.owner,
                    name=record.name,
                    last_indexed_sha=previous.last_indexed_sha,
                    embed_model=previous.embed_model,
                    chunker_version=previous.chunker_version,
                )
            records[record.repo_id] = record
            await asyncio.to_thread(self._write_records, records)

    async def set_indexed(
        self, repo_id: str, sha: str, embed_model: str, chunker_version: str
    ) -> None:
        """Record a new indexed SHA only after its entire pipeline succeeded."""
        if (
            not isinstance(sha, str)
            or _SHA_RE.fullmatch(sha) is None
            or not isinstance(embed_model, str)
            or not embed_model
            or not isinstance(chunker_version, str)
            or not chunker_version
        ):
            raise RepoRegistryError("Indexed repository state is invalid")
        async with self._lock:
            records = await asyncio.to_thread(self._read_records)
            previous = records.get(repo_id)
            if previous is None:
                raise RepoRegistryError("Cannot mark an unregistered repository as indexed")
            indexed_record = RepoRecord(
                repo_id=previous.repo_id,
                canonical_url=previous.canonical_url,
                owner=previous.owner,
                name=previous.name,
                last_indexed_sha=sha.lower(),
                embed_model=embed_model,
                chunker_version=chunker_version,
            )
            _validate_record(indexed_record)
            records[repo_id] = indexed_record
            await asyncio.to_thread(self._write_records, records)

    async def list(self) -> list[RepoRecord]:
        """Return all records sorted by canonical URL."""
        async with self._lock:
            records = await asyncio.to_thread(self._read_records)
            return sorted(records.values(), key=lambda item: item.canonical_url)

    async def delete(self, repo_id: str) -> bool:
        """Delete a registered repository record and report whether it existed."""
        async with self._lock:
            records = await asyncio.to_thread(self._read_records)
            existed = records.pop(repo_id, None) is not None
            if existed:
                await asyncio.to_thread(self._write_records, records)
            return existed

    def _read_records(self) -> dict[str, RepoRecord]:
        if not self.path.exists():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("registry root must be an object")
            if (
                type(payload.get("schema_version")) is not int
                or payload.get("schema_version") != _REGISTRY_SCHEMA_VERSION
            ):
                raise ValueError("unsupported registry schema version")
            raw_repos = payload.get("repos")
            if not isinstance(raw_repos, dict):
                raise ValueError("registry repos must be an object")
            records: dict[str, RepoRecord] = {}
            for repo_id, item in raw_repos.items():
                if not isinstance(item, dict) or item.get("repo_id") != repo_id:
                    raise ValueError("registry record key does not match repo_id")
                record = RepoRecord(**item)
                _validate_record(record)
                records[repo_id] = record
            return records
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.exception("repo_registry_read_failed", stage="registry_read")
            raise RepoRegistryError("Repository registry is unreadable") from exc

    def _write_records(self, records: dict[str, RepoRecord]) -> None:
        payload = {
            "schema_version": _REGISTRY_SCHEMA_VERSION,
            "repos": {repo_id: asdict(record) for repo_id, record in sorted(records.items())},
        }
        temporary_path: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            file_descriptor, temp_name = tempfile.mkstemp(
                prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent
            )
            temporary_path = Path(temp_name)
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, self.path)
            directory_fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError as exc:
            logger.exception("repo_registry_write_failed", stage="registry_write")
            raise RepoRegistryError("Repository registry could not be written") from exc
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


def _validate_record(record: RepoRecord) -> None:
    for field_name, value in (
        ("repo_id", record.repo_id),
        ("canonical_url", record.canonical_url),
        ("owner", record.owner),
        ("name", record.name),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(f"registry field {field_name} must be a non-empty string")
    try:
        repository = parse_github_url(record.canonical_url)
    except InvalidRepositoryUrlError as exc:
        raise ValueError("registry canonical URL is invalid") from exc
    if (
        repository.repo_id != record.repo_id
        or repository.canonical_url != record.canonical_url
        or repository.owner != record.owner
        or repository.name != record.name
    ):
        raise ValueError("registry repository identity does not match its canonical URL")

    if record.last_indexed_sha is None:
        if record.embed_model is not None or record.chunker_version is not None:
            raise ValueError("registry model metadata requires an indexed Git SHA")
        return
    if (
        not isinstance(record.last_indexed_sha, str)
        or _SHA_RE.fullmatch(record.last_indexed_sha) is None
    ):
        raise ValueError("registry indexed Git SHA must be a full object ID")
    if (
        not isinstance(record.embed_model, str)
        or not record.embed_model
        or not isinstance(record.chunker_version, str)
        or not record.chunker_version
    ):
        raise ValueError("registry indexed model metadata is incomplete")
