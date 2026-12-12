"""CLI-driven full and incremental repository ingestion orchestration."""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from app.core.config import Settings
from app.core.enums import JobStage
from app.core.errors import ChunkingError, GitOperationError, RepositoryFileReadError
from app.core.logging import get_logger
from app.db.registry import RepoRecord, RepoRegistry
from app.ingestion.chunker import CHUNKER_VERSION
from app.ingestion.chunker.ast_chunker import AstChunker
from app.ingestion.chunker.markdown_chunker import MarkdownChunker
from app.ingestion.chunker.models import Chunk
from app.ingestion.embedder import Embedder
from app.ingestion.file_filter import SkipReason, file_skip_reason
from app.ingestion.git_loader import GitLoader, TreeFile
from app.ingestion.indexer import QdrantIndexer
from app.ingestion.url_validator import parse_github_url

logger = get_logger(__name__)
ProgressCallback = Callable[[JobStage, int, int], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class IndexResult:
    """Machine-readable result and stage timings for one repository run."""

    repo_id: str
    from_sha: str | None
    to_sha: str
    mode: Literal["full", "incremental"]
    files_seen: int
    files_indexed: int
    files_skipped_by_reason: dict[str, int]
    chunks_upserted: int
    chunks_deleted: int
    chunks_unchanged: int
    full_reindex_reasons: tuple[str, ...] = ()
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Serialize the result into JSON-compatible values."""
        return asdict(self)


class IngestionPipeline:
    """Clone, filter, chunk, embed, index, and then advance the file registry."""

    def __init__(
        self,
        settings: Settings,
        registry: RepoRegistry,
        git_loader: GitLoader,
        embedder: Embedder,
        indexer: QdrantIndexer,
        *,
        local_path: Path | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.git_loader = git_loader
        self.embedder = embedder
        self.indexer = indexer
        self.local_path = local_path
        if (
            indexer.embedder.model_name != embedder.model_name
            or indexer.embedder.expected_dimension != embedder.expected_dimension
        ):
            raise ValueError("Pipeline embedder and Qdrant indexer configuration must match")
        self.ast_chunker = AstChunker(embedder.token_counter)
        self.markdown_chunker = MarkdownChunker(embedder.token_counter)

    async def index_repo(
        self,
        url: str,
        force_full: bool = False,
        progress_cb: ProgressCallback | None = None,
        *,
        advance_registry: bool = True,
        revision: str | None = None,
    ) -> IndexResult:
        """Index one repository, optionally pinning the source to an exact commit SHA."""
        if revision is not None and not force_full:
            raise ValueError("an exact pinned revision must be indexed with force_full=True")
        total_started = time.perf_counter()
        repository = parse_github_url(url)
        current_stage = JobStage.CLONING
        timings: dict[str, float] = {
            "registry_ms": 0.0,
            "clone_ms": 0.0,
            "diff_ms": 0.0,
            "tree_ms": 0.0,
            "filter_ms": 0.0,
            "chunk_ms": 0.0,
            "embedding_ms": 0.0,
            "upsert_ms": 0.0,
            "delete_ms": 0.0,
            "cleanup_ms": 0.0,
            "total_ms": 0.0,
        }
        try:
            registry_started = time.perf_counter()
            previous = await self.registry.get(repository.repo_id)
            if advance_registry:
                await self.registry.upsert(
                    RepoRecord(
                        repo_id=repository.repo_id,
                        canonical_url=repository.canonical_url,
                        owner=repository.owner,
                        name=repository.name,
                    )
                )
            timings["registry_ms"] += _elapsed_ms(registry_started)

            await _emit_progress(progress_cb, JobStage.CLONING, 0, 1)
            clone_started = time.perf_counter()
            if revision is None:
                to_sha = await self.git_loader.ensure_clone(
                    repository.canonical_url,
                    local_path=self.local_path,
                )
            else:
                to_sha = await self.git_loader.ensure_clone(
                    repository.canonical_url,
                    revision=revision,
                    local_path=self.local_path,
                )
            if revision is not None and to_sha != revision:
                raise GitOperationError("Repository checkout did not match the pinned SHA")
            timings["clone_ms"] = _elapsed_ms(clone_started)
            await _emit_progress(progress_cb, JobStage.CLONING, 1, 1)

            from_sha = previous.last_indexed_sha if previous is not None else None
            model_changed = (
                previous is not None and previous.embed_model != self.embedder.model_name
            )
            chunker_changed = previous is not None and previous.chunker_version != CHUNKER_VERSION
            full_reasons: list[str] = []
            if force_full:
                full_reasons.append("force_full_requested")
            if previous is None or from_sha is None:
                full_reasons.append("repository_has_no_indexed_sha")
            if model_changed:
                full_reasons.append("embedding_model_changed")
            if chunker_changed:
                full_reasons.append("chunker_version_changed")
            full_reindex = bool(full_reasons)
            changed_paths: set[str] = set()
            deleted_paths: set[str] = set()

            current_stage = JobStage.DIFFING
            current_entries: list[TreeFile] | None = None
            tree_started = time.perf_counter()
            if full_reindex:
                logger.info(
                    "repository_full_reindex_selected",
                    repo_id=repository.repo_id,
                    stage=current_stage.value,
                    reasons=full_reasons,
                )
                current_entries = await self.git_loader.list_files(
                    to_sha, repo_id=repository.repo_id
                )
            elif from_sha == to_sha:
                current_entries = []
            else:
                await _emit_progress(progress_cb, JobStage.DIFFING, 0, 1)
                diff_started = time.perf_counter()
                try:
                    changes = await self.git_loader.changed_files(
                        from_sha or "",
                        to_sha,
                        repo_id=repository.repo_id,
                    )
                    timings["diff_ms"] = _elapsed_ms(diff_started)
                    changed_paths.update(changes.added)
                    changed_paths.update(changes.modified)
                    deleted_paths.update(changes.deleted)
                    current_entries = await self.git_loader.list_files(
                        to_sha, repo_id=repository.repo_id
                    )
                except GitOperationError as exc:
                    timings["diff_ms"] = _elapsed_ms(diff_started)
                    logger.warning(
                        "incremental_diff_fell_back_to_full",
                        repo_id=repository.repo_id,
                        stage=JobStage.DIFFING.value,
                        error_type=type(exc).__name__,
                    )
                    full_reindex = True
                    full_reasons.append("incremental_diff_failed")
                    logger.warning(
                        "incremental_full_reindex_reason",
                        repo_id=repository.repo_id,
                        stage=JobStage.DIFFING.value,
                        reason="incremental_diff_failed",
                        error_type=type(exc).__name__,
                    )
                    current_entries = await self.git_loader.list_files(
                        to_sha, repo_id=repository.repo_id
                    )
                await _emit_progress(progress_cb, JobStage.DIFFING, 1, 1)
            timings["tree_ms"] = _elapsed_ms(tree_started)
            if current_entries is None:
                current_entries = await self.git_loader.list_files(
                    to_sha, repo_id=repository.repo_id
                )

            entries_by_path = {entry.path: entry for entry in current_entries}
            if full_reindex:
                entries_to_process = current_entries
            else:
                absent_changed_paths = changed_paths - set(entries_by_path)
                deleted_paths.update(absent_changed_paths)
                entries_to_process = [
                    entries_by_path[path] for path in sorted(changed_paths & set(entries_by_path))
                ]
            files_seen = len(entries_to_process) + len(deleted_paths)
            files_indexed = 0
            skipped: Counter[str] = Counter()
            chunks_upserted = 0
            chunks_deleted = 0
            chunks_unchanged = 0
            current_paths = set(entries_by_path)

            current_stage = JobStage.INDEXING
            await self.indexer.ensure_collection()
            for index, entry in enumerate(entries_to_process, start=1):
                current_stage = JobStage.CHUNKING
                await _emit_progress(
                    progress_cb, JobStage.CHUNKING, index - 1, len(entries_to_process)
                )
                if entry.is_symlink:
                    chunks_deleted += await self._skip_file(
                        repository.repo_id, entry.path, SkipReason.SYMLINK, skipped
                    )
                    continue
                if entry.is_submodule:
                    chunks_deleted += await self._skip_file(
                        repository.repo_id, entry.path, SkipReason.SUBMODULE, skipped
                    )
                    continue

                filter_started = time.perf_counter()
                reason = file_skip_reason(
                    entry.path,
                    size_bytes=entry.size_bytes,
                    max_file_bytes=self.settings.MAX_FILE_BYTES,
                )
                if reason is not None:
                    timings["filter_ms"] += _elapsed_ms(filter_started)
                    chunks_deleted += await self._skip_file(
                        repository.repo_id, entry.path, reason, skipped
                    )
                    continue
                if entry.absolute_path is None:
                    raise RepositoryFileReadError(
                        "Tracked source file has no verified checkout path"
                    )
                try:
                    content = await asyncio.to_thread(entry.absolute_path.read_bytes)
                except OSError as exc:
                    logger.exception(
                        "tracked_file_read_failed",
                        repo_id=repository.repo_id,
                        path=entry.path,
                        stage=JobStage.CHUNKING.value,
                        error_type=type(exc).__name__,
                    )
                    raise RepositoryFileReadError("Tracked source file could not be read") from exc
                reason = await asyncio.to_thread(
                    file_skip_reason,
                    entry.path,
                    size_bytes=entry.size_bytes,
                    max_file_bytes=self.settings.MAX_FILE_BYTES,
                    content=content,
                )
                timings["filter_ms"] += _elapsed_ms(filter_started)
                if reason is not None:
                    chunks_deleted += await self._skip_file(
                        repository.repo_id, entry.path, reason, skipped
                    )
                    continue
                try:
                    source = content.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    chunks_deleted += await self._skip_file(
                        repository.repo_id, entry.path, SkipReason.BINARY, skipped
                    )
                    continue

                chunk_started = time.perf_counter()
                try:
                    chunks = await asyncio.to_thread(
                        self._chunk_file,
                        source,
                        repository.repo_id,
                        entry.path,
                        to_sha,
                    )
                except ChunkingError as exc:
                    timings["chunk_ms"] += _elapsed_ms(chunk_started)
                    logger.warning(
                        "source_file_skipped_chunk_limit",
                        repo_id=repository.repo_id,
                        path=entry.path,
                        stage=JobStage.CHUNKING.value,
                        error_type=type(exc).__name__,
                    )
                    chunks_deleted += await self._skip_file(
                        repository.repo_id, entry.path, SkipReason.CHUNK_TOO_LARGE, skipped
                    )
                    continue
                timings["chunk_ms"] += _elapsed_ms(chunk_started)

                current_stage = JobStage.EMBEDDING
                await _emit_progress(
                    progress_cb, JobStage.EMBEDDING, index - 1, len(entries_to_process)
                )
                current_stage = JobStage.INDEXING
                file_result = await self.indexer.index_file(
                    repository.repo_id,
                    entry.path,
                    chunks,
                )
                chunks_upserted += file_result.chunks_upserted
                chunks_deleted += file_result.chunks_deleted
                chunks_unchanged += file_result.chunks_unchanged
                timings["embedding_ms"] += file_result.embedding_ms
                timings["upsert_ms"] += file_result.upsert_ms
                timings["delete_ms"] += file_result.delete_ms
                files_indexed += 1
                await _emit_progress(progress_cb, JobStage.INDEXING, index, len(entries_to_process))

            current_stage = JobStage.INDEXING
            for path in sorted(deleted_paths):
                delete_started = time.perf_counter()
                chunks_deleted += await self.indexer.delete_file(repository.repo_id, path)
                timings["delete_ms"] += _elapsed_ms(delete_started)

            if full_reindex:
                current_stage = JobStage.FINALIZING
                cleanup_started = time.perf_counter()
                chunks_deleted += await self.indexer.delete_paths_not_in(
                    repository.repo_id,
                    current_paths,
                )
                timings["cleanup_ms"] = _elapsed_ms(cleanup_started)

            current_stage = JobStage.FINALIZING
            commit_update_started = time.perf_counter()
            await self.indexer.set_repo_commit_sha(repository.repo_id, to_sha)
            timings["upsert_ms"] += _elapsed_ms(commit_update_started)

            await _emit_progress(progress_cb, JobStage.FINALIZING, 0, 1)
            if advance_registry:
                registry_started = time.perf_counter()
                await self.registry.set_indexed(
                    repository.repo_id,
                    to_sha,
                    self.embedder.model_name,
                    CHUNKER_VERSION,
                )
                timings["registry_ms"] += _elapsed_ms(registry_started)
            timings["total_ms"] = _elapsed_ms(total_started)
            result = IndexResult(
                repo_id=repository.repo_id,
                from_sha=from_sha,
                to_sha=to_sha,
                mode="full" if full_reindex else "incremental",
                files_seen=files_seen,
                files_indexed=files_indexed,
                files_skipped_by_reason=dict(sorted(skipped.items())),
                chunks_upserted=chunks_upserted,
                chunks_deleted=chunks_deleted,
                chunks_unchanged=chunks_unchanged,
                full_reindex_reasons=tuple(full_reasons),
                timings_ms=timings,
            )
            logger.info(
                "repository_indexing_completed",
                repo_id=repository.repo_id,
                stage=JobStage.FINALIZING.value,
                mode=result.mode,
                to_sha=to_sha,
                files_seen=files_seen,
                files_indexed=files_indexed,
                chunks_upserted=chunks_upserted,
                chunks_deleted=chunks_deleted,
                chunks_unchanged=chunks_unchanged,
            )
            await _emit_progress(progress_cb, JobStage.FINALIZING, 1, 1)
            return result
        except Exception as exc:
            logger.exception(
                "repository_indexing_failed",
                repo_id=repository.repo_id,
                stage=current_stage.value,
                error_type=type(exc).__name__,
            )
            raise

    def _chunk_file(
        self,
        source: str,
        repo_id: str,
        path: str,
        commit_sha: str,
    ) -> list[Chunk]:
        if Path(path).suffix.casefold() in {".md", ".markdown", ".mdx"}:
            return self.markdown_chunker.chunk(
                source,
                repo_id=repo_id,
                path=path,
                commit_sha=commit_sha,
            )
        return self.ast_chunker.chunk(
            source,
            repo_id=repo_id,
            path=path,
            commit_sha=commit_sha,
        )

    async def _skip_file(
        self,
        repo_id: str,
        path: str,
        reason: SkipReason,
        skipped: Counter[str],
    ) -> int:
        skipped[reason.value] += 1
        if reason is SkipReason.SECRET_DETECTED:
            logger.warning(
                "repository_file_skipped_secret",
                repo_id=repo_id,
                path=path,
                stage=JobStage.CHUNKING.value,
            )
        else:
            logger.info(
                "repository_file_skipped",
                repo_id=repo_id,
                path=path,
                reason=reason.value,
                stage=JobStage.CHUNKING.value,
            )
        return await self.indexer.delete_file(repo_id, path)


async def _emit_progress(
    callback: ProgressCallback | None,
    stage: JobStage,
    completed: int,
    total: int,
) -> None:
    if callback is not None:
        await callback(stage, completed, total)


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000
