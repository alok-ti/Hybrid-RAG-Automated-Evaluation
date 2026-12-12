"""Unit tests for full/incremental ingestion orchestration with fake externals."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pytest

from app.core.config import Settings
from app.core.enums import JobStage
from app.core.errors import GitOperationError, IndexingError
from app.db.registry import FileRepoRegistry
from app.ingestion.chunker.models import Chunk, TokenCounter
from app.ingestion.git_loader import ChangedFiles, TreeFile
from app.ingestion.indexer import FileIndexResult
from app.ingestion.pipeline import IngestionPipeline

BASE_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
    "REDIS_URL": "redis://localhost:6379/0",
    "QDRANT_URL": "http://localhost:6333",
}
REPO_URL = "https://github.com/example/pipeline-fixture"
REPO_ID = str(uuid5(NAMESPACE_URL, REPO_URL))
SHA_ONE = "1" * 40
SHA_TWO = "2" * 40


class FakeEmbedder:
    model_name = "BAAI/bge-small-en-v1.5"
    expected_dimension = 3
    token_counter = TokenCounter(encode=lambda value: list(value), max_sequence_length=512)


class FakeGitLoader:
    def __init__(self, entries: list[TreeFile], sha: str = SHA_ONE) -> None:
        self.entries = entries
        self.sha = sha
        self.changes = ChangedFiles()
        self.diff_error: GitOperationError | None = None
        self.clone_calls: list[tuple[str, str | None]] = []

    async def ensure_clone(
        self,
        url: str,
        branch: str | None = None,
        *,
        revision: str | None = None,
        local_path: Path | None = None,
    ) -> str:
        assert url == REPO_URL
        self.clone_calls.append((url, revision))
        if revision is not None:
            assert revision == self.sha
        return self.sha

    async def list_files(
        self, sha: str, *, repo_id: str | None = None, repository: object | None = None
    ) -> list[TreeFile]:
        assert sha == self.sha
        assert repo_id in {None, REPO_ID}
        return list(self.entries)

    async def changed_files(
        self, from_sha: str, to_sha: str, *, repo_id: str | None = None
    ) -> ChangedFiles:
        assert repo_id == REPO_ID
        if self.diff_error is not None:
            raise self.diff_error
        return self.changes


class FakeQdrantIndexer:
    def __init__(self, embedder: FakeEmbedder) -> None:
        self.embedder = embedder
        self.indexed: list[tuple[str, list[Chunk]]] = []
        self.deleted_paths: list[str] = []
        self.commit_shas: list[tuple[str, str]] = []
        self.ensure_calls = 0
        self.fail_index = False
        self.fail_commit_update = False
        self.stale_deleted = 0

    async def ensure_collection(self) -> None:
        self.ensure_calls += 1

    async def index_file(self, repo_id: str, path: str, chunks: Sequence[Chunk]) -> FileIndexResult:
        if self.fail_index:
            raise IndexingError("simulated index failure")
        self.indexed.append((path, list(chunks)))
        return FileIndexResult(chunks_upserted=len(chunks), chunks_deleted=0, chunks_unchanged=0)

    async def set_repo_commit_sha(self, repo_id: str, commit_sha: str) -> None:
        if self.fail_commit_update:
            raise IndexingError("simulated commit metadata update failure")
        self.commit_shas.append((repo_id, commit_sha))

    async def delete_file(self, repo_id: str, path: str) -> int:
        self.deleted_paths.append(path)
        return 2 if path == "src/deleted.py" else 0

    async def delete_paths_not_in(self, repo_id: str, keep_paths: set[str]) -> int:
        return self.stale_deleted


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        **BASE_SETTINGS,
        REPOS_DIR=tmp_path / "repos",
        MODEL_CACHE_DIR=tmp_path / "models",
    )


def make_entry(root: Path, relative_path: str, content: bytes) -> TreeFile:
    file_path = root / relative_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_bytes(content)
    return TreeFile(
        path=relative_path,
        absolute_path=file_path,
        size_bytes=len(content),
        mode="100644",
    )


def make_pipeline(
    tmp_path: Path,
    entries: list[TreeFile],
    *,
    sha: str = SHA_ONE,
) -> tuple[IngestionPipeline, FileRepoRegistry, FakeGitLoader, FakeQdrantIndexer]:
    settings = make_settings(tmp_path)
    embedder = FakeEmbedder()
    git_loader = FakeGitLoader(entries, sha)
    indexer = FakeQdrantIndexer(embedder)
    registry = FileRepoRegistry(settings.REPOS_DIR / "registry.json")
    pipeline = IngestionPipeline(settings, registry, git_loader, embedder, indexer)
    return pipeline, registry, git_loader, indexer


@pytest.mark.asyncio
async def test_full_index_reports_skip_reasons_and_commits_registry_after_success(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "checkout"
    entries = [
        make_entry(
            source_root,
            "src/auth_service.py",
            b"def authenticate(user):\n    return user.is_active\n",
        ),
        make_entry(source_root, "secrets/cloud.py", b"KEY = 'AKIA1234567890ABCDEF'\n"),
        make_entry(source_root, ".env", b"SECRET=value\n"),
        TreeFile("src/escape.py", None, 18, "120000", is_symlink=True),
    ]
    pipeline, registry, _, indexer = make_pipeline(tmp_path, entries)
    progress: list[tuple[JobStage, int, int]] = []

    async def progress_cb(stage: JobStage, current: int, total: int) -> None:
        progress.append((stage, current, total))

    result = await pipeline.index_repo(REPO_URL, progress_cb=progress_cb)

    assert result.repo_id == REPO_ID
    assert result.from_sha is None
    assert result.to_sha == SHA_ONE
    assert result.mode == "full"
    assert result.files_seen == 4
    assert result.files_indexed == 1
    assert result.files_skipped_by_reason == {
        "environment_file": 1,
        "secret_detected": 1,
        "symlink": 1,
    }
    assert [path for path, _ in indexer.indexed] == ["src/auth_service.py"]
    assert indexer.commit_shas == [(REPO_ID, SHA_ONE)]
    assert {"secrets/cloud.py", ".env", "src/escape.py"} <= set(indexer.deleted_paths)
    record = await registry.get(REPO_ID)
    assert record is not None
    assert record.last_indexed_sha == SHA_ONE
    assert record.embed_model == FakeEmbedder.model_name
    assert progress[-1] == (JobStage.FINALIZING, 1, 1)
    assert set(result.timings_ms) == {
        "registry_ms",
        "clone_ms",
        "diff_ms",
        "tree_ms",
        "filter_ms",
        "chunk_ms",
        "embedding_ms",
        "upsert_ms",
        "delete_ms",
        "cleanup_ms",
        "total_ms",
    }


@pytest.mark.asyncio
async def test_same_sha_rerun_is_idempotent_without_reprocessing_files(tmp_path: Path) -> None:
    source_root = tmp_path / "checkout"
    entries = [
        make_entry(source_root, "src/auth_service.py", b"def authenticate():\n    return True\n")
    ]
    pipeline, registry, _, indexer = make_pipeline(tmp_path, entries)
    await pipeline.index_repo(REPO_URL)
    indexer.indexed.clear()

    result = await pipeline.index_repo(REPO_URL)

    assert result.mode == "incremental"
    assert result.from_sha == SHA_ONE
    assert result.to_sha == SHA_ONE
    assert result.files_seen == 0
    assert result.files_indexed == 0
    assert result.chunks_upserted == 0
    assert indexer.indexed == []
    assert indexer.commit_shas == [(REPO_ID, SHA_ONE), (REPO_ID, SHA_ONE)]
    record = await registry.get(REPO_ID)
    assert record is not None and record.last_indexed_sha == SHA_ONE


@pytest.mark.asyncio
async def test_incremental_run_indexes_only_changed_paths_and_deletes_removed_paths(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "checkout"
    old_entry = make_entry(source_root, "src/changed.py", b"VALUE = 'before'\n")
    untouched_entry = make_entry(source_root, "src/untouched.py", b"VALUE = 'same'\n")
    pipeline, registry, git_loader, indexer = make_pipeline(tmp_path, [old_entry, untouched_entry])
    await pipeline.index_repo(REPO_URL)
    indexer.indexed.clear()

    new_entry = make_entry(source_root, "src/changed.py", b"VALUE = 'after'\n")
    git_loader.entries = [new_entry, untouched_entry]
    git_loader.sha = SHA_TWO
    git_loader.changes = ChangedFiles(modified=("src/changed.py",), deleted=("src/deleted.py",))

    result = await pipeline.index_repo(REPO_URL)

    assert result.mode == "incremental"
    assert result.from_sha == SHA_ONE
    assert result.to_sha == SHA_TWO
    assert result.files_seen == 2
    assert result.files_indexed == 1
    assert [path for path, _ in indexer.indexed] == ["src/changed.py"]
    assert "src/deleted.py" in indexer.deleted_paths
    assert indexer.commit_shas[-1] == (REPO_ID, SHA_TWO)
    record = await registry.get(REPO_ID)
    assert record is not None and record.last_indexed_sha == SHA_TWO


@pytest.mark.asyncio
async def test_incremental_rename_indexes_new_path_and_deletes_old_path(tmp_path: Path) -> None:
    source_root = tmp_path / "checkout"
    old_entry = make_entry(source_root, "src/old_name.py", b"VALUE = 'before'\n")
    pipeline, registry, git_loader, indexer = make_pipeline(tmp_path, [old_entry])
    await pipeline.index_repo(REPO_URL)
    indexer.indexed.clear()

    renamed_entry = make_entry(source_root, "src/new_name.py", b"VALUE = 'after'\n")
    git_loader.entries = [renamed_entry]
    git_loader.sha = SHA_TWO
    git_loader.changes = ChangedFiles(added=("src/new_name.py",), deleted=("src/old_name.py",))

    result = await pipeline.index_repo(REPO_URL)

    assert result.mode == "incremental"
    assert [path for path, _ in indexer.indexed] == ["src/new_name.py"]
    assert "src/old_name.py" in indexer.deleted_paths
    record = await registry.get(REPO_ID)
    assert record is not None and record.last_indexed_sha == SHA_TWO


@pytest.mark.asyncio
async def test_incremental_diff_failure_falls_back_to_full_reindex(tmp_path: Path) -> None:
    source_root = tmp_path / "checkout"
    original = make_entry(source_root, "src/one.py", b"VALUE = 'one'\n")
    pipeline, registry, git_loader, indexer = make_pipeline(tmp_path, [original])
    await pipeline.index_repo(REPO_URL)
    next_entry = make_entry(source_root, "src/two.py", b"VALUE = 'two'\n")
    git_loader.entries = [original, next_entry]
    git_loader.sha = SHA_TWO
    git_loader.diff_error = GitOperationError("shallow boundary")

    result = await pipeline.index_repo(REPO_URL)

    assert result.mode == "full"
    assert "incremental_diff_failed" in result.full_reindex_reasons
    assert {path for path, _ in indexer.indexed} == {"src/one.py", "src/two.py"}
    record = await registry.get(REPO_ID)
    assert record is not None and record.last_indexed_sha == SHA_TWO


@pytest.mark.asyncio
async def test_failed_index_does_not_advance_registry_sha(tmp_path: Path) -> None:
    source_root = tmp_path / "checkout"
    first = make_entry(source_root, "src/one.py", b"VALUE = 'one'\n")
    pipeline, registry, git_loader, indexer = make_pipeline(tmp_path, [first])
    await pipeline.index_repo(REPO_URL)
    git_loader.entries = [make_entry(source_root, "src/one.py", b"VALUE = 'two'\n")]
    git_loader.sha = SHA_TWO
    git_loader.changes = ChangedFiles(modified=("src/one.py",))
    indexer.fail_index = True

    with pytest.raises(IndexingError):
        await pipeline.index_repo(REPO_URL)

    record = await registry.get(REPO_ID)
    assert record is not None and record.last_indexed_sha == SHA_ONE


@pytest.mark.asyncio
async def test_failed_commit_metadata_update_does_not_advance_registry_sha(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "checkout"
    first = make_entry(source_root, "src/one.py", b"VALUE = 'one'\n")
    pipeline, registry, git_loader, indexer = make_pipeline(tmp_path, [first])
    await pipeline.index_repo(REPO_URL)
    git_loader.sha = SHA_TWO
    git_loader.changes = ChangedFiles()
    indexer.fail_commit_update = True

    with pytest.raises(IndexingError, match="commit metadata update failure"):
        await pipeline.index_repo(REPO_URL)

    record = await registry.get(REPO_ID)
    assert record is not None and record.last_indexed_sha == SHA_ONE


@pytest.mark.asyncio
async def test_exact_revision_requires_a_forced_full_reindex(tmp_path: Path) -> None:
    entry = make_entry(tmp_path / "checkout", "src/one.py", b"VALUE = 'one'\n")
    pipeline, _registry, git_loader, _indexer = make_pipeline(tmp_path, [entry])

    with pytest.raises(ValueError, match="force_full=True"):
        await pipeline.index_repo(REPO_URL, revision=SHA_ONE)

    assert git_loader.clone_calls == []


@pytest.mark.asyncio
async def test_exact_revision_is_checked_out_and_fully_indexed(tmp_path: Path) -> None:
    entry = make_entry(tmp_path / "checkout", "src/one.py", b"VALUE = 'one'\n")
    pipeline, registry, git_loader, indexer = make_pipeline(tmp_path, [entry])

    result = await pipeline.index_repo(REPO_URL, force_full=True, revision=SHA_ONE)

    assert result.mode == "full"
    assert result.to_sha == SHA_ONE
    assert git_loader.clone_calls == [(REPO_URL, SHA_ONE)]
    assert [path for path, _chunks in indexer.indexed] == ["src/one.py"]
    record = await registry.get(REPO_ID)
    assert record is not None and record.last_indexed_sha == SHA_ONE
