"""Safe Git loader tests for immutable revisions, paths, diffs, and size bounds."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.errors import GitOperationError, LocalRepositoryDisabledError, RepositoryLimitError
from app.ingestion.git_loader import (
    GitLoader,
    _parse_changed_files,
    validate_repository_path,
)
from app.ingestion.url_validator import parse_github_url

_PINNED_URL = "https://github.com/pallets/flask"


def _git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def _new_git_repository(repository: Path) -> str:
    repository.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "--quiet", str(repository)], check=True)
    _git(repository, "config", "user.name", "Git Loader Test")
    _git(repository, "config", "user.email", "git-loader@example.invalid")
    return _git(repository, "rev-parse", "--show-toplevel")


def _commit(repository: Path, message: str) -> str:
    _git(repository, "add", "--all")
    subprocess.run(
        ["git", "-C", str(repository), "commit", "--quiet", "-m", message],
        check=True,
    )
    return _git(repository, "rev-parse", "HEAD")


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "_env_file": None,
        "DATABASE_URL": "postgresql+asyncpg://test:test@localhost:5432/test",
        "REDIS_URL": "redis://localhost:6379/0",
        "QDRANT_URL": "http://localhost:6333",
        "DATA_DIR": tmp_path / "data",
        "REPOS_DIR": tmp_path / "repos",
        "MODEL_CACHE_DIR": tmp_path / "models",
    }
    values.update(overrides)
    return Settings(**values)


def test_ensure_clone_checks_out_the_requested_full_commit_sha(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _new_git_repository(source)
    source_file = source / "src" / "module.py"
    source_file.parent.mkdir(parents=True)
    source_file.write_text("value = 'first'\n", encoding="utf-8")
    first_commit = _commit(source, "first source state")
    source_file.write_text("value = 'second'\n", encoding="utf-8")
    second_commit = _commit(source, "second source state")
    loader = GitLoader(_settings(tmp_path, ALLOW_LOCAL=True))

    selected_sha = asyncio.run(
        loader.ensure_clone(_PINNED_URL, revision=first_commit, local_path=source)
    )
    repo_path = loader.repo_root / parse_github_url(_PINNED_URL).repo_id

    assert first_commit != second_commit
    assert selected_sha == first_commit
    assert _git(repo_path, "rev-parse", "HEAD") == first_commit
    assert (repo_path / "src/module.py").read_text(encoding="utf-8") == "value = 'first'\n"


def test_ensure_clone_rejects_unsafe_revision_selectors_before_git(tmp_path: Path) -> None:
    loader = GitLoader(_settings(tmp_path, ALLOW_LOCAL=True))
    with pytest.raises(GitOperationError, match="full lowercase SHA-1"):
        asyncio.run(loader.ensure_clone(_PINNED_URL, revision="A" * 40))
    with pytest.raises(GitOperationError, match="mutually exclusive"):
        asyncio.run(loader.ensure_clone(_PINNED_URL, branch="main", revision="a" * 40))
    with pytest.raises(GitOperationError, match="full lowercase SHA-1"):
        asyncio.run(loader.ensure_clone(_PINNED_URL, revision="abc123"))


def test_ensure_clone_rejects_local_sources_when_local_mode_is_disabled(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _new_git_repository(source)
    loader = GitLoader(_settings(tmp_path, ALLOW_LOCAL=False))

    with pytest.raises(LocalRepositoryDisabledError):
        asyncio.run(loader.ensure_clone(_PINNED_URL, local_path=source))


def test_safe_file_read_is_commit_pinned_and_requires_a_tracked_regular_blob(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _new_git_repository(source)
    source_file = source / "src" / "code.py"
    source_file.parent.mkdir(parents=True)
    source_file.write_text("answer = 42\n", encoding="utf-8")
    commit = _commit(source, "source")
    loader = GitLoader(_settings(tmp_path, ALLOW_LOCAL=True))
    repo_id = parse_github_url(_PINNED_URL).repo_id
    asyncio.run(loader.ensure_clone(_PINNED_URL, revision=commit, local_path=source))

    content = asyncio.run(loader.read_file_at_sha(repo_id, commit, "src/code.py"))

    assert content == b"answer = 42\n"
    with pytest.raises(GitOperationError, match="single tracked file"):
        asyncio.run(loader.read_file_at_sha(repo_id, commit, "src/missing.py"))
    with pytest.raises(GitOperationError, match="safe|path"):
        asyncio.run(loader.read_file_at_sha(repo_id, commit, "../outside.py"))


def test_list_files_respects_tracked_file_limit(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _new_git_repository(source)
    (source / "one.py").write_text("one\n", encoding="utf-8")
    (source / "two.py").write_text("two\n", encoding="utf-8")
    commit = _commit(source, "two files")
    settings = _settings(tmp_path, ALLOW_LOCAL=True, MAX_FILES=10)
    loader = GitLoader(settings)
    asyncio.run(loader.ensure_clone(_PINNED_URL, revision=commit, local_path=source))
    settings.MAX_FILES = 1

    with pytest.raises(RepositoryLimitError, match="tracked-file limit"):
        asyncio.run(loader.list_files(commit, repo_id=parse_github_url(_PINNED_URL).repo_id))


def test_list_files_respects_total_repository_source_size_limit(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _new_git_repository(source)
    large_file = source / "large.py"
    large_file.write_bytes(b"x" * (1024 * 1024 + 1))
    commit = _commit(source, "oversized repository")
    loader = GitLoader(_settings(tmp_path, ALLOW_LOCAL=True, MAX_REPO_MB=1, MAX_FILES=10))

    with pytest.raises(RepositoryLimitError, match="source-size limit"):
        asyncio.run(loader.ensure_clone(_PINNED_URL, revision=commit, local_path=source))
    assert not (loader.repo_root / parse_github_url(_PINNED_URL).repo_id).exists()


def test_git_subprocess_timeout_is_hard_and_uses_safe_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.ingestion import git_loader

    class HangingGitProcess:
        pid = 12345
        returncode: int | None = None

        def __init__(self) -> None:
            self.calls = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            self.calls += 1
            if self.calls == 1:
                await asyncio.Event().wait()
            return b"", b""

    process = HangingGitProcess()

    async def create_process(*_args: object, **_kwargs: object) -> HangingGitProcess:
        return process

    def kill_process(selected: HangingGitProcess) -> None:
        selected.returncode = -9

    monkeypatch.setattr(git_loader.asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(git_loader, "_kill_process", kill_process)
    loader = GitLoader(_settings(Path("/tmp")))
    loader.timeout_seconds = 0.01

    with pytest.raises(GitOperationError, match="hard timeout"):
        asyncio.run(loader._run_git(["status"], cwd=None, repo_id="repo", stage="test_timeout"))
    assert process.returncode == -9
    assert process.calls == 2


def test_safe_path_validation_and_git_diff_status_parser() -> None:
    for path in ("", "/absolute.py", "../escape.py", "a/../b.py", "a\\b.py", "a.py\0"):
        with pytest.raises(GitOperationError):
            validate_repository_path(path)
    validate_repository_path("src/module.py")

    changes = _parse_changed_files(
        b"A\0added.py\0M\0changed.py\0D\0deleted.py\0R100\0old.py\0new.py\0"
    )
    assert changes.added == ("added.py", "new.py")
    assert changes.modified == ("changed.py",)
    assert changes.deleted == ("deleted.py", "old.py")
    with pytest.raises(GitOperationError, match="Unsupported Git diff status"):
        _parse_changed_files(b"U\0unmerged.py\0")


def test_remove_clone_only_removes_the_requested_repository_directory(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _new_git_repository(source)
    (source / "readme.txt").write_text("hello\n", encoding="utf-8")
    commit = _commit(source, "source")
    loader = GitLoader(_settings(tmp_path, ALLOW_LOCAL=True))
    repo_id = parse_github_url(_PINNED_URL).repo_id
    asyncio.run(loader.ensure_clone(_PINNED_URL, revision=commit, local_path=source))
    repo_path = loader.repo_root / repo_id

    assert asyncio.run(loader.remove_clone(repo_id)) is True
    assert not repo_path.exists()
    assert asyncio.run(loader.remove_clone(repo_id)) is False


def test_repository_identity_and_full_sha_are_checked_before_git_command() -> None:
    loader = GitLoader(_settings(Path("/tmp"), ALLOW_LOCAL=True))
    with pytest.raises(GitOperationError, match="full hexadecimal object ID"):
        asyncio.run(
            loader.changed_files("short", "a" * 40, repo_id="624472f2-43b0-50ba-9afc-4ca2e5fbbff6")
        )
