"""Local-Git tests for safe shallow clone, diff parsing, and tree validation."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.errors import GitOperationError, LocalRepositoryDisabledError, RepositoryLimitError
from app.ingestion.git_loader import GitLoader
from app.ingestion.url_validator import parse_github_url

BASE_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
    "REDIS_URL": "redis://localhost:6379/0",
    "QDRANT_URL": "http://localhost:6333",
}
REPO_URL = "https://github.com/example/git-loader-fixture"


def git(cwd: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(cwd), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def init_repo(path: Path, files: dict[str, str]) -> None:
    path.mkdir(parents=True)
    subprocess.run(
        ["git", "init", "--initial-branch=main", str(path)], check=True, capture_output=True
    )
    git(path, "config", "user.email", "phase1-tests@example.invalid")
    git(path, "config", "user.name", "Phase 1 Test")
    for relative_path, content in files.items():
        destination = path / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
    git(path, "add", "--all")
    git(path, "commit", "-m", "initial fixture")


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        **BASE_SETTINGS,
        REPOS_DIR=tmp_path / "clones",
        **overrides,
    )


@pytest.mark.asyncio
async def test_local_clone_diff_add_modify_delete_and_rename(tmp_path: Path) -> None:
    source = tmp_path / "source"
    init_repo(
        source,
        {
            "change.py": "VALUE = 'before'\n",
            "delete.py": "REMOVE = True\n",
            "rename_old.py": "SAME = True\n",
        },
    )
    settings = make_settings(tmp_path, ALLOW_LOCAL=True)
    loader = GitLoader(settings)

    old_sha = await loader.ensure_clone(REPO_URL, "main", local_path=source)
    old_entries = await loader.list_files(old_sha)
    assert {entry.path for entry in old_entries} == {"change.py", "delete.py", "rename_old.py"}

    (source / "change.py").write_text("VALUE = 'after'\n", encoding="utf-8")
    (source / "delete.py").unlink()
    git(source, "mv", "rename_old.py", "rename_new.py")
    (source / "new.py").write_text("NEW = True\n", encoding="utf-8")
    git(source, "add", "--all")
    git(source, "commit", "-m", "update fixture")

    new_sha = await loader.ensure_clone(REPO_URL, "main", local_path=source)
    changes = await loader.changed_files(old_sha, new_sha)
    current_entries = await loader.list_files(new_sha)

    assert new_sha != old_sha
    assert changes.added == ("new.py", "rename_new.py")
    assert changes.modified == ("change.py",)
    assert changes.deleted == ("delete.py", "rename_old.py")
    assert {entry.path for entry in current_entries} == {"change.py", "new.py", "rename_new.py"}
    assert all(entry.absolute_path is not None for entry in current_entries)


def test_local_path_is_disabled_by_default(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    loader = GitLoader(make_settings(tmp_path))

    async def run() -> None:
        await loader.ensure_clone(REPO_URL, local_path=source)

    with pytest.raises(LocalRepositoryDisabledError):
        __import__("asyncio").run(run())


@pytest.mark.asyncio
async def test_symlinks_are_listed_for_reporting_but_never_resolved_or_read(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    init_repo(source, {"normal.py": "VALUE = 1\n"})
    outside = tmp_path / "outside.txt"
    outside.write_text("outside secret", encoding="utf-8")
    os.symlink(outside, source / "escape.py")
    git(source, "add", "escape.py")
    git(source, "commit", "-m", "add symlink")
    loader = GitLoader(make_settings(tmp_path, ALLOW_LOCAL=True))

    sha = await loader.ensure_clone(REPO_URL, local_path=source)
    entries = await loader.list_files(sha)
    symlink = next(entry for entry in entries if entry.path == "escape.py")

    assert symlink.is_symlink is True
    assert symlink.absolute_path is None
    assert next(entry for entry in entries if entry.path == "normal.py").absolute_path is not None


@pytest.mark.asyncio
async def test_repository_file_limit_is_enforced(tmp_path: Path) -> None:
    source = tmp_path / "source"
    init_repo(source, {"one.py": "ONE = 1\n", "two.py": "TWO = 2\n"})
    loader = GitLoader(make_settings(tmp_path, ALLOW_LOCAL=True, MAX_FILES=1))

    with pytest.raises(RepositoryLimitError, match="tracked-file limit"):
        await loader.ensure_clone(REPO_URL, local_path=source)


def test_branch_names_are_validated_before_clone(tmp_path: Path) -> None:
    loader = GitLoader(make_settings(tmp_path))

    async def run() -> None:
        await loader.ensure_clone(REPO_URL, branch="--upload-pack=evil")

    with pytest.raises(GitOperationError, match="Branch name is invalid"):
        __import__("asyncio").run(run())


def test_url_identity_matches_clone_directory_contract() -> None:
    identity = parse_github_url(REPO_URL)

    assert identity.repo_id
    assert identity.canonical_url == REPO_URL
