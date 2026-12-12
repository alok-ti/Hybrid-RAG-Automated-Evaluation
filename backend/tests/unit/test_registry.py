"""Tests for the atomic C11 file-backed repository registry."""

import json
from pathlib import Path

import pytest

from app.core.errors import RepoRegistryError
from app.db.registry import FileRepoRegistry, RepoRecord

REPO_A = "e87c4b4d-7e9a-52dd-a62c-03496355e059"
REPO_B = "196e4386-d255-59a4-b595-4644ef0f1d2e"


def make_record(repo_id: str, canonical_url: str) -> RepoRecord:
    owner, name = canonical_url.removeprefix("https://github.com/").split("/", maxsplit=1)
    return RepoRecord(repo_id=repo_id, canonical_url=canonical_url, owner=owner, name=name)


@pytest.mark.asyncio
async def test_registry_implements_c11_and_preserves_indexed_state(tmp_path: Path) -> None:
    registry_path = tmp_path / "nested" / "repos.json"
    registry = FileRepoRegistry(registry_path)
    first = make_record(REPO_A, "https://github.com/example/repo-a")
    second = make_record(REPO_B, "https://github.com/example/repo-b")

    assert await registry.get(REPO_A) is None
    await registry.upsert(first)
    await registry.set_indexed(REPO_A, "a" * 40, "BAAI/bge-small-en-v1.5", "tree-sitter-v1")
    await registry.upsert(
        RepoRecord(
            repo_id=REPO_A,
            canonical_url=first.canonical_url,
            owner=first.owner,
            name=first.name,
        )
    )
    await registry.upsert(second)

    stored = await registry.get(REPO_A)
    assert stored is not None
    assert stored.last_indexed_sha == "a" * 40
    assert stored.embed_model == "BAAI/bge-small-en-v1.5"
    assert stored.chunker_version == "tree-sitter-v1"
    assert [record.repo_id for record in await registry.list()] == [REPO_A, REPO_B]
    assert await registry.delete(REPO_B) is True
    assert await registry.delete(REPO_B) is False

    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert set(payload["repos"]) == {REPO_A}
    assert list(registry_path.parent.glob("*.tmp")) == []
    assert list(registry_path.parent.glob(".*.tmp")) == []


@pytest.mark.asyncio
async def test_registry_rejects_identity_not_derived_from_canonical_url(tmp_path: Path) -> None:
    registry = FileRepoRegistry(tmp_path / "repos.json")
    inconsistent = make_record(REPO_B, "https://github.com/example/repo-a")

    with pytest.raises(RepoRegistryError, match="record is invalid"):
        await registry.upsert(inconsistent)


@pytest.mark.asyncio
async def test_registry_rejects_corrupt_json_instead_of_silently_resetting(
    tmp_path: Path,
) -> None:
    registry_path = tmp_path / "repos.json"
    registry_path.write_text("{not-json", encoding="utf-8")
    registry = FileRepoRegistry(registry_path)

    with pytest.raises(RepoRegistryError, match="unreadable"):
        await registry.list()


@pytest.mark.asyncio
async def test_set_indexed_requires_an_existing_record(tmp_path: Path) -> None:
    registry = FileRepoRegistry(tmp_path / "repos.json")

    with pytest.raises(RepoRegistryError, match="unregistered"):
        await registry.set_indexed(REPO_A, "b" * 40, "model", "version")


@pytest.mark.asyncio
async def test_failed_atomic_replace_keeps_previous_registry_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry_path = tmp_path / "repos.json"
    registry = FileRepoRegistry(registry_path)
    first = make_record(REPO_A, "https://github.com/example/repo-a")
    await registry.upsert(first)
    before = registry_path.read_bytes()

    def fail_replace(source: str | bytes | Path, destination: str | bytes | Path) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr("app.db.registry.os.replace", fail_replace)

    with pytest.raises(RepoRegistryError, match="could not be written"):
        await registry.upsert(make_record(REPO_B, "https://github.com/example/repo-b"))

    assert registry_path.read_bytes() == before
