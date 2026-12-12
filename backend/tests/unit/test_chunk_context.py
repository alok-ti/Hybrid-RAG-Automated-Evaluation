"""Hostile Qdrant payloads cannot escape Git context or cross repository scope."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID

import pytest

from app.api.routes import repos as repo_routes
from app.api.routes.repos import build_chunk_context_response
from app.core.errors import NotFoundError

REPO_ID = UUID("2ca56b8a-ff38-5033-a6d8-03ecfe5c4576")
CHUNK_ID = UUID("19eeab39-4ebf-56e9-bfa0-4c50d8fd26be")
COMMIT_SHA = "a" * 40


class FakeGitReader:
    """Record safe Git reads without touching the filesystem or invoking Git."""

    def __init__(self, content: bytes = b"one\ntwo\nthree\nfour\nfive\n") -> None:
        self.content = content
        self.reads: list[tuple[str, str, str]] = []

    async def read_file_at_sha(self, repo_id: str, sha: str, path: str) -> bytes:
        self.reads.append((repo_id, sha, path))
        return self.content


def _payload(**overrides: object) -> dict[str, object]:
    return {
        "repo_id": str(REPO_ID),
        "commit_sha": COMMIT_SHA,
        "path": "src/auth.py",
        "start_line": 2,
        "end_line": 3,
        **overrides,
    }


@pytest.mark.asyncio
async def test_chunk_context_returns_bounded_exact_commit_lines() -> None:
    git = FakeGitReader()

    response = await build_chunk_context_response(
        repo_id=REPO_ID,
        chunk_id=CHUNK_ID,
        commit_sha=COMMIT_SHA,
        payload=_payload(),
        git_loader=git,
        context_lines=1,
    )

    assert [line.line_number for line in response.lines] == [1, 2, 3, 4]
    assert [line.text for line in response.lines] == ["one", "two", "three", "four"]
    assert [line.is_chunk_line for line in response.lines] == [False, True, True, False]
    assert git.reads == [(str(REPO_ID), COMMIT_SHA, "src/auth.py")]


@pytest.mark.asyncio
async def test_chunk_lookup_uses_repository_and_point_id_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    filters: list[tuple[str, list[str]]] = []
    sentinel_filter = object()

    def build_tenant_filter(repo_id: str, *, point_ids: list[str]) -> object:
        filters.append((repo_id, point_ids))
        return sentinel_filter

    async def get_registered_repo(_session: object, repo_id: UUID) -> object:
        assert repo_id == REPO_ID
        return SimpleNamespace(last_indexed_sha=COMMIT_SHA)

    class SessionContext:
        async def __aenter__(self) -> object:
            return object()

        async def __aexit__(self, *_exc: object) -> None:
            return None

    class FakeQdrant:
        def __init__(self) -> None:
            self.scroll_filter: object | None = None
            self.arguments: dict[str, object] = {}

        async def scroll(self, **kwargs: object) -> tuple[list[object], None]:
            self.arguments = kwargs
            self.scroll_filter = kwargs["scroll_filter"]
            return [SimpleNamespace(payload=_payload())], None

    monkeypatch.setattr(repo_routes, "build_filter", build_tenant_filter)
    monkeypatch.setattr(repo_routes, "get_repo", get_registered_repo)
    qdrant = FakeQdrant()
    git = FakeGitReader()
    app = SimpleNamespace(
        state=SimpleNamespace(
            session_factory=SessionContext,
            qdrant=qdrant,
            collection_name="code_chunks_test_384",
            git_loader=git,
        )
    )
    request = SimpleNamespace(app=app)

    response = await repo_routes.safe_chunk_context(
        REPO_ID,
        CHUNK_ID,
        request,
        context_lines=1,
    )

    assert filters == [(str(REPO_ID), [str(CHUNK_ID)])]
    assert qdrant.scroll_filter is sentinel_filter
    assert qdrant.arguments["limit"] == 1
    assert response.repo_id == REPO_ID
    assert git.reads == [(str(REPO_ID), COMMIT_SHA, "src/auth.py")]


@pytest.mark.parametrize(
    "path",
    [
        "/etc/passwd",
        "../../etc/passwd",
        "src/../../etc/passwd",
        "..\\\\outside.txt",
        "\\x00outside.txt",
        "",
    ],
)
@pytest.mark.asyncio
async def test_hostile_qdrant_paths_are_rejected_before_any_git_read(path: str) -> None:
    git = FakeGitReader()

    with pytest.raises(NotFoundError):
        await build_chunk_context_response(
            repo_id=REPO_ID,
            chunk_id=CHUNK_ID,
            commit_sha=COMMIT_SHA,
            payload=_payload(path=path),
            git_loader=git,
            context_lines=3,
        )

    assert git.reads == []


@pytest.mark.asyncio
async def test_chunk_payload_for_another_tenant_or_revision_is_hidden() -> None:
    git = FakeGitReader()
    foreign = _payload(repo_id=str(UUID("d1c73a52-2a8a-5719-a8b6-6f28c68b4147")))

    with pytest.raises(NotFoundError):
        await build_chunk_context_response(
            repo_id=REPO_ID,
            chunk_id=CHUNK_ID,
            commit_sha=COMMIT_SHA,
            payload=foreign,
            git_loader=git,
            context_lines=3,
        )

    assert git.reads == []
