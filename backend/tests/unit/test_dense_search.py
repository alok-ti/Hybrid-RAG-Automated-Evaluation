"""Unit tests for repo-scoped named-vector dense-only Qdrant search."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from app.retrieval import dense_search


@dataclass(frozen=True)
class FakeNamedVector:
    name: str
    vector: list[float]


@dataclass(frozen=True)
class FakeSearchParams:
    exact: bool


class FakeQdrantModels:
    NamedVector = FakeNamedVector
    SearchParams = FakeSearchParams


class FakeQdrantClient:
    def __init__(self, points: list[object] | None = None) -> None:
        self.points = points or []
        self.search_kwargs: dict[str, Any] | None = None
        self.error: Exception | None = None

    async def search(self, **kwargs: Any) -> list[object]:
        self.search_kwargs = kwargs
        if self.error is not None:
            raise self.error
        return self.points


def _point(
    point_id: str = "point-1",
    *,
    repo_id: str = "repo-a",
    path: str = "src/auth.py",
    start_line: int = 4,
    end_line: int = 6,
) -> object:
    return SimpleNamespace(
        id=point_id,
        score=0.875,
        payload={
            "repo_id": repo_id,
            "commit_sha": "a" * 40,
            "path": path,
            "start_line": start_line,
            "end_line": end_line,
            "text": "def authenticate(user): ...",
        },
    )


def _patch_qdrant_models(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    filter_repo_ids: list[str] = []

    def fake_build_filter(*, repo_id: str) -> object:
        filter_repo_ids.append(repo_id)
        return {"repo_id": repo_id}

    monkeypatch.setattr(dense_search, "import_module", lambda _name: FakeQdrantModels)
    monkeypatch.setattr(dense_search, "build_filter", fake_build_filter)
    return filter_repo_ids


@pytest.mark.asyncio
async def test_search_uses_repo_filter_named_dense_vector_and_exact_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    filter_repo_ids = _patch_qdrant_models(monkeypatch)
    client = FakeQdrantClient([_point()])
    searcher = dense_search.DenseSearcher(
        client, collection_name="chunks", vector_name="dense-v2", exact_search=True
    )

    hits = await searcher.search("repo-a", [0.5, 1, 0], limit=4)

    assert filter_repo_ids == ["repo-a"]
    assert client.search_kwargs is not None
    assert client.search_kwargs["collection_name"] == "chunks"
    assert client.search_kwargs["query_vector"] == FakeNamedVector("dense-v2", [0.5, 1.0, 0.0])
    assert client.search_kwargs["query_filter"] == {"repo_id": "repo-a"}
    assert client.search_kwargs["search_params"] == FakeSearchParams(exact=True)
    assert client.search_kwargs["limit"] == 4
    assert client.search_kwargs["with_vectors"] is False
    assert hits[0].repo_id == "repo-a"
    assert hits[0].commit_sha == "a" * 40
    assert hits[0].span.path == "src/auth.py"
    assert (hits[0].span.start_line, hits[0].span.end_line) == (4, 6)
    assert hits[0].score == 0.875


@pytest.mark.asyncio
async def test_exact_search_is_configurable_and_repo_escape_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_qdrant_models(monkeypatch)
    client = FakeQdrantClient([_point(repo_id="repo-b")])
    searcher = dense_search.DenseSearcher(client, collection_name="chunks", exact_search=False)

    with pytest.raises(dense_search.DenseSearchError, match="escaped repository filter"):
        await searcher.search("repo-a", [1.0, 0.0, 0.0])
    assert client.search_kwargs is not None
    assert client.search_kwargs["search_params"] == FakeSearchParams(exact=False)


@pytest.mark.asyncio
async def test_malformed_payload_and_client_errors_are_typed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_qdrant_models(monkeypatch)
    malformed_client = FakeQdrantClient([_point(start_line=0)])
    searcher = dense_search.DenseSearcher(malformed_client, collection_name="chunks")
    with pytest.raises(dense_search.DenseSearchError, match="invalid line payload"):
        await searcher.search("repo-a", [1.0, 0.0])

    failing_client = FakeQdrantClient()
    failing_client.error = OSError("network unavailable")
    failing_searcher = dense_search.DenseSearcher(failing_client, collection_name="chunks")
    with pytest.raises(dense_search.DenseSearchError, match="dense search failed"):
        await failing_searcher.search("repo-a", [1.0, 0.0])


@pytest.mark.asyncio
async def test_search_rejects_payload_without_indexed_commit_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_qdrant_models(monkeypatch)
    point = _point()
    assert isinstance(point.payload, dict)
    point.payload.pop("commit_sha")
    searcher = dense_search.DenseSearcher(
        FakeQdrantClient([point]),
        collection_name="chunks",
    )

    with pytest.raises(dense_search.DenseSearchError, match="commit_sha"):
        await searcher.search("repo-a", [1.0, 0.0, 0.0])


@pytest.mark.parametrize(
    "repo_id,vector,limit",
    [
        ("", [1.0], None),
        (" repo-a ", [1.0], None),
        ("repo-a", [], None),
        ("repo-a", [float("nan")], None),
        ("repo-a", [10**1000], None),
        ("repo-a", [True], None),
        ("repo-a", [1.0], 0),
    ],
)
def test_search_rejects_invalid_inputs(
    repo_id: str, vector: list[float], limit: int | None
) -> None:
    searcher = dense_search.DenseSearcher(FakeQdrantClient(), collection_name="chunks")

    with pytest.raises(ValueError):
        import asyncio

        asyncio.run(searcher.search(repo_id, vector, limit=limit))


def test_searcher_rejects_invalid_configuration() -> None:
    client = FakeQdrantClient()

    for kwargs in (
        {"collection_name": ""},
        {"collection_name": "chunks", "default_limit": 0},
        {"collection_name": "chunks", "exact_search": 1},
        {"collection_name": "chunks", "score_threshold": 2.0},
        {"collection_name": "chunks", "score_threshold": True},
    ):
        with pytest.raises(ValueError):
            dense_search.DenseSearcher(client, **kwargs)  # type: ignore[arg-type]
