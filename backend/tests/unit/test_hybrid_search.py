"""Repository-scoped nested-prefetch and RRF request-shape tests."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from app.retrieval import hybrid_search


@dataclass(frozen=True)
class FakePrefetch:
    query: object
    using: str
    filter: object
    limit: int
    params: object | None = None


@dataclass(frozen=True)
class FakeSearchParams:
    exact: bool


@dataclass(frozen=True)
class FakeSparseVector:
    indices: list[int]
    values: list[float]


@dataclass(frozen=True)
class FakeFusionQuery:
    fusion: object


class FakeFusion:
    RRF = object()


class FakeQdrantModels:
    Prefetch = FakePrefetch
    SearchParams = FakeSearchParams
    SparseVector = FakeSparseVector
    FusionQuery = FakeFusionQuery
    Fusion = FakeFusion


class FakeQdrantClient:
    def __init__(self, points: list[object] | None = None) -> None:
        self.points = points or []
        self.query_kwargs: dict[str, Any] | None = None
        self.error: Exception | None = None

    async def query_points(self, **kwargs: Any) -> object:
        self.query_kwargs = kwargs
        if self.error is not None:
            raise self.error
        return SimpleNamespace(points=self.points)


def _point(
    *,
    point_id: str = "point-1",
    repo_id: str = "repo-a",
    language: str = "python",
) -> object:
    return SimpleNamespace(
        id=point_id,
        score=0.42,
        payload={
            "repo_id": repo_id,
            "commit_sha": "a" * 40,
            "path": "src/auth.py",
            "language": language,
            "start_line": 4,
            "end_line": 6,
            "text": "def authenticate_user(user): ...",
            "header": "# src/auth.py | def authenticate_user",
        },
    )


@pytest.mark.asyncio
async def test_dense_and_sparse_prefetches_share_nested_tenant_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant_filter = object()
    filter_calls: list[tuple[str, str | None]] = []

    def fake_filter(repo_id: str, *, language: str | None = None) -> object:
        filter_calls.append((repo_id, language))
        return tenant_filter

    monkeypatch.setattr(hybrid_search, "build_filter", fake_filter)
    monkeypatch.setattr(hybrid_search, "_qdrant_models", lambda: FakeQdrantModels)
    client = FakeQdrantClient([_point()])
    searcher = hybrid_search.HybridSearcher(
        client,
        "chunks",
        retrieve_k=50,
        exact_search=True,
    )

    hits = await searcher.search(
        "repo-a",
        [0.25, 0.5, 0.75],
        "find authenticateUser",
        additional_sparse_tokens=("authenticateUser", "SessionStore"),
        language="python",
    )

    assert len(hits) == 1
    assert filter_calls == [("repo-a", "python")]
    assert client.query_kwargs is not None
    kwargs = client.query_kwargs
    assert kwargs["collection_name"] == "chunks"
    prefetches = kwargs["prefetch"]
    assert len(prefetches) == 2
    dense, sparse = prefetches
    assert dense.using == "dense"
    assert dense.query == [0.25, 0.5, 0.75]
    assert dense.params == FakeSearchParams(exact=True)
    assert sparse.using == "bm25"
    assert isinstance(sparse.query, FakeSparseVector)
    assert all(value == 1.0 for value in sparse.query.values)
    assert len(sparse.query.indices) == len(set(sparse.query.indices))
    assert dense.limit == sparse.limit == 50
    assert dense.filter is tenant_filter
    assert sparse.filter is tenant_filter
    assert kwargs["query_filter"] is tenant_filter
    assert kwargs["query"].fusion is FakeFusion.RRF
    assert kwargs["with_payload"] is True
    assert kwargs["with_vectors"] is False


@pytest.mark.asyncio
async def test_hybrid_search_defaults_to_repo_only_filter_and_types_client_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant_filter = {"repo_id": "repo-a"}
    calls: list[str] = []

    def fake_filter(repo_id: str) -> object:
        calls.append(repo_id)
        return tenant_filter

    monkeypatch.setattr(hybrid_search, "build_filter", fake_filter)
    monkeypatch.setattr(hybrid_search, "_qdrant_models", lambda: FakeQdrantModels)
    client = FakeQdrantClient()
    searcher = hybrid_search.HybridSearcher(client, "chunks", retrieve_k=7)
    await searcher.search("repo-a", [1.0, 0.0], "exactIdentifier")

    assert calls == ["repo-a"]
    assert client.query_kwargs is not None
    assert all(prefetch.filter is tenant_filter for prefetch in client.query_kwargs["prefetch"])
    assert all(prefetch.limit == 7 for prefetch in client.query_kwargs["prefetch"])

    client.error = OSError("connection failed")
    with pytest.raises(hybrid_search.HybridSearchError, match="hybrid search failed"):
        await searcher.search("repo-a", [1.0, 0.0], "exactIdentifier")


@pytest.mark.parametrize(
    "repo_id,query_vector,sparse_query,limit",
    [
        ("", [1.0], "identifier", None),
        (" repo-a ", [1.0], "identifier", None),
        ("repo-a", [], "identifier", None),
        ("repo-a", [float("nan")], "identifier", None),
        ("repo-a", [True], "identifier", None),
        ("repo-a", [1.0], "!!!", None),
        ("repo-a", [1.0], "identifier", 0),
    ],
)
def test_hybrid_search_rejects_invalid_inputs(
    repo_id: str,
    query_vector: list[float],
    sparse_query: str,
    limit: int | None,
) -> None:
    searcher = hybrid_search.HybridSearcher(FakeQdrantClient(), "chunks")

    with pytest.raises(ValueError):
        import asyncio

        asyncio.run(searcher.search(repo_id, query_vector, sparse_query, limit=limit))
