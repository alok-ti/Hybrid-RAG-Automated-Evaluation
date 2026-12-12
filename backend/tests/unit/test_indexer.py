"""Unit tests for idempotent Qdrant file indexing with a faithful client fake."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast
from uuid import NAMESPACE_URL, uuid5

import pytest

from app.core.errors import CollectionConfigurationError, IndexingError
from app.ingestion.chunker.ast_chunker import AstChunker
from app.ingestion.chunker.models import Chunk, TokenCounter
from app.ingestion.indexer import QdrantIndexer, collection_name_for_model
from app.retrieval import filters

REPO_A = str(uuid5(NAMESPACE_URL, "https://github.com/example/repo-a"))
REPO_B = str(uuid5(NAMESPACE_URL, "https://github.com/example/repo-b"))
COMMIT_SHA = "c" * 40


@dataclass(frozen=True)
class FakeMatchValue:
    value: object


@dataclass(frozen=True)
class FakeFieldCondition:
    key: str
    match: FakeMatchValue


@dataclass(frozen=True)
class FakeHasIdCondition:
    has_id: list[str]


@dataclass(frozen=True)
class FakePointIdsList:
    points: list[str]


@dataclass(frozen=True)
class FakeFilter:
    must: list[Any]
    must_not: list[Any] | None = None


@dataclass(frozen=True)
class FakeFilterSelector:
    filter: FakeFilter


@dataclass(frozen=True)
class FakeVectorParams:
    size: int
    distance: object


@dataclass(frozen=True)
class FakeSparseIndexParams:
    on_disk: bool | None = None


@dataclass(frozen=True)
class FakeSparseVectorParams:
    index: FakeSparseIndexParams
    modifier: object


@dataclass(frozen=True)
class FakeKeywordIndexParams:
    type: object
    is_tenant: bool


@dataclass(frozen=True)
class FakeSparseVector:
    indices: list[int]
    values: list[float]


@dataclass(frozen=True)
class FakePointStruct:
    id: str
    vector: dict[str, Any]
    payload: dict[str, object]


class FakeDistance:
    COSINE = "Cosine"


class FakeModifier:
    IDF = "idf"


class FakePayloadSchemaType:
    KEYWORD = "keyword"
    BOOL = "bool"


class FakeKeywordIndexType:
    KEYWORD = "keyword"


class FakeModels:
    MatchValue = FakeMatchValue
    FieldCondition = FakeFieldCondition
    HasIdCondition = FakeHasIdCondition
    Filter = FakeFilter
    FilterSelector = FakeFilterSelector
    VectorParams = FakeVectorParams
    Distance = FakeDistance
    SparseIndexParams = FakeSparseIndexParams
    SparseVectorParams = FakeSparseVectorParams
    Modifier = FakeModifier
    KeywordIndexParams = FakeKeywordIndexParams
    KeywordIndexType = FakeKeywordIndexType
    PayloadSchemaType = FakePayloadSchemaType
    SparseVector = FakeSparseVector
    PointStruct = FakePointStruct
    PointIdsList = FakePointIdsList


@dataclass
class FakeRecord:
    id: str
    payload: dict[str, object] | None


class FakeEmbedder:
    model_name = "BAAI/bge-small-en-v1.5"
    expected_dimension = 3

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed_documents(self, chunks: Sequence[Chunk]) -> list[list[float]]:
        self.calls.append([chunk.text for chunk in chunks])
        return [[1.0, float(index + 1), 0.0] for index, _ in enumerate(chunks)]


class FakeQdrantClient:
    def __init__(self) -> None:
        self.points: dict[str, FakeRecord] = {}
        self.created_config: dict[str, Any] | None = None
        self.payload_indexes: list[tuple[str, object]] = []
        self.upsert_batches: list[list[FakePointStruct]] = []
        self.operations: list[str] = []
        self.collection_is_present = False
        self.incompatible_collection = False

    async def collection_exists(self, collection_name: str) -> bool:
        assert collection_name == collection_name_for_model("BAAI/bge-small-en-v1.5", 3)
        return self.collection_is_present

    async def get_collection(self, collection_name: str) -> object:
        assert collection_name == collection_name_for_model("BAAI/bge-small-en-v1.5", 3)
        dense_size = 4 if self.incompatible_collection else 3
        params = SimpleNamespace(
            vectors={"dense": FakeVectorParams(dense_size, FakeDistance.COSINE)},
            sparse_vectors={
                "bm25": FakeSparseVectorParams(FakeSparseIndexParams(), FakeModifier.IDF)
            },
        )
        return SimpleNamespace(config=SimpleNamespace(params=params))

    async def create_collection(
        self,
        *,
        collection_name: str,
        vectors_config: dict[str, Any],
        sparse_vectors_config: dict[str, Any],
    ) -> bool:
        self.created_config = {
            "collection_name": collection_name,
            "vectors_config": vectors_config,
            "sparse_vectors_config": sparse_vectors_config,
        }
        self.collection_is_present = True
        return True

    async def create_payload_index(
        self, *, collection_name: str, field_name: str, field_schema: object, wait: bool
    ) -> None:
        assert collection_name == collection_name_for_model("BAAI/bge-small-en-v1.5", 3)
        assert wait is True
        self.payload_indexes.append((field_name, field_schema))

    async def scroll(
        self,
        *,
        collection_name: str,
        scroll_filter: FakeFilter,
        limit: int,
        offset: object = None,
        with_payload: bool | list[str] = True,
        with_vectors: bool = False,
    ) -> tuple[list[FakeRecord], object | None]:
        assert collection_name == collection_name_for_model("BAAI/bge-small-en-v1.5", 3)
        assert with_vectors is False
        records = [record for record in self.points.values() if _matches(record, scroll_filter)]
        if isinstance(with_payload, list):
            records = [
                FakeRecord(
                    record.id,
                    {
                        key: record.payload[key]
                        for key in with_payload
                        if record.payload and key in record.payload
                    },
                )
                for record in records
            ]
        elif with_payload is False:
            records = [FakeRecord(record.id, None) for record in records]
        return records[:limit], None

    async def upsert(
        self, *, collection_name: str, points: list[FakePointStruct], wait: bool
    ) -> None:
        assert collection_name == collection_name_for_model("BAAI/bge-small-en-v1.5", 3)
        assert wait is True
        self.operations.append("upsert")
        self.upsert_batches.append(points)
        for point in points:
            self.points[point.id] = FakeRecord(point.id, point.payload)

    async def set_payload(
        self,
        *,
        collection_name: str,
        payload: dict[str, object],
        points: FakeFilterSelector | FakePointIdsList,
        wait: bool,
    ) -> None:
        assert collection_name == collection_name_for_model("BAAI/bge-small-en-v1.5", 3)
        assert wait is True
        self.operations.append("set_payload")
        for record in self.points.values():
            if isinstance(points, FakeFilterSelector):
                matches = _matches(record, points.filter)
            else:
                matches = record.id in points.points
            if matches:
                record.payload = {**(record.payload or {}), **payload}

    async def count(self, *, collection_name: str, count_filter: FakeFilter, exact: bool) -> object:
        assert collection_name == collection_name_for_model("BAAI/bge-small-en-v1.5", 3)
        assert exact is True
        return SimpleNamespace(
            count=sum(_matches(record, count_filter) for record in self.points.values())
        )

    async def delete(
        self, *, collection_name: str, points_selector: FakeFilter | FakePointIdsList, wait: bool
    ) -> None:
        assert collection_name == collection_name_for_model("BAAI/bge-small-en-v1.5", 3)
        assert wait is True
        self.operations.append("delete")
        for point_id, record in list(self.points.items()):
            if isinstance(points_selector, FakePointIdsList):
                matches = point_id in points_selector.points
            else:
                matches = _matches(record, points_selector)
            if matches:
                del self.points[point_id]


def _matches(record: FakeRecord, qdrant_filter: FakeFilter) -> bool:
    payload = record.payload or {}
    for condition in qdrant_filter.must:
        if isinstance(condition, FakeFieldCondition):
            if payload.get(condition.key) != condition.match.value:
                return False
        elif isinstance(condition, FakeHasIdCondition) and record.id not in condition.has_id:
            return False
    for condition in qdrant_filter.must_not or []:
        if isinstance(condition, FakeHasIdCondition) and record.id in condition.has_id:
            return False
    return True


def make_chunks(
    repo_id: str,
    source: str,
    *,
    path: str = "src/shared.py",
    commit_sha: str = COMMIT_SHA,
) -> list[Chunk]:
    token_counter = TokenCounter(encode=lambda value: list(value), max_sequence_length=512)
    return AstChunker(token_counter).chunk(
        source, repo_id=repo_id, path=path, commit_sha=commit_sha
    )


def prepare_qdrant_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.ingestion.indexer._qdrant_models", lambda: FakeModels)
    monkeypatch.setattr(filters, "import_module", lambda name: FakeModels)


def test_collection_name_uses_model_slug_and_dimension() -> None:
    assert (
        collection_name_for_model("BAAI/bge-small-en-v1.5", 384)
        == "code_chunks_bge_small_en_v1_5_384"
    )


@pytest.mark.asyncio
async def test_collection_uses_named_dense_and_idf_sparse_vectors_and_tenant_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare_qdrant_imports(monkeypatch)
    client = FakeQdrantClient()
    indexer = QdrantIndexer(client, FakeEmbedder())

    await indexer.ensure_collection()

    assert client.created_config is not None
    assert set(client.created_config["vectors_config"]) == {"dense"}
    assert client.created_config["vectors_config"]["dense"] == FakeVectorParams(3, "Cosine")
    assert set(client.created_config["sparse_vectors_config"]) == {"bm25"}
    assert client.created_config["sparse_vectors_config"]["bm25"].modifier == "idf"
    assert [name for name, _ in client.payload_indexes] == [
        "repo_id",
        "path",
        "language",
        "symbol_kind",
        "is_test",
    ]
    assert client.payload_indexes[0][1].is_tenant is True


@pytest.mark.asyncio
async def test_existing_collection_with_wrong_dimension_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare_qdrant_imports(monkeypatch)
    client = FakeQdrantClient()
    client.collection_is_present = True
    client.incompatible_collection = True
    indexer = QdrantIndexer(client, FakeEmbedder())

    with pytest.raises(CollectionConfigurationError, match="dimension or distance"):
        await indexer.ensure_collection()


@pytest.mark.asyncio
async def test_file_upsert_is_idempotent_and_changed_file_replaces_only_its_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare_qdrant_imports(monkeypatch)
    client = FakeQdrantClient()
    embedder = FakeEmbedder()
    indexer = QdrantIndexer(client, embedder)
    original = make_chunks(REPO_A, "def get_value():\n    return 'old'\n")

    first = await indexer.index_file(REPO_A, "src/shared.py", original)
    second = await indexer.index_file(REPO_A, "src/shared.py", original)

    assert first.chunks_upserted == 1
    assert first.chunks_deleted == 0
    assert second.chunks_upserted == 0
    assert second.chunks_unchanged == 1
    assert len(embedder.calls) == 1

    other_file = make_chunks(
        REPO_A,
        "def get_value():\n    return 'other file'\n",
        path="src/untouched.py",
    )
    await indexer.index_file(REPO_A, "src/untouched.py", other_file)
    untouched_ids = {
        point_id
        for point_id, record in client.points.items()
        if record.payload and record.payload["path"] == "src/untouched.py"
    }

    updated = make_chunks(REPO_A, "def get_value():\n    return 'updated'\n")
    updated_result = await indexer.index_file(REPO_A, "src/shared.py", updated)
    updated_ids = {
        point_id
        for point_id, record in client.points.items()
        if record.payload and record.payload["path"] == "src/shared.py"
    }

    assert updated_result.chunks_upserted == 1
    assert updated_result.chunks_deleted == 1
    assert client.operations[-2:] == ["upsert", "delete"]
    assert untouched_ids
    assert untouched_ids <= set(client.points)
    assert updated_ids == {updated[0].point_id}
    assert original[0].point_id not in client.points


@pytest.mark.asyncio
async def test_same_content_point_updates_commit_metadata_without_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare_qdrant_imports(monkeypatch)
    client = FakeQdrantClient()
    embedder = FakeEmbedder()
    indexer = QdrantIndexer(client, embedder)
    source = "def get_value():\n    return 'stable'\n"
    previous = make_chunks(REPO_A, source, commit_sha=COMMIT_SHA)
    current_sha = "d" * 40
    current = make_chunks(REPO_A, source, commit_sha=current_sha)

    assert [chunk.point_id for chunk in previous] == [chunk.point_id for chunk in current]
    await indexer.index_file(REPO_A, "src/shared.py", previous)
    updated = await indexer.index_file(REPO_A, "src/shared.py", current)
    await indexer.set_repo_commit_sha(REPO_A, current_sha)

    assert updated.chunks_upserted == 0
    assert updated.chunks_deleted == 0
    assert updated.chunks_unchanged == len(current)
    assert len(embedder.calls) == 1
    assert client.points[current[0].point_id].payload == current[0].to_payload()


@pytest.mark.asyncio
async def test_deterministic_point_id_still_rejects_conflicting_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare_qdrant_imports(monkeypatch)
    client = FakeQdrantClient()
    indexer = QdrantIndexer(client, FakeEmbedder())
    chunk = make_chunks(REPO_A, "def get_value():\n    return 'stable'\n")[0]
    conflicting_payload = cast(dict[str, object], chunk.to_payload())
    conflicting_payload["text"] = "different source for the same point ID"
    client.points[chunk.point_id] = FakeRecord(chunk.point_id, conflicting_payload)

    with pytest.raises(IndexingError, match="conflicting chunk identity"):
        await indexer.index_file(REPO_A, "src/shared.py", [chunk])


@pytest.mark.asyncio
async def test_set_repo_commit_sha_updates_only_the_requested_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare_qdrant_imports(monkeypatch)
    client = FakeQdrantClient()
    indexer = QdrantIndexer(client, FakeEmbedder())
    chunks_a = make_chunks(REPO_A, "def a():\n    return 'A'\n")
    chunks_b = make_chunks(REPO_B, "def b():\n    return 'B'\n")

    await indexer.index_file(REPO_A, "src/shared.py", chunks_a)
    await indexer.index_file(REPO_B, "src/shared.py", chunks_b)
    await indexer.set_repo_commit_sha(REPO_A, "d" * 40)

    payload_a = client.points[chunks_a[0].point_id].payload
    payload_b = client.points[chunks_b[0].point_id].payload
    assert payload_a is not None and payload_a["commit_sha"] == "d" * 40
    assert payload_b is not None and payload_b["commit_sha"] == COMMIT_SHA
    assert client.operations[-1] == "set_payload"


@pytest.mark.asyncio
async def test_repo_filters_prevent_cross_repo_point_leakage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare_qdrant_imports(monkeypatch)
    client = FakeQdrantClient()
    indexer = QdrantIndexer(client, FakeEmbedder())

    await indexer.index_file(
        REPO_A, "src/shared.py", make_chunks(REPO_A, "def a():\n    return 'A'\n")
    )
    await indexer.index_file(
        REPO_B, "src/shared.py", make_chunks(REPO_B, "def b():\n    return 'B'\n")
    )

    paths_a = await indexer.paths_for_repo(REPO_A)
    paths_b = await indexer.paths_for_repo(REPO_B)
    records_a, _ = await client.scroll(
        collection_name=indexer.collection_name,
        scroll_filter=filters.build_filter(REPO_A),
        limit=10,
        with_payload=True,
    )
    records_b, _ = await client.scroll(
        collection_name=indexer.collection_name,
        scroll_filter=filters.build_filter(REPO_B),
        limit=10,
        with_payload=True,
    )

    assert paths_a == {"src/shared.py"}
    assert paths_b == {"src/shared.py"}
    assert all(record.payload and record.payload["repo_id"] == REPO_A for record in records_a)
    assert all(record.payload and record.payload["repo_id"] == REPO_B for record in records_b)


@pytest.mark.asyncio
async def test_deleting_file_removes_only_its_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare_qdrant_imports(monkeypatch)
    client = FakeQdrantClient()
    indexer = QdrantIndexer(client, FakeEmbedder())
    await indexer.index_file(
        REPO_A, "src/shared.py", make_chunks(REPO_A, "def a():\n    return 'A'\n")
    )
    other = make_chunks(REPO_A, "def b():\n    return 'B'\n", path="src/other.py")
    await indexer.index_file(REPO_A, "src/other.py", other)

    deleted = await indexer.delete_file(REPO_A, "src/shared.py")

    assert deleted == 1
    assert all(
        record.payload and record.payload["path"] == "src/other.py"
        for record in client.points.values()
    )
