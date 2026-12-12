"""Qdrant named-vector collection lifecycle and idempotent per-file indexing."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

import structlog

from app.core.errors import CollectionConfigurationError, IndexingError
from app.ingestion.chunker.models import Chunk
from app.ingestion.sparse import sparse_vector_for_text
from app.retrieval.filters import build_filter

if TYPE_CHECKING:
    from qdrant_client import AsyncQdrantClient

    from app.ingestion.embedder import Embedder

logger = structlog.get_logger(__name__)


async def ensure_named_collection(
    client: AsyncQdrantClient,
    *,
    model_name: str,
    dimension: int,
) -> str:
    """Create or validate a model-and-dimension-specific collection."""
    if dimension <= 0:
        raise ValueError("embedding dimension must be positive")
    models = _qdrant_models()
    collection_name = collection_name_for_model(model_name, dimension)
    try:
        exists = await client.collection_exists(collection_name)
        if exists:
            info = await client.get_collection(collection_name)
            _validate_collection(info, dimension, models)
        else:
            await client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    "dense": models.VectorParams(size=dimension, distance=models.Distance.COSINE)
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams(
                        index=models.SparseIndexParams(),
                        modifier=models.Modifier.IDF,
                    )
                },
            )
        await _ensure_payload_indexes(client, collection_name, models)
    except CollectionConfigurationError:
        raise
    except Exception as exc:
        logger.exception(
            "qdrant_collection_setup_failed",
            collection=collection_name,
            stage="collection_setup",
            error_type=type(exc).__name__,
        )
        raise IndexingError("Qdrant collection could not be prepared") from exc
    return collection_name


def _qdrant_models() -> Any:
    try:
        from qdrant_client import models
    except (ImportError, OSError) as exc:
        logger.error("qdrant_models_import_failed", error_type=type(exc).__name__)
        raise IndexingError("Qdrant client models are unavailable") from exc
    return models


async def delete_repo_points(client: AsyncQdrantClient, repo_id: str) -> int:
    """Delete one repository's points from every application chunk collection.

    Each deletion is tenant-filtered, including collections left behind by a
    previous embedding model or vector dimension.
    """
    try:
        normalized_repo_id = str(UUID(repo_id))
    except (ValueError, TypeError) as exc:
        raise IndexingError("Repository identity must be a UUID") from exc
    try:
        collections = await client.get_collections()
        names = sorted(
            {
                item.name
                for item in collections.collections
                if isinstance(item.name, str) and item.name.startswith("code_chunks_")
            }
        )
        models = _qdrant_models()
        for collection_name in names:
            await client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(filter=build_filter(normalized_repo_id)),
                wait=True,
            )
        return len(names)
    except Exception as exc:
        logger.exception(
            "qdrant_repository_cleanup_failed",
            repo_id=normalized_repo_id,
            stage="repo_cleanup",
            error_type=type(exc).__name__,
        )
        raise IndexingError("Repository vectors could not be safely removed") from exc


def collection_name_for_model(model_name: str, dimension: int) -> str:
    """Return a stable collection name for a model slug and vector dimension."""
    if dimension <= 0:
        raise ValueError("embedding dimension must be positive")
    model_slug = model_name.rstrip("/").split("/")[-1]
    normalized = "".join(
        character.lower() if character.isalnum() else "_" for character in model_slug
    )
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    normalized = normalized.strip("_")[:40] or "embedding"
    return f"code_chunks_{normalized}_{dimension}"


@dataclass(slots=True)
class FileIndexResult:
    """Per-file write counts and latency components, in milliseconds."""

    chunks_upserted: int = 0
    chunks_deleted: int = 0
    chunks_unchanged: int = 0
    embedding_ms: float = 0.0
    upsert_ms: float = 0.0
    delete_ms: float = 0.0


class QdrantIndexer:
    """Manage one model-specific collection and deterministic points for each file."""

    def __init__(
        self,
        client: AsyncQdrantClient,
        embedder: Embedder,
        *,
        batch_size: int = 64,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("Qdrant batch size must be positive")
        self.client = client
        self.embedder = embedder
        self.batch_size = batch_size
        self._collection_ready = False
        self.collection_name = collection_name_for_model(
            embedder.model_name, embedder.expected_dimension
        )
        self.embedding_dimension = embedder.expected_dimension

    async def ensure_collection(self) -> None:
        """Create a model-specific collection, or reject an incompatible existing one."""
        if self._collection_ready:
            return
        await ensure_named_collection(
            self.client,
            model_name=self.embedder.model_name,
            dimension=self.embedding_dimension,
        )
        self._collection_ready = True

    async def index_file(self, repo_id: str, path: str, chunks: Sequence[Chunk]) -> FileIndexResult:
        """Idempotently upsert the current file chunks before removing stale chunks."""
        await self.ensure_collection()
        if not chunks:
            deleted = await self.delete_file(repo_id, path)
            return FileIndexResult(chunks_deleted=deleted)

        try:
            expected_repo = str(UUID(repo_id))
        except ValueError as exc:
            raise IndexingError("Repository identity must be a UUID") from exc
        if any(chunk.repo_id != expected_repo or chunk.path != path for chunk in chunks):
            raise IndexingError("Chunk metadata does not match its repository and path")
        point_ids = [chunk.point_id for chunk in chunks]
        if len(point_ids) != len(set(point_ids)):
            raise IndexingError("File contains duplicate deterministic point IDs")

        old_points = await self._scroll_file(repo_id, path)
        old_by_id: dict[str, Any] = {}
        for point in old_points:
            point_id = str(point.id)
            if point_id in old_by_id and old_by_id[point_id].payload != point.payload:
                raise IndexingError("Existing point ID collision has conflicting payloads")
            old_by_id[point_id] = point
        new_by_id = {chunk.point_id: chunk for chunk in chunks}
        if len(new_by_id) != len(chunks):
            raise IndexingError("File contains duplicate deterministic point IDs")
        changed = [
            chunk
            for point_id, chunk in new_by_id.items()
            if not _same_point(old_by_id.get(point_id), chunk)
        ]
        stale_ids = [point_id for point_id in old_by_id if point_id not in new_by_id]
        result = FileIndexResult(chunks_unchanged=len(chunks) - len(changed))
        if changed:
            embed_started = time.perf_counter()
            vectors = await self.embedder.embed_documents(changed)
            result.embedding_ms = _elapsed_ms(embed_started)
            if len(vectors) != len(changed) or any(
                len(vector) != self.embedding_dimension for vector in vectors
            ):
                raise IndexingError("Embedding result count or dimension does not match chunks")
            sparse_vectors = await asyncio.to_thread(_sparse_vectors_for_chunks, changed)
            models = _qdrant_models()
            points = []
            for chunk, vector, (sparse_indices, sparse_values) in zip(
                changed, vectors, sparse_vectors, strict=True
            ):
                points.append(
                    models.PointStruct(
                        id=chunk.point_id,
                        vector={
                            "dense": vector,
                            "bm25": models.SparseVector(
                                indices=sparse_indices,
                                values=sparse_values,
                            ),
                        },
                        payload=chunk.to_payload(),
                    )
                )
            for offset in range(0, len(points), self.batch_size):
                upsert_started = time.perf_counter()
                try:
                    await self.client.upsert(
                        collection_name=self.collection_name,
                        points=points[offset : offset + self.batch_size],
                        wait=True,
                    )
                except Exception as exc:
                    logger.exception(
                        "qdrant_upsert_failed",
                        repo_id=repo_id,
                        path=path,
                        error_type=type(exc).__name__,
                    )
                    raise IndexingError("File chunks could not be upserted") from exc
                result.upsert_ms += _elapsed_ms(upsert_started)
            result.chunks_upserted = len(changed)
        if stale_ids:
            delete_started = time.perf_counter()
            models = _qdrant_models()
            try:
                await self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(points=stale_ids),
                    wait=True,
                )
            except Exception as exc:
                logger.exception(
                    "qdrant_stale_point_delete_failed",
                    repo_id=repo_id,
                    path=path,
                    stale_point_count=len(stale_ids),
                    error_type=type(exc).__name__,
                )
                raise IndexingError("Stale file chunks could not be deleted") from exc
            result.delete_ms = _elapsed_ms(delete_started)
            result.chunks_deleted = len(stale_ids)
        return result

    async def set_repo_commit_sha(self, repo_id: str, commit_sha: str) -> None:
        """Stamp every indexed point for one repository with its current revision."""
        try:
            normalized_repo_id = str(UUID(repo_id))
        except (ValueError, TypeError) as exc:
            raise IndexingError("Repository identity must be a UUID") from exc
        if not isinstance(commit_sha, str) or not commit_sha:
            raise IndexingError("Repository commit identity must not be empty")

        await self.ensure_collection()
        models = _qdrant_models()
        try:
            await self.client.set_payload(
                collection_name=self.collection_name,
                payload={"commit_sha": commit_sha},
                points=models.FilterSelector(filter=build_filter(normalized_repo_id)),
                wait=True,
            )
        except Exception as exc:
            logger.exception(
                "qdrant_repository_revision_update_failed",
                repo_id=normalized_repo_id,
                stage="commit_metadata_update",
                error_type=type(exc).__name__,
            )
            raise IndexingError("Repository chunk revisions could not be updated") from exc

    async def delete_file(self, repo_id: str, path: str) -> int:
        """Delete all points for one repository-relative path."""
        await self.ensure_collection()
        points = await self._scroll_file(repo_id, path, with_payload=False)
        ids = [point.id for point in points]
        if not ids:
            return 0
        models = _qdrant_models()
        for start in range(0, len(ids), 1000):
            try:
                await self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(points=ids[start : start + 1000]),
                    wait=True,
                )
            except Exception as exc:
                logger.exception(
                    "qdrant_file_delete_failed",
                    repo_id=repo_id,
                    path=path,
                    error_type=type(exc).__name__,
                )
                raise IndexingError("File chunks could not be deleted") from exc
        return len(ids)

    async def delete_paths_not_in(self, repo_id: str, keep_paths: set[str]) -> int:
        """Remove repository points whose paths are absent from a complete current tree."""
        await self.ensure_collection()
        models = _qdrant_models()
        offset = None
        stale_ids: list[Any] = []
        while True:
            try:
                points, offset = await self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=build_filter(repo_id),
                    limit=1000,
                    offset=offset,
                    with_payload=["path"],
                    with_vectors=False,
                )
            except Exception as exc:
                logger.exception(
                    "qdrant_repository_scroll_failed",
                    repo_id=repo_id,
                    stage="stale_path_cleanup",
                    error_type=type(exc).__name__,
                )
                raise IndexingError("Repository points could not be inspected") from exc
            stale_ids.extend(
                point.id
                for point in points
                if not isinstance(point.payload, dict)
                or point.payload.get("path") not in keep_paths
            )
            if offset is None:
                break
        for start in range(0, len(stale_ids), 1000):
            try:
                await self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(points=stale_ids[start : start + 1000]),
                    wait=True,
                )
            except Exception as exc:
                logger.exception(
                    "qdrant_stale_tree_delete_failed",
                    repo_id=repo_id,
                    batch_size=min(1000, len(stale_ids) - start),
                    error_type=type(exc).__name__,
                )
                raise IndexingError("Stale repository chunks could not be deleted") from exc
        return len(stale_ids)

    async def paths_for_repo(self, repo_id: str) -> set[str]:
        """Return distinct indexed paths for one repository, never other tenants."""
        await self.ensure_collection()
        paths: set[str] = set()
        offset = None
        while True:
            try:
                points, offset = await self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=build_filter(repo_id),
                    limit=1000,
                    offset=offset,
                    with_payload=["path"],
                    with_vectors=False,
                )
            except Exception as exc:
                logger.exception(
                    "qdrant_repository_scroll_failed",
                    repo_id=repo_id,
                    stage="list_paths",
                    error_type=type(exc).__name__,
                )
                raise IndexingError("Repository paths could not be listed") from exc
            for point in points:
                if isinstance(point.payload, dict):
                    path = point.payload.get("path")
                    if isinstance(path, str):
                        paths.add(path)
            if offset is None:
                return paths

    async def _scroll_file(
        self,
        repo_id: str,
        path: str,
        *,
        with_payload: bool | list[str] = True,
    ) -> list[Any]:
        offset = None
        result: list[Any] = []
        while True:
            try:
                points, offset = await self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=build_filter(repo_id, path=path),
                    limit=1000,
                    offset=offset,
                    with_payload=with_payload,
                    with_vectors=False,
                )
            except Exception as exc:
                logger.exception(
                    "qdrant_file_scroll_failed",
                    repo_id=repo_id,
                    path=path,
                    error_type=type(exc).__name__,
                )
                raise IndexingError("File chunks could not be inspected") from exc
            result.extend(points)
            if offset is None:
                return result


def _sparse_vectors_for_chunks(
    chunks: Sequence[Chunk],
) -> list[tuple[list[int], list[float]]]:
    return [sparse_vector_for_text(chunk.text, query=False) for chunk in chunks]


def _validate_collection(info: Any, dimension: int, models: Any) -> None:
    vectors = info.config.params.vectors
    sparse_vectors = info.config.params.sparse_vectors or {}
    if not isinstance(vectors, dict) or "dense" not in vectors or "bm25" not in sparse_vectors:
        raise CollectionConfigurationError(
            "Existing Qdrant collection does not have the required named vectors"
        )
    dense = vectors["dense"]
    if dense.size != dimension or dense.distance != models.Distance.COSINE:
        raise CollectionConfigurationError(
            "Existing Qdrant dense vector dimension or distance is incompatible"
        )
    sparse = sparse_vectors["bm25"]
    if sparse.modifier != models.Modifier.IDF:
        raise CollectionConfigurationError(
            "Existing Qdrant sparse vector is not configured for IDF"
        )


async def _ensure_payload_indexes(
    client: AsyncQdrantClient, collection_name: str, models: Any
) -> None:
    fields = (
        (
            "repo_id",
            models.KeywordIndexParams(
                type=models.KeywordIndexType.KEYWORD,
                is_tenant=True,
            ),
        ),
        ("path", models.PayloadSchemaType.KEYWORD),
        ("language", models.PayloadSchemaType.KEYWORD),
        ("symbol_kind", models.PayloadSchemaType.KEYWORD),
        ("is_test", models.PayloadSchemaType.BOOL),
    )
    for field_name, field_schema in fields:
        try:
            await client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=field_schema,
                wait=True,
            )
        except Exception as exc:
            if _is_existing_index_error(exc):
                continue
            logger.exception(
                "qdrant_payload_index_failed",
                collection=collection_name,
                field=field_name,
                error_type=type(exc).__name__,
            )
            raise IndexingError(
                f"Qdrant payload index for {field_name} could not be created"
            ) from exc


def _is_existing_index_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "already exists" in message or "already indexed" in message


def _same_point(existing: Any, chunk: Chunk) -> bool:
    """Compare stable chunk metadata while treating commit SHA as a mutable repo pin."""
    if existing is None or not isinstance(existing.payload, dict):
        return False
    expected = chunk.to_payload()
    if existing.payload == expected:
        return True

    identity_fields = ("repo_id", "path", "start_line", "end_line", "content_hash", "text")
    if any(existing.payload.get(field) != expected[field] for field in identity_fields):
        raise IndexingError("Deterministic point ID collision has conflicting chunk identity")

    existing_without_revision = {
        key: value for key, value in existing.payload.items() if key != "commit_sha"
    }
    expected_without_revision = {
        key: value for key, value in expected.items() if key != "commit_sha"
    }
    return existing_without_revision == expected_without_revision


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)
