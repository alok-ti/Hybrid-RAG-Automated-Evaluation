"""Repository-isolated dense and sparse Qdrant retrieval fused with RRF."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from app.core.errors import HybridSearchError
from app.ingestion.sparse import sparse_vector_for_text
from app.retrieval.dense_search import (
    DenseSearchError,
    DenseSearchHit,
    _qdrant_models,
    parse_search_points,
)
from app.retrieval.filters import build_filter

if TYPE_CHECKING:
    from qdrant_client import AsyncQdrantClient

LOGGER = logging.getLogger(__name__)


class HybridSearcher:
    """Execute exact dense and shared-tokenizer sparse prefetches with RRF fusion."""

    def __init__(
        self,
        client: AsyncQdrantClient,
        collection_name: str,
        *,
        retrieve_k: int = 50,
        exact_search: bool = True,
    ) -> None:
        """Configure the indexed collection and per-prefetch candidate limit."""
        if not collection_name.strip():
            raise ValueError("collection_name must not be empty")
        if isinstance(retrieve_k, bool) or not isinstance(retrieve_k, int) or retrieve_k < 1:
            raise ValueError("retrieve_k must be a positive integer")
        if not isinstance(exact_search, bool):
            raise ValueError("exact_search must be a boolean")
        self._client = client
        self.collection_name = collection_name
        self.retrieve_k = retrieve_k
        self.exact_search = exact_search

    async def search(
        self,
        repo_id: str,
        query_vector: Sequence[float],
        sparse_query: str,
        limit: int | None = None,
        *,
        additional_sparse_tokens: Sequence[str] = (),
        language: str | None = None,
    ) -> list[DenseSearchHit]:
        """Fetch both modalities with identical tenant filters, then apply Qdrant RRF."""
        if not repo_id.strip() or repo_id != repo_id.strip():
            raise ValueError("repo_id must be non-empty and trimmed")
        if language is not None and (not language.strip() or language != language.strip()):
            raise ValueError("language filter must be non-empty and trimmed")
        if not query_vector:
            raise ValueError("query_vector must contain at least one numeric value")
        dense_vector: list[float] = []
        for value in query_vector:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError("query_vector values must be numeric and not boolean")
            try:
                converted = float(value)
            except OverflowError as exc:
                raise ValueError("query_vector values must be finite") from exc
            if not math.isfinite(converted):
                raise ValueError("query_vector values must be finite")
            dense_vector.append(converted)
        if not sparse_query.strip():
            raise ValueError("sparse_query must contain searchable text")

        resolved_limit = self.retrieve_k if limit is None else limit
        if (
            isinstance(resolved_limit, bool)
            or not isinstance(resolved_limit, int)
            or resolved_limit < 1
        ):
            raise ValueError("limit must be a positive integer")

        if any(not isinstance(token, str) or not token for token in additional_sparse_tokens):
            raise ValueError("additional_sparse_tokens must contain non-empty strings")
        sparse_indices, sparse_values = await asyncio.to_thread(
            sparse_vector_for_text,
            sparse_query,
            query=True,
            additional_tokens=tuple(additional_sparse_tokens),
        )
        if not sparse_indices:
            raise ValueError("sparse_query contains no code-searchable tokens")

        try:
            repository_filter = (
                build_filter(repo_id=repo_id)
                if language is None
                else build_filter(repo_id=repo_id, language=language)
            )
            models = _qdrant_models()
        except Exception as exc:
            LOGGER.error(
                "Hybrid search request construction failed for repo_id=%s error_type=%s",
                repo_id,
                type(exc).__name__,
            )
            raise HybridSearchError("hybrid search request could not be constructed") from exc

        prefetches = [
            models.Prefetch(
                query=dense_vector,
                using="dense",
                filter=repository_filter,
                params=models.SearchParams(exact=self.exact_search),
                limit=resolved_limit,
            ),
            models.Prefetch(
                query=models.SparseVector(indices=sparse_indices, values=sparse_values),
                using="bm25",
                filter=repository_filter,
                limit=resolved_limit,
            ),
        ]
        try:
            response = await self._client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=repository_filter,
                limit=resolved_limit,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            LOGGER.error(
                "Qdrant hybrid query failed for repo_id=%s collection=%s error_type=%s",
                repo_id,
                self.collection_name,
                type(exc).__name__,
            )
            raise HybridSearchError(f"hybrid search failed for repository {repo_id!r}") from exc

        try:
            hits = parse_search_points(response.points, repo_id)
        except DenseSearchError as exc:
            LOGGER.error(
                "Hybrid search result validation failed for repo_id=%s error_type=%s",
                repo_id,
                type(exc).__name__,
            )
            raise HybridSearchError("Qdrant returned invalid hybrid-search results") from exc

        LOGGER.debug(
            "Hybrid search returned %d points for repo_id=%s retrieve_k=%d exact=%s",
            len(hits),
            repo_id,
            resolved_limit,
            self.exact_search,
        )
        return hits
