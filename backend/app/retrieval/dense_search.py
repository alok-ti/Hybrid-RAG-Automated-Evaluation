"""Async dense-only Qdrant search for reproducible retrieval evaluation."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from app.evaluation.metrics import SourceSpan
from app.retrieval.filters import build_filter

if TYPE_CHECKING:
    from qdrant_client import AsyncQdrantClient

LOGGER = logging.getLogger(__name__)


class DenseSearchError(RuntimeError):
    """Raised when Qdrant search fails or returns an invalid result payload."""


@dataclass(frozen=True, slots=True)
class DenseSearchHit:
    """Validated Qdrant candidate metadata shared by dense and hybrid retrieval."""

    point_id: str
    score: float
    repo_id: str
    commit_sha: str
    span: SourceSpan
    text: str | None
    header: str = ""
    language: str | None = None
    symbol_name: str | None = None
    symbol_kind: str | None = None


def _qdrant_models() -> Any:
    """Load the pinned Qdrant client models only when search is actually used."""
    try:
        return import_module("qdrant_client.models")
    except (ImportError, OSError) as exc:
        LOGGER.error("Qdrant search models could not be loaded (error_type=%s)", type(exc).__name__)
        raise DenseSearchError("Qdrant client models are unavailable") from exc


def _required_string(payload: Mapping[str, Any], key: str, point_id: object) -> str:
    """Read one non-empty string payload field without coercion."""
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise DenseSearchError(
            f"Qdrant point {point_id!r} is missing required string payload {key!r}"
        )
    return value


def _optional_string(payload: Mapping[str, Any], key: str, point_id: object) -> str | None:
    """Read an optional string payload field without coercion."""
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise DenseSearchError(f"Qdrant point {point_id!r} has invalid string payload {key!r}")
    return value or None


def _line_number(payload: Mapping[str, Any], key: str, point_id: object) -> int:
    """Read a positive integer line number from a point payload."""
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise DenseSearchError(f"Qdrant point {point_id!r} has invalid line payload {key!r}")
    return value


def parse_search_points(points: Sequence[Any], repo_id: str) -> list[DenseSearchHit]:
    """Validate Qdrant point payloads and convert them to shared retrieval candidates."""
    hits: list[DenseSearchHit] = []
    try:
        for point in points:
            raw_payload = point.payload or {}
            if not isinstance(raw_payload, Mapping):
                raise DenseSearchError(f"Qdrant point {point.id!r} has a non-object payload")
            payload = raw_payload
            point_id = str(point.id)
            returned_repo_id = _required_string(payload, "repo_id", point.id)
            if returned_repo_id != repo_id:
                raise DenseSearchError(
                    f"Qdrant point {point.id!r} escaped repository filter {repo_id!r}"
                )
            commit_sha = _required_string(payload, "commit_sha", point.id)
            path = _required_string(payload, "path", point.id)
            parsed_path = PurePosixPath(path)
            if (
                chr(0) in path
                or chr(92) in path
                or path in {".", ".."}
                or parsed_path.is_absolute()
                or not parsed_path.parts
                or parsed_path.as_posix() != path
                or any(part in {"", ".", ".."} for part in parsed_path.parts)
            ):
                raise DenseSearchError(f"Qdrant point {point.id!r} has an invalid path")
            start_line = _line_number(payload, "start_line", point.id)
            end_line = _line_number(payload, "end_line", point.id)
            if end_line < start_line:
                raise DenseSearchError(f"Qdrant point {point.id!r} has a reversed line range")
            score = float(point.score)
            if not math.isfinite(score):
                raise DenseSearchError(f"Qdrant point {point.id!r} has a non-finite score")
            text_value = payload.get("text")
            if text_value is not None and not isinstance(text_value, str):
                raise DenseSearchError(f"Qdrant point {point.id!r} has invalid text payload")
            header_value = payload.get("header", "")
            if not isinstance(header_value, str):
                raise DenseSearchError(f"Qdrant point {point.id!r} has invalid header payload")
            header = header_value
            hits.append(
                DenseSearchHit(
                    point_id=point_id,
                    score=score,
                    repo_id=returned_repo_id,
                    commit_sha=commit_sha,
                    span=SourceSpan(path, start_line, end_line),
                    text=text_value,
                    header=header,
                    language=_optional_string(payload, "language", point.id),
                    symbol_name=_optional_string(payload, "symbol_name", point.id),
                    symbol_kind=_optional_string(payload, "symbol_kind", point.id),
                )
            )
    except DenseSearchError:
        raise
    except (AttributeError, OverflowError, TypeError, ValueError) as exc:
        raise DenseSearchError("Qdrant returned an invalid dense-search result shape") from exc
    return hits


class DenseSearcher:
    """Run repository-scoped searches using only one named dense vector."""

    def __init__(
        self,
        client: AsyncQdrantClient,
        collection_name: str,
        vector_name: str = "dense",
        default_limit: int = 10,
        exact_search: bool = True,
        score_threshold: float | None = None,
    ) -> None:
        """Configure collection, vector, limit, and Qdrant exact-search behavior."""
        if not collection_name.strip():
            raise ValueError("collection_name must not be empty")
        if not vector_name.strip():
            raise ValueError("vector_name must not be empty")
        if (
            isinstance(default_limit, bool)
            or not isinstance(default_limit, int)
            or default_limit < 1
        ):
            raise ValueError("default_limit must be a positive integer")
        if not isinstance(exact_search, bool):
            raise ValueError("exact_search must be a boolean")
        if score_threshold is not None and (
            isinstance(score_threshold, bool)
            or not isinstance(score_threshold, int | float)
            or not math.isfinite(score_threshold)
            or not -1.0 <= score_threshold <= 1.0
        ):
            raise ValueError("score_threshold must be finite and between -1 and 1")
        self._client = client
        self.collection_name = collection_name
        self.vector_name = vector_name
        self.default_limit = default_limit
        self.exact_search = exact_search
        self.score_threshold = score_threshold

    async def search(
        self,
        repo_id: str,
        query_vector: Sequence[float],
        limit: int | None = None,
        *,
        language: str | None = None,
    ) -> list[DenseSearchHit]:
        """Search one repository with an explicit repo filter and dense vector only."""
        if not repo_id.strip() or repo_id != repo_id.strip():
            raise ValueError("repo_id must be non-empty and trimmed")
        if language is not None and (not language.strip() or language != language.strip()):
            raise ValueError("language filter must be non-empty and trimmed")
        if len(query_vector) == 0:
            raise ValueError("query_vector must contain at least one numeric value")

        vector: list[float] = []
        for value in query_vector:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError("query_vector values must be numeric and not boolean")
            try:
                converted = float(value)
            except OverflowError as exc:
                raise ValueError("query_vector values must be finite") from exc
            if not math.isfinite(converted):
                raise ValueError("query_vector values must be finite")
            vector.append(converted)

        resolved_limit = self.default_limit if limit is None else limit
        if (
            isinstance(resolved_limit, bool)
            or not isinstance(resolved_limit, int)
            or resolved_limit < 1
        ):
            raise ValueError("limit must be a positive integer")

        try:
            repository_filter = (
                build_filter(repo_id=repo_id)
                if language is None
                else build_filter(repo_id=repo_id, language=language)
            )
            models = _qdrant_models()
        except DenseSearchError:
            raise
        except Exception as exc:
            LOGGER.error(
                "Could not build repo-scoped dense-search request for repo_id=%s " "error_type=%s",
                repo_id,
                type(exc).__name__,
            )
            raise DenseSearchError("dense search request could not be constructed") from exc

        try:
            points = await self._client.search(
                collection_name=self.collection_name,
                query_vector=models.NamedVector(name=self.vector_name, vector=vector),
                query_filter=repository_filter,
                search_params=models.SearchParams(exact=self.exact_search),
                limit=resolved_limit,
                score_threshold=self.score_threshold,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            LOGGER.error(
                "Dense Qdrant search failed for repo_id=%s collection=%s error_type=%s",
                repo_id,
                self.collection_name,
                type(exc).__name__,
            )
            raise DenseSearchError(f"dense search failed for repository {repo_id!r}") from exc

        try:
            hits = parse_search_points(points, repo_id)
        except DenseSearchError:
            LOGGER.exception(
                "Dense Qdrant result payload validation failed for repo_id=%s", repo_id
            )
            raise

        LOGGER.debug(
            "Dense search returned %d points for repo_id=%s exact=%s",
            len(hits),
            repo_id,
            self.exact_search,
        )
        return hits
