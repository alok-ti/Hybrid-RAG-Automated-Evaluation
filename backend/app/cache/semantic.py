"""RedisVL-backed semantic cache for completed, grounded standalone answers."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Protocol, cast
from uuid import UUID, uuid4

from redis.asyncio import Redis
from redisvl.index import AsyncSearchIndex  # type: ignore[import-untyped]
from redisvl.query import VectorQuery  # type: ignore[import-untyped]
from redisvl.query.filter import Tag  # type: ignore[import-untyped]
from redisvl.schema import IndexSchema  # type: ignore[import-untyped]

from app.cache.models import CACHE_TAG_DIMENSIONS, CachedAnswer, CacheDimensions

LOGGER = logging.getLogger(__name__)
_VECTOR_FIELD = "query_vector"
_RETURN_FIELDS = [
    "query_text",
    "answer_text",
    "citations_json",
    "usage_json",
    "grounded",
    "standalone",
    "refused",
]
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|without|except|neither|nor|cannot|can't|couldn't|"
    r"doesn't|don't|isn't|aren't|wasn't|weren't|won't|wouldn't|shouldn't|"
    r"mustn't|disable(?:d|s|ing)?|deactivate(?:d|s|ing)?|avoid(?:s|ed|ing)?|"
    r"prevent(?:s|ed|ing)?|reject(?:s|ed|ing)?|deny|denies|denied|exclude(?:s|d|ing)?|"
    r"forbid(?:s|den|ding)?|remove(?:s|d|ing)?|delete(?:s|d|ing)?|stop(?:s|ped|ping)?)\b"
    r"|\b\w+n't\b",
    re.IGNORECASE,
)


class RedisVLIndex(Protocol):
    """Minimal async RedisVL index surface used for dependency-injected tests."""

    async def create(self, overwrite: bool = False, drop: bool = False) -> None:
        """Create the search index if it does not already exist."""

    async def load(
        self,
        data: Iterable[dict[str, object]],
        *,
        keys: Iterable[str] | None = None,
        ttl: int | None = None,
    ) -> list[str]:
        """Write hashed records with an optional expiration time."""

    async def query(self, query: Any) -> list[dict[str, Any]]:
        """Execute a RedisVL vector query and return decoded result records."""

    async def drop_by_filter(self, filter_expression: Any, **kwargs: Any) -> Any:
        """Delete records matching a scoped tag filter."""


class SemanticAnswerCache:
    """Use RedisVL vector search while isolating every C8 tag dimension."""

    def __init__(
        self,
        redis_client: Redis,
        *,
        embedding_dimension: int,
        ttl_seconds: int,
        max_cosine_distance: float,
        index: RedisVLIndex | None = None,
    ) -> None:
        if isinstance(embedding_dimension, bool) or embedding_dimension < 1:
            raise ValueError("embedding_dimension must be a positive integer")
        if isinstance(ttl_seconds, bool) or ttl_seconds < 1:
            raise ValueError("ttl_seconds must be a positive integer")
        if (
            isinstance(max_cosine_distance, bool)
            or not math.isfinite(max_cosine_distance)
            or not 0.0 <= max_cosine_distance <= 2.0
        ):
            raise ValueError("max_cosine_distance must be between 0 and 2")
        self.embedding_dimension = embedding_dimension
        self.ttl_seconds = ttl_seconds
        self.max_cosine_distance = float(max_cosine_distance)
        self.index: RedisVLIndex = index or _build_index(redis_client, embedding_dimension)
        self._initialize_lock = asyncio.Lock()
        self._commit_purge_lock = asyncio.Lock()
        self._purged_repo_commits: OrderedDict[str, str] = OrderedDict()
        self._initialized = False

    async def get(
        self,
        query_text: str,
        query_vector: Sequence[float],
        dimensions: CacheDimensions,
    ) -> CachedAnswer | None:
        """Find the nearest same-contract answer, rejecting distance and negation misses."""
        vector = _validate_vector(query_vector, self.embedding_dimension)
        if not query_text.strip():
            raise ValueError("query_text must not be empty")
        if dimensions.embedding_dimension != self.embedding_dimension:
            raise ValueError("cache tag dimension does not match the configured vector dimension")

        try:
            await self._ensure_index()
            await self._purge_stale_commits(dimensions)
            query = VectorQuery(
                vector=list(vector),
                vector_field_name=_VECTOR_FIELD,
                return_fields=_RETURN_FIELDS,
                filter_expression=_cache_filter(dimensions),
                num_results=5,
                return_score=True,
                normalize_vector_distance=False,
            )
            results = await self.index.query(query)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOGGER.warning(
                "semantic_cache_lookup_failed",
                extra={"stage": "cache_lookup", "error_type": type(exc).__name__},
            )
            return None

        for record in results:
            distance = _read_distance(record.get(VectorQuery.DISTANCE_ID))
            if distance is None or distance > self.max_cosine_distance:
                continue
            stored_query = record.get("query_text")
            if not isinstance(stored_query, str) or not _same_negation_polarity(
                query_text, stored_query
            ):
                continue
            answer = _parse_cached_answer(record)
            if answer is not None:
                LOGGER.info(
                    "semantic_cache_hit",
                    extra={"stage": "cache_lookup", "distance": distance},
                )
                return answer
        LOGGER.debug("semantic_cache_miss", extra={"stage": "cache_lookup"})
        return None

    async def put(
        self,
        query_text: str,
        query_vector: Sequence[float],
        dimensions: CacheDimensions,
        answer: CachedAnswer,
    ) -> bool:
        """Store only validated grounded, cited, standalone, non-refused answers."""
        if not isinstance(answer, CachedAnswer):
            raise TypeError("answer must be a CachedAnswer")
        if not answer.grounded or not answer.standalone or answer.refused or not answer.citations:
            return False
        if not query_text.strip():
            raise ValueError("query_text must not be empty")
        vector = _validate_vector(query_vector, self.embedding_dimension)
        if dimensions.embedding_dimension != self.embedding_dimension:
            raise ValueError("cache tag dimension does not match the configured vector dimension")

        values: dict[str, object] = {
            **dimensions.tag_values(),
            "query_text": query_text.strip(),
            "answer_text": answer.answer,
            "citations_json": json.dumps(
                [dict(citation) for citation in answer.citations],
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ),
            "usage_json": json.dumps(
                answer.usage,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ),
            "grounded": "true",
            "standalone": "true",
            "refused": "false",
            _VECTOR_FIELD: list(vector),
        }
        key = f"{_index_prefix(self.embedding_dimension)}:{uuid4().hex}"
        try:
            await self._ensure_index()
            await self.index.load([values], keys=[key], ttl=self.ttl_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOGGER.warning(
                "semantic_cache_store_failed",
                extra={"stage": "cache_store", "error_type": type(exc).__name__},
            )
            return False
        LOGGER.debug("semantic_cache_store_succeeded", extra={"stage": "cache_store"})
        return True

    async def purge_stale_commits(self, repo_id: str, commit_sha: str) -> None:
        """Purge old revisions immediately after a successful repository reindex."""
        try:
            normalized_repo_id = str(UUID(repo_id))
        except (ValueError, TypeError) as exc:
            raise ValueError("repo_id must be a UUID") from exc
        if not isinstance(commit_sha, str) or not commit_sha:
            raise ValueError("commit_sha must not be empty")
        await self._ensure_index()
        await self._purge_stale_commits_for(normalized_repo_id, commit_sha)

    async def purge_repo(self, repo_id: str) -> None:
        """Best-effort delete every semantic cache record belonging to a repo."""
        try:
            normalized_repo_id = str(UUID(repo_id))
        except (ValueError, TypeError) as exc:
            raise ValueError("repo_id must be a UUID") from exc
        await self._ensure_index()
        async with self._commit_purge_lock:
            try:
                await self.index.drop_by_filter(
                    Tag("repo_id") == normalized_repo_id,
                    batch_size=500,
                    dry_run=False,
                    allow_all=False,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOGGER.warning(
                    "semantic_cache_repo_purge_failed",
                    extra={"stage": "repo_cleanup", "error_type": type(exc).__name__},
                )
                return
            self._purged_repo_commits.pop(normalized_repo_id, None)

    async def _ensure_index(self) -> None:
        """Create the dimension-specific RediSearch index once per process."""
        if self._initialized:
            return
        async with self._initialize_lock:
            if self._initialized:
                return
            await self.index.create()
            self._initialized = True

    async def _purge_stale_commits(self, dimensions: CacheDimensions) -> None:
        """Best-effort purge once per repository revision; exact tags also isolate hits."""
        await self._purge_stale_commits_for(dimensions.repo_id, dimensions.commit_sha)

    async def _purge_stale_commits_for(self, repo_id: str, commit_sha: str) -> None:
        """Delete older commit tags and remember only successful cleanup."""
        async with self._commit_purge_lock:
            known_commit = self._purged_repo_commits.get(repo_id)
            if known_commit == commit_sha:
                self._purged_repo_commits.move_to_end(repo_id)
                return

            stale_filter = (Tag("repo_id") == repo_id) & (Tag("commit_sha") != commit_sha)
            try:
                await self.index.drop_by_filter(
                    stale_filter,
                    batch_size=500,
                    dry_run=False,
                    allow_all=False,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOGGER.warning(
                    "semantic_cache_stale_commit_purge_failed",
                    extra={"stage": "cache_cleanup", "error_type": type(exc).__name__},
                )
                return

            self._purged_repo_commits[repo_id] = commit_sha
            self._purged_repo_commits.move_to_end(repo_id)
            if len(self._purged_repo_commits) > 1024:
                self._purged_repo_commits.popitem(last=False)


def _build_index(redis_client: Redis, embedding_dimension: int) -> RedisVLIndex:
    """Build the pinned RedisVL 0.26 schema and share the lifespan Redis client."""
    index_name = f"rag_answer_semantic_v1_{embedding_dimension}"
    prefix = _index_prefix(embedding_dimension)
    fields: list[dict[str, object]] = [
        {
            "name": _VECTOR_FIELD,
            "type": "vector",
            "attrs": {
                "algorithm": "hnsw",
                "dims": embedding_dimension,
                "distance_metric": "cosine",
                "datatype": "float32",
            },
        },
        {"name": "grounded", "type": "tag"},
        {"name": "standalone", "type": "tag"},
        {"name": "refused", "type": "tag"},
        {"name": "query_text", "type": "text"},
        {"name": "answer_text", "type": "text"},
        {"name": "citations_json", "type": "text"},
        {"name": "usage_json", "type": "text"},
    ]
    for field_name in CACHE_TAG_DIMENSIONS:
        fields.append({"name": field_name, "type": "tag"})
    schema = IndexSchema.from_dict(
        {
            "index": {
                "name": index_name,
                "prefix": [prefix],
                "storage_type": "hash",
            },
            "fields": fields,
        }
    )
    return cast(
        RedisVLIndex,
        AsyncSearchIndex(schema, redis_client=redis_client, validate_on_load=True),
    )


def _index_prefix(embedding_dimension: int) -> str:
    """Return the Redis key prefix scoped to the semantic-cache schema version."""
    return f"cache:semantic_answer:v1:{embedding_dimension}"


def _cache_filter(dimensions: CacheDimensions) -> Any:
    """Require equality on every C8 dimension plus positive cache-quality tags."""
    tags = dimensions.tag_values()
    expression: Any = Tag("repo_id") == tags["repo_id"]
    for name, value in tags.items():
        if name == "repo_id":
            continue
        expression = expression & (Tag(name) == value)
    expression = expression & (Tag("grounded") == "true")
    expression = expression & (Tag("standalone") == "true")
    expression = expression & (Tag("refused") == "false")
    return expression


def _validate_vector(values: Sequence[float], expected_dimension: int) -> tuple[float, ...]:
    """Validate and freeze an embedding before RedisVL serializes it."""
    if isinstance(values, str | bytes) or len(values) != expected_dimension:
        raise ValueError("cache vector dimension does not match EMBEDDING_DIM")
    vector: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError("cache vector values must be numeric and not boolean")
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError("cache vector values must be finite") from exc
        if not math.isfinite(number):
            raise ValueError("cache vector values must be finite")
        vector.append(number)
    return tuple(vector)


def _read_distance(value: object) -> float | None:
    """Parse RedisVL's vector_distance alias without accepting NaN or infinity."""
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        return None
    try:
        distance = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(distance) or not 0.0 <= distance <= 2.0:
        return None
    return distance


def _parse_cached_answer(record: Mapping[str, Any]) -> CachedAnswer | None:
    """Validate JSON payload and cacheability tags returned from RediSearch."""
    try:
        answer_text = record.get("answer_text")
        citations_raw = json.loads(_required_text(record, "citations_json"))
        usage_raw = json.loads(_required_text(record, "usage_json"))
        if not isinstance(answer_text, str) or not isinstance(citations_raw, list):
            return None
        if not citations_raw or any(not isinstance(item, dict) for item in citations_raw):
            return None
        if usage_raw is not None and not isinstance(usage_raw, dict):
            return None
        grounded = _read_tag_bool(record.get("grounded"))
        standalone = _read_tag_bool(record.get("standalone"))
        refused = _read_tag_bool(record.get("refused"))
        if grounded is not True or standalone is not True or refused is not False:
            return None
        usage: dict[str, int | None] | None = None
        if usage_raw is not None:
            usage = {}
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = usage_raw.get(key)
                if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                    return None
                usage[key] = value
        return CachedAnswer(
            answer=answer_text,
            citations=tuple(dict(item) for item in citations_raw),
            usage=usage,
            grounded=True,
            standalone=True,
            refused=False,
        )
    except (json.JSONDecodeError, TypeError, ValueError):
        LOGGER.warning("semantic_cache_record_invalid", extra={"stage": "cache_record_validation"})
        return None


def _required_text(record: Mapping[str, Any], field_name: str) -> str:
    """Read one non-empty Redis text field."""
    value = record.get(field_name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"cached record is missing {field_name}")
    return value


def _read_tag_bool(value: object) -> bool | None:
    """Decode the string booleans stored in RediSearch tag fields."""
    if value is True or value == "true":
        return True
    if value is False or value == "false":
        return False
    return None


def _same_negation_polarity(query: str, cached_query: str) -> bool:
    """Reject semantically similar queries whose explicit polarity differs."""
    return (
        len(_NEGATION_RE.findall(query.casefold())) % 2
        == len(_NEGATION_RE.findall(cached_query.casefold())) % 2
    )
