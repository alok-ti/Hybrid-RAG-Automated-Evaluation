"""RedisVL semantic-cache schema, isolation, TTL, distance, and negation tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from redis.asyncio import Redis
from redisvl.query import VectorQuery

from app.cache.models import CACHE_TAG_DIMENSIONS, CachedAnswer, CacheDimensions
from app.cache.semantic import (
    SemanticAnswerCache,
    _build_index,
    _cache_filter,
    _parse_cached_answer,
)
from app.core.enums import RetrievalMode

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


class FakeRedisVLIndex:
    """Capture the RedisVL async index operations without contacting Redis."""

    def __init__(self, results: list[dict[str, Any]] | None = None) -> None:
        self.results = [] if results is None else results
        self.create_calls = 0
        self.loaded_data: list[dict[str, object]] = []
        self.loaded_keys: list[str] = []
        self.load_ttl: int | None = None
        self.query_object: VectorQuery | None = None
        self.purge_filters: list[str] = []
        self.purge_kwargs: list[dict[str, Any]] = []
        self.purge_error: Exception | None = None

    async def create(self, overwrite: bool = False, drop: bool = False) -> None:
        assert overwrite is False
        assert drop is False
        self.create_calls += 1

    async def load(
        self,
        data: list[dict[str, object]],
        *,
        keys: list[str] | None = None,
        ttl: int | None = None,
    ) -> list[str]:
        self.loaded_data.extend(data)
        self.loaded_keys.extend(keys or [])
        self.load_ttl = ttl
        return list(keys or [])

    async def query(self, query: VectorQuery) -> list[dict[str, Any]]:
        self.query_object = query
        return self.results

    async def drop_by_filter(self, filter_expression: object, **kwargs: Any) -> object:
        self.purge_filters.append(str(filter_expression))
        self.purge_kwargs.append(kwargs)
        if self.purge_error is not None:
            raise self.purge_error
        return object()


def _dimensions(*, commit_sha: str = "a" * 40) -> CacheDimensions:
    return CacheDimensions(
        repo_id="2ca56b8a-ff38-5033-a6d8-03ecfe5c4576",
        commit_sha=commit_sha,
        mode=RetrievalMode.DENSE,
        prompt_version="answer_v1:1a2b3c4d",
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=3,
        llm_model="llama3.1:8b",
        reranker_provider="none",
        reranker_model="none",
        code_language="unspecified",
    )


def _answer(**overrides: object) -> CachedAnswer:
    values: dict[str, object] = {
        "answer": "The auth module checks token expiration [1].",
        "citations": (
            {
                "n": 1,
                "chunk_id": "chunk-1",
                "path": "src/auth.py",
                "start_line": 1,
                "end_line": 3,
                "score": 0.9,
            },
        ),
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "grounded": True,
        "standalone": True,
        "refused": False,
    }
    values.update(overrides)
    return CachedAnswer(**values)  # type: ignore[arg-type]


def _record(query: str, distance: float) -> dict[str, Any]:
    answer = _answer()
    return {
        "query_text": query,
        "answer_text": answer.answer,
        "citations_json": json.dumps(list(answer.citations)),
        "usage_json": json.dumps(answer.usage),
        "grounded": "true",
        "standalone": "true",
        "refused": "false",
        VectorQuery.DISTANCE_ID: str(distance),
    }


def _cache(index: FakeRedisVLIndex, *, threshold: float = 0.2) -> SemanticAnswerCache:
    return SemanticAnswerCache(
        cast(Redis, object()),
        embedding_dimension=3,
        ttl_seconds=4321,
        max_cosine_distance=threshold,
        index=index,
    )


def test_cache_index_schema_is_versioned_dimension_specific_and_hash_backed() -> None:
    index = _build_index(cast(Redis, object()), 3)

    assert index.schema.index.name == "rag_answer_semantic_v1_3"
    assert index.schema.index.prefix == ["cache:semantic_answer:v1:3"]
    assert index.schema.index.storage_type.value == "hash"
    assert set(CACHE_TAG_DIMENSIONS).issubset(index.schema.fields)
    assert {"grounded", "standalone", "refused"}.issubset(index.schema.fields)
    vector = index.schema.fields["query_vector"]
    assert vector.attrs.dims == 3
    assert vector.attrs.distance_metric.value == "COSINE"


def test_cache_filter_expression_requires_all_tenant_commit_and_model_dimensions() -> None:
    expression = str(_cache_filter(_dimensions()))

    for tag_name in CACHE_TAG_DIMENSIONS:
        assert f"@{tag_name}:" in expression
    assert "@grounded:{true}" in expression
    assert "@standalone:{true}" in expression
    assert "@refused:{false}" in expression


@pytest.mark.asyncio
async def test_cache_store_uses_configured_ttl_vector_and_every_c8_tag() -> None:
    index = FakeRedisVLIndex()
    cache = _cache(index)
    dimensions = _dimensions()

    stored = await cache.put("How does auth work?", [1.0, 0.0, 0.0], dimensions, _answer())

    assert stored is True
    assert index.create_calls == 1
    assert index.load_ttl == 4321
    assert len(index.loaded_data) == 1
    record = index.loaded_data[0]
    assert tuple(dimensions.tag_values()) == CACHE_TAG_DIMENSIONS
    assert all(record[name] == value for name, value in dimensions.tag_values().items())
    assert record["query_vector"] == [1.0, 0.0, 0.0]
    assert record["grounded"] == "true"
    assert record["standalone"] == "true"
    assert record["refused"] == "false"
    assert index.loaded_keys[0].startswith("cache:semantic_answer:v1:3:")


@pytest.mark.asyncio
async def test_cache_lookup_filters_all_c8_tags_and_accepts_a_close_paraphrase() -> None:
    fixture_path = _REPOSITORY_ROOT / "backend/tests/fixtures/cache_query_pairs.json"
    fixture_pairs = json.loads(fixture_path.read_text(encoding="utf-8"))
    paraphrase = next(pair for pair in fixture_pairs if pair["kind"] == "paraphrase")
    index = FakeRedisVLIndex([_record(paraphrase["cached_query"], 0.05)])
    cache = _cache(index)

    result = await cache.get(paraphrase["query"], [1.0, 0.0, 0.0], _dimensions())

    assert result is not None
    assert result.answer == _answer().answer
    assert index.query_object is not None
    query_string = index.query_object.query_string()
    for tag_name in CACHE_TAG_DIMENSIONS:
        assert f"@{tag_name}:" in query_string
    assert "@grounded:{true}" in query_string
    assert "@standalone:{true}" in query_string
    assert "@refused:{false}" in query_string
    assert "a" * 40 in query_string
    assert len(index.purge_filters) == 1
    assert "@repo_id:" in index.purge_filters[0]
    assert "@commit_sha:" in index.purge_filters[0]
    assert "a" * 40 in index.purge_filters[0]

    await cache.get(paraphrase["query"], [1.0, 0.0, 0.0], _dimensions())
    assert len(index.purge_filters) == 1


@pytest.mark.asyncio
async def test_stale_commit_cleanup_repeats_only_when_repository_revision_changes() -> None:
    index = FakeRedisVLIndex()
    cache = _cache(index)

    await cache.get("First query", [1.0, 0.0, 0.0], _dimensions())
    await cache.get("Second query", [1.0, 0.0, 0.0], _dimensions())
    await cache.get("Updated revision", [1.0, 0.0, 0.0], _dimensions(commit_sha="b" * 40))

    assert len(index.purge_filters) == 2
    assert "a" * 40 in index.purge_filters[0]
    assert "b" * 40 in index.purge_filters[1]


@pytest.mark.asyncio
async def test_stale_cleanup_failure_does_not_prevent_a_valid_cache_hit() -> None:
    index = FakeRedisVLIndex([_record("How does auth work?", 0.05)])
    index.purge_error = RuntimeError("cleanup operation unavailable")

    result = await _cache(index).get("How does auth work?", [1.0, 0.0, 0.0], _dimensions())

    assert result is not None
    assert result.answer == _answer().answer
    assert index.query_object is not None


@pytest.mark.asyncio
async def test_negation_near_miss_is_rejected_even_when_vector_distance_is_close() -> None:
    fixture_path = _REPOSITORY_ROOT / "backend/tests/fixtures/cache_query_pairs.json"
    fixture_pairs = json.loads(fixture_path.read_text(encoding="utf-8"))
    near_miss = next(pair for pair in fixture_pairs if pair["kind"] == "negation_near_miss")
    index = FakeRedisVLIndex([_record(near_miss["cached_query"], 0.01)])
    cache = _cache(index)

    result = await cache.get(near_miss["query"], [1.0, 0.0, 0.0], _dimensions())

    assert near_miss["should_match"] is False
    assert result is None


@pytest.mark.asyncio
async def test_cache_distance_threshold_and_embedding_dimension_are_enforced() -> None:
    index = FakeRedisVLIndex([_record("How does auth work?", 0.21)])
    cache = _cache(index, threshold=0.2)

    assert await cache.get("How does auth work?", [1.0, 0.0, 0.0], _dimensions()) is None
    with pytest.raises(ValueError, match="dimension"):
        await cache.get("How does auth work?", [1.0, 0.0], _dimensions())


@pytest.mark.asyncio
async def test_malformed_cache_payload_is_a_miss() -> None:
    malformed = _record("How does auth work?", 0.0)
    malformed["citations_json"] = "not-json"
    index = FakeRedisVLIndex([malformed])

    result = await _cache(index).get("How does auth work?", [1.0, 0.0, 0.0], _dimensions())

    assert result is None


@pytest.mark.asyncio
async def test_malformed_cached_usage_is_a_miss() -> None:
    malformed = _record("How does auth work?", 0.0)
    malformed["usage_json"] = json.dumps({"prompt_tokens": 1.5})
    index = FakeRedisVLIndex([malformed])

    result = await _cache(index).get("How does auth work?", [1.0, 0.0, 0.0], _dimensions())

    assert result is None


def test_uncited_or_ungrounded_answers_cannot_be_constructed_for_cache() -> None:
    with pytest.raises(ValueError, match="at least one citation"):
        _answer(citations=())
    with pytest.raises(ValueError, match="only grounded"):
        _answer(grounded=False)


def test_nonstandalone_and_refused_records_fail_cache_payload_validation() -> None:
    for record in (
        _record("What about it?", 0.0) | {"standalone": "false"},
        _record("What about it?", 0.0) | {"refused": "true"},
    ):
        assert _parse_cached_answer(record) is None
