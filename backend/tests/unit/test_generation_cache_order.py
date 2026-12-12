"""Request-order, cache-bypass, refusal, and citation-retry tests."""

from __future__ import annotations

import time
from collections.abc import Sequence

import pytest

from app.cache.models import CachedAnswer, CacheDimensions
from app.clients.llm import ChatMessage
from app.core.config import Settings
from app.core.enums import RetrievalMode
from app.db.registry import RepoRecord
from app.evaluation.metrics import SourceSpan
from app.generation.guardrails import GuardrailDecision
from app.generation.prompts import load_answer_prompt
from app.generation.service import RAGService
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.dense_search import DenseSearchHit
from app.retrieval.pipeline import PipelineChunk, PreparedQuery, RetrievalResult
from app.retrieval.query_analysis import analyze_query
from app.schemas.query import QueryRequest
from tests.fakes import FakeLLMStream

REPO_ID = "2ca56b8a-ff38-5033-a6d8-03ecfe5c4576"
COMMIT_SHA = "a" * 40
BASE_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
    "REDIS_URL": "redis://localhost:6379/0",
    "QDRANT_URL": "http://localhost:6333",
    "EMBEDDING_DIM": 2,
    "RETRIEVE_K": 10,
    "FINAL_K": 3,
}


def _record() -> RepoRecord:
    return RepoRecord(
        repo_id=REPO_ID,
        canonical_url="https://github.com/example/project",
        owner="example",
        name="project",
        last_indexed_sha=COMMIT_SHA,
        embed_model="test-model",
        chunker_version="test-chunker",
    )


def _retrieval_result() -> RetrievalResult:
    hit = DenseSearchHit(
        point_id="chunk-1",
        score=0.91,
        repo_id=REPO_ID,
        commit_sha=COMMIT_SHA,
        span=SourceSpan("src/auth.py", 3, 5),
        text="def authenticate(user):\n    return user.is_active",
        language="python",
        symbol_name="authenticate",
        symbol_kind="function",
    )
    chunk = PipelineChunk(
        hit=hit,
        score=0.91,
        raw_score=0.91,
        probability_score=None,
        source_mode=RetrievalMode.DENSE,
    )
    return RetrievalResult(
        mode=RetrievalMode.DENSE,
        source_mode=RetrievalMode.DENSE,
        query="What does authenticate do?",
        clean_query="What does authenticate do?",
        chunks=(chunk,),
        stage_timings_ms={
            "analysis": 0.1,
            "rewrite": 0.0,
            "query_embedding": 0.2,
            "retrieval": 0.3,
            "rerank": 0.0,
            "total": 0.6,
        },
        raw_candidate_count=1,
        top_dense_score=0.91,
    )


def _cached_answer(text: str = "The user status is checked [1].") -> CachedAnswer:
    return CachedAnswer(
        answer=text,
        citations=(
            {
                "n": 1,
                "chunk_id": "chunk-1",
                "path": "src/auth.py",
                "start_line": 3,
                "end_line": 5,
                "score": 0.91,
            },
        ),
        usage={"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
        grounded=True,
        standalone=True,
        refused=False,
    )


class OrderedRegistry:
    """Registry fake that exposes repository validation in the request trace."""

    def __init__(self, events: list[str]) -> None:
        self.events = events

    async def get(self, repo_id: str) -> RepoRecord | None:
        self.events.append("repository_validation")
        return _record() if repo_id == REPO_ID else None


class OrderedRetrieval:
    """Prepared-query fake that exposes the one-embedding retrieval sequence."""

    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.prepared: PreparedQuery | None = None
        self.result = _retrieval_result()

    async def prepare(
        self,
        repo_id: str,
        query: str,
        *,
        mode: RetrievalMode | str,
        history: Sequence[tuple[str, str]] | None = None,
        top_k: int | None = None,
    ) -> PreparedQuery:
        self.events.append("request_validation")
        self.events.append("embedding")
        prepared = PreparedQuery(
            repo_id=repo_id,
            query=query,
            mode=RetrievalMode(mode),
            history=tuple(history or ()),
            top_k=top_k or 3,
            analysis=analyze_query(query),
            query_vector=(0.6, 0.8),
            analysis_ms=0.1,
            embedding_ms=0.2,
            started_at=time.perf_counter(),
        )
        self.prepared = prepared
        return prepared

    async def retrieve_prepared(self, prepared: PreparedQuery) -> RetrievalResult:
        assert self.prepared is prepared
        self.events.append("rewrite")
        self.events.append("retrieval")
        return self.result


class OrderedCache:
    """Cache fake recording vector lookup and store operations."""

    def __init__(self, events: list[str], hit: CachedAnswer | None = None) -> None:
        self.events = events
        self.hit = hit
        self.get_calls: list[tuple[str, tuple[float, ...], CacheDimensions]] = []
        self.put_calls: list[tuple[str, tuple[float, ...], CacheDimensions, CachedAnswer]] = []

    async def get(
        self,
        query_text: str,
        query_vector: Sequence[float],
        dimensions: CacheDimensions,
    ) -> CachedAnswer | None:
        self.events.append("cache_lookup")
        self.get_calls.append((query_text, tuple(query_vector), dimensions))
        return self.hit

    async def put(
        self,
        query_text: str,
        query_vector: Sequence[float],
        dimensions: CacheDimensions,
        answer: CachedAnswer,
    ) -> bool:
        self.events.append("cache_store")
        self.put_calls.append((query_text, tuple(query_vector), dimensions, answer))
        return True


class OrderedGuardrail:
    """Mode-aware guardrail fake with a configurable refusal decision."""

    def __init__(self, events: list[str], *, allowed: bool = True) -> None:
        self.events = events
        self.allowed = allowed

    def decide(
        self,
        mode: RetrievalMode | str,
        retrieval_result: RetrievalResult,
    ) -> GuardrailDecision:
        self.events.append("guardrail")
        selected_mode = RetrievalMode(mode)
        return GuardrailDecision(
            mode=selected_mode,
            action="allow" if self.allowed else "refuse",
            score=0.91,
            threshold=0.75 if self.allowed else 0.99,
            reason="confidence_threshold_met" if self.allowed else "confidence_below_threshold",
        )


class OrderedLLM:
    """Scripted multi-attempt model fake recording every generation call."""

    def __init__(self, events: list[str], answers: Sequence[Sequence[str]]) -> None:
        self.events = events
        self.answers = [tuple(answer) for answer in answers]
        self.messages: list[tuple[ChatMessage, ...]] = []
        self.streams: list[FakeLLMStream] = []

    def stream(self, messages: Sequence[ChatMessage]) -> FakeLLMStream:
        self.events.append("generation")
        self.messages.append(tuple(dict(message) for message in messages))
        if not self.answers:
            raise AssertionError("unexpected extra LLM generation call")
        stream = FakeLLMStream(self.answers.pop(0))
        self.streams.append(stream)
        return stream


class ServiceHarness:
    """Bundle the request-order fakes for focused service tests."""

    def __init__(
        self,
        *,
        answers: Sequence[Sequence[str]],
        cache_hit: CachedAnswer | None = None,
        allowed: bool = True,
        settings_overrides: dict[str, object] | None = None,
    ) -> None:
        self.events: list[str] = []
        settings_values: dict[str, object] = dict(BASE_SETTINGS)
        if settings_overrides:
            settings_values.update(settings_overrides)
        self.settings = Settings(_env_file=None, **settings_values)
        self.retrieval = OrderedRetrieval(self.events)
        self.cache = OrderedCache(self.events, cache_hit)
        self.guardrail = OrderedGuardrail(self.events, allowed=allowed)
        self.llm = OrderedLLM(self.events, answers)
        self.service = RAGService(
            settings=self.settings,
            registry=OrderedRegistry(self.events),
            retriever=self.retrieval,
            context_builder=ContextBuilder(lambda text: len(text.split()), max_tokens=1000),
            prompt=load_answer_prompt(),
            llm=self.llm,
            guardrail=self.guardrail,
            answer_cache=self.cache,
        )


def _request(**overrides: object) -> QueryRequest:
    values: dict[str, object] = {
        "repo_id": REPO_ID,
        "query": "What does authenticate do?",
        "mode": "dense",
        "use_cache": True,
    }
    values.update(overrides)
    return QueryRequest.model_validate(values)


@pytest.mark.asyncio
async def test_request_order_validates_embeds_caches_then_rewrites_and_generates() -> None:
    harness = ServiceHarness(answers=[["The user status is checked [1]."]])

    events = [event async for event in harness.service.answer(_request())]

    assert harness.events == [
        "repository_validation",
        "request_validation",
        "embedding",
        "cache_lookup",
        "rewrite",
        "retrieval",
        "guardrail",
        "generation",
        "cache_store",
    ]
    assert len(harness.cache.get_calls) == 1
    assert len(harness.cache.put_calls) == 1
    assert harness.cache.get_calls[0][1] == (0.6, 0.8)
    assert harness.cache.put_calls[0][1] == (0.6, 0.8)
    assert [event.name for event in events] == [
        "meta",
        "token",
        "citations",
        "telemetry",
        "done",
    ]
    assert events[-1].data["cached"] is False


@pytest.mark.asyncio
async def test_semantic_cache_hit_skips_rewrite_retrieval_guardrail_and_generation() -> None:
    harness = ServiceHarness(
        answers=[],
        cache_hit=_cached_answer(),
    )

    events = [event async for event in harness.service.answer(_request())]

    assert harness.events == [
        "repository_validation",
        "request_validation",
        "embedding",
        "cache_lookup",
    ]
    assert len(harness.cache.get_calls) == 1
    assert harness.cache.put_calls == []
    assert events[0].data["cache_hit"] is True
    assert events[-1].data == {
        "refused": False,
        "cached": True,
        "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
    }


@pytest.mark.asyncio
async def test_use_cache_false_bypasses_both_lookup_and_store() -> None:
    harness = ServiceHarness(answers=[["The user status is checked [1]."]])

    events = [event async for event in harness.service.answer(_request(use_cache=False))]

    assert harness.events == [
        "repository_validation",
        "request_validation",
        "embedding",
        "rewrite",
        "retrieval",
        "guardrail",
        "generation",
    ]
    assert harness.cache.get_calls == []
    assert harness.cache.put_calls == []
    assert events[-1].data["refused"] is False


@pytest.mark.asyncio
async def test_guardrail_refusal_never_calls_the_llm_or_stores_an_answer() -> None:
    harness = ServiceHarness(answers=[["must not be called"]], allowed=False)

    events = [event async for event in harness.service.answer(_request(use_cache=False))]

    assert "generation" not in harness.events
    assert harness.cache.put_calls == []
    assert [event.name for event in events] == ["meta", "citations", "telemetry", "done"]
    assert events[-1].data["refused"] is True


@pytest.mark.asyncio
async def test_zero_citation_answer_is_refused_and_never_cached() -> None:
    harness = ServiceHarness(answers=[["An unsupported uncited guess."]])

    events = [event async for event in harness.service.answer(_request())]

    assert harness.events.count("generation") == 1
    assert harness.cache.put_calls == []
    assert all(event.name != "token" for event in events)
    assert events[-1].data["refused"] is True


@pytest.mark.asyncio
async def test_stricter_regeneration_runs_once_and_only_exposes_cited_retry() -> None:
    harness = ServiceHarness(
        answers=[
            ["First ungrounded attempt."],
            ["The user status is checked [1]."],
        ],
        settings_overrides={"GUARDRAIL_STRICT_REGENERATION_ENABLED": True},
    )

    events = [event async for event in harness.service.answer(_request())]

    assert harness.events.count("generation") == 2
    assert len(harness.cache.put_calls) == 1
    assert any(
        "Strict citation retry" in message[0]["content"] for message in harness.llm.messages[1:]
    )
    token_text = "".join(event.data["t"] for event in events if event.name == "token")
    assert token_text == "The user status is checked [1]."
    assert "First ungrounded attempt" not in token_text
    assert events[-1].data["refused"] is False


@pytest.mark.asyncio
async def test_history_requests_are_not_cached_as_standalone_answers() -> None:
    harness = ServiceHarness(answers=[["The user status is checked [1]."]])

    events = [
        event
        async for event in harness.service.answer(
            _request(history=[{"user": "Where is it?", "assistant": "In auth.py."}])
        )
    ]

    assert "cache_lookup" not in harness.events
    assert "cache_store" not in harness.events
    assert harness.retrieval.prepared is not None
    assert harness.retrieval.prepared.history == (("Where is it?", "In auth.py."),)
    assert events[-1].data["refused"] is False
