"""POST /query validation, SSE ordering, heartbeat, and disconnect tests."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import query as query_route
from app.api.routes.query import router as query_router
from app.clients.llm import LLMTokenUsage
from app.core.config import Settings, get_settings
from app.core.enums import RetrievalMode
from app.core.errors import LLMClientError, register_exception_handlers
from app.core.logging import RequestIdMiddleware
from app.db.registry import RepoRecord
from app.evaluation.metrics import SourceSpan
from app.generation.prompts import load_answer_prompt
from app.generation.service import RAGService
from app.observability.metrics import MetricRegistry
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.dense_search import DenseSearchHit
from app.retrieval.pipeline import PipelineChunk, PreparedQuery, RetrievalResult
from app.retrieval.query_analysis import analyze_query
from app.schemas.query import QueryRequest
from tests.fakes import FakeLLM, FakeQueryLogger, FakeRepoRegistry

BASE_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
    "REDIS_URL": "redis://localhost:6379/0",
    "QDRANT_URL": "http://localhost:6333",
    "RETRIEVE_K": 10,
    "FINAL_K": 3,
}
REPO_ID = "2ca56b8a-ff38-5033-a6d8-03ecfe5c4576"
COMMIT_SHA = "a" * 40


def _record(*, indexed: bool = True) -> RepoRecord:
    return RepoRecord(
        repo_id=REPO_ID,
        canonical_url="https://github.com/example/project",
        owner="example",
        name="project",
        last_indexed_sha=COMMIT_SHA if indexed else None,
        embed_model="test-embedding" if indexed else None,
        chunker_version="test-chunker" if indexed else None,
    )


def _retrieval_result() -> RetrievalResult:
    hit = DenseSearchHit(
        point_id="chunk-1",
        score=0.91,
        repo_id=REPO_ID,
        commit_sha=COMMIT_SHA,
        span=SourceSpan("src/auth.py", 3, 5),
        text="def authenticate(user):\n    return user.is_active",
        header="# src/auth.py | function authenticate | lines 3-5",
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
    )


class AllowRateLimiter:
    async def consume(
        self,
        *,
        action: str,
        api_key: str | None,
        client_ip: str | None,
        limit: int,
        window_seconds: int,
    ) -> None:
        del action, api_key, client_ip, limit, window_seconds


class FakeRetrieval:
    def __init__(self, result: RetrievalResult) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []
        self.prepared_calls: list[PreparedQuery] = []

    async def prepare(
        self,
        repo_id: str,
        query: str,
        *,
        mode: RetrievalMode | str,
        history: Sequence[tuple[str, str]] | None = None,
        top_k: int | None = None,
    ) -> PreparedQuery:
        self.calls.append(
            {
                "repo_id": repo_id,
                "query": query,
                "mode": mode,
                "history": history,
                "top_k": top_k,
            }
        )
        return PreparedQuery(
            repo_id=repo_id,
            query=query,
            mode=RetrievalMode(mode),
            history=tuple(history or ()),
            top_k=top_k or 3,
            analysis=analyze_query(query),
            query_vector=(0.1, 0.2),
            analysis_ms=0.1,
            embedding_ms=0.2,
            started_at=time.perf_counter(),
        )

    async def retrieve_prepared(self, prepared: PreparedQuery) -> RetrievalResult:
        self.prepared_calls.append(prepared)
        return self.result


def _make_app(
    llm: FakeLLM,
    *,
    records: Sequence[RepoRecord] | None = None,
    query_logger: FakeQueryLogger | None = None,
) -> tuple[FastAPI, FakeRepoRegistry, RAGService, FakeQueryLogger, FakeRetrieval]:
    selected_logger = query_logger or FakeQueryLogger()
    registry = FakeRepoRegistry([_record()] if records is None else records)
    retrieval = FakeRetrieval(_retrieval_result())
    settings = Settings(_env_file=None, **BASE_SETTINGS)
    metrics = MetricRegistry()
    service = RAGService(
        settings=settings,
        registry=registry,
        retriever=retrieval,
        context_builder=ContextBuilder(lambda text: len(text.split()), max_tokens=1000),
        prompt=load_answer_prompt(),
        llm=llm,
        query_logger=selected_logger,
        query_metrics=metrics,
    )
    api = FastAPI()
    api.include_router(query_router)
    register_exception_handlers(api)
    api.dependency_overrides[get_settings] = lambda: settings
    api.state.settings = settings
    api.state.metrics = metrics
    api.state.rate_limiter = AllowRateLimiter()
    api.state.repo_registry = registry
    api.state.rag_service = service
    return api, registry, service, selected_logger, retrieval


def _parse_sse(raw: str) -> list[tuple[str, object]]:
    events: list[tuple[str, object]] = []
    for block in raw.strip().split("\n\n"):
        if not block or block.startswith(":"):
            continue
        event_name: str | None = None
        data: object = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = json.loads(line.removeprefix("data: "))
        if event_name is not None:
            events.append((event_name, data))
    return events


def test_post_query_emits_c9_sse_order_and_required_headers() -> None:
    llm = FakeLLM(
        ["The function checks the user's status ", "[1] and returns it [99]."],
        usage=LLMTokenUsage(prompt_tokens=33, completion_tokens=10, total_tokens=43),
    )
    api, _registry, _service, _logger, retrieval = _make_app(llm)
    client = TestClient(RequestIdMiddleware(api))

    response = client.post(
        "/query",
        json={"repo_id": REPO_ID, "query": "What does authenticate do?", "mode": "dense"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    events = _parse_sse(response.text)
    assert [name for name, _data in events] == [
        "meta",
        "token",
        "token",
        "citations",
        "telemetry",
        "done",
    ]
    assert events[0][1]["mode"] == "dense"
    assert events[0][1]["cache_hit"] is False
    assert events[1][1] == {"t": "The function checks the user's status "}
    assert events[2][1] == {"t": "[1] and returns it ."}
    assert events[3][1][0]["path"] == "src/auth.py"
    assert events[5][1]["usage"] == {
        "prompt_tokens": 33,
        "completion_tokens": 10,
        "total_tokens": 43,
    }
    assert retrieval.calls[0]["top_k"] == 3
    assert llm.streams[0].closed
    metrics = api.state.metrics.render_prometheus()
    assert 'rag_query_requests_total{outcome="completed"} 1' in metrics
    assert 'rag_cache_operations_total{result="miss"} 1' in metrics
    assert REPO_ID not in metrics
    assert "What does authenticate do?" not in metrics


def test_midstream_llm_failure_becomes_a_terminal_error_event() -> None:
    llm = FakeLLM(
        ["Partial answer "],
        failure=LLMClientError("LLM stream failed after the response started"),
    )
    api, _registry, _service, _logger, _retrieval = _make_app(llm)
    client = TestClient(api)

    response = client.post(
        "/query",
        json={"repo_id": REPO_ID, "query": "What does authenticate do?", "mode": "dense"},
    )

    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert [name for name, _data in events] == ["meta", "error"]
    assert events[-1][1] == {
        "code": "llm_error",
        "message": "LLM stream failed after the response started",
    }
    assert llm.streams[0].closed


def test_missing_or_unindexed_repository_returns_c10_json_before_sse() -> None:
    unknown_id = str(uuid4())
    llm = FakeLLM(["must not run"])
    api, registry, _service, _logger, _retrieval = _make_app(llm)
    client = TestClient(api)

    missing = client.post("/query", json={"repo_id": unknown_id, "query": "Find auth"})
    unindexed_id = str(uuid4())
    unindexed = _record(indexed=False)
    unindexed = RepoRecord(
        repo_id=unindexed_id,
        canonical_url="https://github.com/example/unindexed",
        owner="example",
        name="unindexed",
    )
    registry.records[unindexed_id] = unindexed
    conflict = client.post("/query", json={"repo_id": unindexed_id, "query": "Find auth"})

    assert missing.status_code == 404
    assert missing.headers["content-type"].startswith("application/json")
    assert missing.json()["error"]["code"] == "not_found"
    assert conflict.status_code == 409
    assert conflict.headers["content-type"].startswith("application/json")
    assert conflict.json()["error"]["code"] == "conflict"
    assert llm.streams == []


def test_query_and_history_validation_and_top_k_limit_are_pre_stream() -> None:
    llm = FakeLLM(["must not run"])
    api, _registry, _service, _logger, _retrieval = _make_app(llm)
    client = TestClient(api)

    empty_query = client.post("/query", json={"repo_id": REPO_ID, "query": "   "})
    too_much_history = client.post(
        "/query",
        json={
            "repo_id": REPO_ID,
            "query": "Find auth",
            "history": [{"user": f"q{i}", "assistant": f"a{i}"} for i in range(7)],
        },
    )
    too_long_query = client.post(
        "/query",
        json={"repo_id": REPO_ID, "query": "q" * 2001},
    )
    too_long_history = client.post(
        "/query",
        json={
            "repo_id": REPO_ID,
            "query": "Find auth",
            "history": [{"user": "u" * 4000, "assistant": "a" * 4000} for _ in range(3)],
        },
    )
    malformed_history = client.post(
        "/query",
        json={
            "repo_id": REPO_ID,
            "query": "Find auth",
            "history": [{"user": " ", "assistant": "answer"}],
        },
    )
    invalid_repo_id = client.post(
        "/query",
        json={"repo_id": "not-a-uuid", "query": "Find auth"},
    )
    too_many_results = client.post(
        "/query",
        json={"repo_id": REPO_ID, "query": "Find auth", "top_k": 101},
    )

    assert empty_query.status_code == 422
    assert too_long_query.status_code == 422
    assert too_much_history.status_code == 422
    assert too_long_history.status_code == 422
    assert malformed_history.status_code == 422
    assert invalid_repo_id.status_code == 422
    assert empty_query.json()["error"]["code"] == "validation_error"
    assert too_long_query.json()["error"]["code"] == "validation_error"
    assert too_much_history.json()["error"]["code"] == "validation_error"
    assert too_long_history.json()["error"]["code"] == "validation_error"
    assert malformed_history.json()["error"]["code"] == "validation_error"
    assert invalid_repo_id.json()["error"]["code"] == "validation_error"
    assert too_many_results.status_code == 400
    assert too_many_results.json()["error"]["code"] == "bad_request"
    assert llm.streams == []


def test_query_request_accepts_six_history_turns_and_canonicalizes_repository_uuid() -> None:
    uppercase_id = REPO_ID.upper()
    request = QueryRequest.model_validate(
        {
            "repo_id": uppercase_id,
            "query": "  Find auth  ",
            "history": [{"user": " q ", "assistant": " a "} for _ in range(6)],
        }
    )

    assert request.repo_id == REPO_ID
    assert request.query == "Find auth"
    assert request.history_pairs() == [("q", "a")] * 6


@pytest.mark.asyncio
async def test_sse_body_sends_fifteen_second_heartbeat_without_aborting_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(query_route, "HEARTBEAT_SECONDS", 0.01)
    llm = FakeLLM([], block_after_chunks=True)
    api, _registry, service, _logger, _retrieval = _make_app(llm)
    del api
    payload = QueryRequest.model_validate(
        {"repo_id": REPO_ID, "query": "Find auth", "mode": "dense"}
    )
    body = query_route._sse_body(service, payload, _record())

    metadata = await anext(body)
    heartbeat = await asyncio.wait_for(anext(body), timeout=1.0)
    await body.aclose()

    assert b"event: meta" in metadata
    assert heartbeat == b": heartbeat\n\n"
    assert llm.streams[0].closed


@pytest.mark.asyncio
async def test_http_disconnect_cancels_generation_closes_llm_and_records_partial_query() -> None:
    llm = FakeLLM(["partial answer"], block_after_chunks=True)
    query_logger = FakeQueryLogger()
    api, _registry, _service, _logger, _retrieval = _make_app(llm, query_logger=query_logger)
    app = RequestIdMiddleware(api)
    body = json.dumps(
        {"repo_id": REPO_ID, "query": "What does authenticate do?", "mode": "dense"}
    ).encode()
    disconnected = asyncio.Event()
    request_sent = False
    sent_messages: list[dict[str, object]] = []

    async def receive() -> dict[str, object]:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, object]) -> None:
        sent_messages.append(message)

    async def disconnect_during_model_generation() -> None:
        while not llm.streams:
            await asyncio.sleep(0)
        await llm.streams[0].waiting.wait()
        disconnected.set()

    disconnect_task = asyncio.create_task(disconnect_during_model_generation())
    scope: dict[str, object] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/query",
        "raw_path": b"/query",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"testserver"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    await asyncio.wait_for(app(scope, receive, send), timeout=2.0)
    await disconnect_task

    assert not any(
        message.get("type") == "http.response.body" and b"event: token" in message.get("body", b"")
        for message in sent_messages
    )
    assert llm.streams and llm.streams[0].closed
    assert query_logger.records
    assert query_logger.records[0]["emitted_characters"] == 0
