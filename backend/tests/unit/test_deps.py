"""Unit tests for dependencies exposing lifespan-owned application state."""

from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi import FastAPI
from starlette.requests import Request

from app.core.deps import (
    get_db_session,
    get_qdrant_client,
    get_redis_client,
    get_session_factory,
)


class FakeSession:
    """Async context-managed stand-in for an SQLAlchemy session."""

    def __init__(self) -> None:
        self.closed = False

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *args: object) -> None:
        self.closed = True


class FakeSessionFactory:
    """Callable that creates fake database sessions."""

    def __init__(self) -> None:
        self.session = FakeSession()

    def __call__(self) -> FakeSession:
        return self.session


@pytest.mark.asyncio
async def test_client_dependencies_read_application_state() -> None:
    app = FastAPI()
    qdrant = object()
    redis = object()
    session_factory = FakeSessionFactory()
    app.state.qdrant = qdrant
    app.state.redis = redis
    app.state.session_factory = session_factory
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "headers": [],
        "server": ("test", 80),
        "client": ("127.0.0.1", 1),
        "app": app,
    }
    request = Request(scope)

    assert get_qdrant_client(request) is qdrant
    assert get_redis_client(request) is redis
    assert get_session_factory(request) is session_factory

    session_generator: AsyncIterator[object] = get_db_session(session_factory)  # type: ignore[arg-type]
    session = await anext(session_generator)
    assert session is session_factory.session
    await session_generator.aclose()
    assert session_factory.session.closed
