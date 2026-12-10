"""Unit tests for service-client factories; all network calls are faked."""

import sys
from types import ModuleType
from typing import Any

import pytest
from redis.asyncio import Redis

from app.clients.qdrant import create_qdrant_client
from app.clients.redis import create_redis_client
from app.core.config import Settings
from app.db.session import create_engine, create_session_factory

BASE_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
    "REDIS_URL": "redis://:redis-password@localhost:6379/0",
    "QDRANT_URL": "http://localhost:6333",
}


def test_qdrant_client_uses_configured_url_and_optional_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, Any] = {}

    class FakeQdrantClient:
        def __init__(self, **kwargs: Any) -> None:
            observed.update(kwargs)

    qdrant_module = ModuleType("qdrant_client")
    qdrant_module.AsyncQdrantClient = FakeQdrantClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qdrant_client", qdrant_module)
    settings = Settings(_env_file=None, **BASE_SETTINGS, QDRANT_API_KEY="qdrant-key")

    client = create_qdrant_client(settings)

    assert isinstance(client, FakeQdrantClient)
    assert observed == {
        "url": "http://localhost:6333",
        "api_key": "qdrant-key",
        "timeout": 10,
    }


def test_qdrant_client_omits_empty_optional_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, Any] = {}

    class FakeQdrantClient:
        def __init__(self, **kwargs: Any) -> None:
            observed.update(kwargs)

    qdrant_module = ModuleType("qdrant_client")
    qdrant_module.AsyncQdrantClient = FakeQdrantClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qdrant_client", qdrant_module)
    settings = Settings(_env_file=None, **BASE_SETTINGS, QDRANT_API_KEY="")

    create_qdrant_client(settings)

    assert observed["api_key"] is None


def test_redis_factory_uses_database_zero_and_decodes_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, Any] = {}
    sentinel = object()

    def from_url(cls: type[Redis], url: str, **kwargs: Any) -> object:
        observed.update(url=url, kwargs=kwargs)
        return sentinel

    monkeypatch.setattr(Redis, "from_url", classmethod(from_url))
    settings = Settings(_env_file=None, **BASE_SETTINGS)

    client = create_redis_client(settings)

    assert client is sentinel
    assert observed == {
        "url": "redis://:redis-password@localhost:6379/0",
        "kwargs": {"decode_responses": True},
    }


@pytest.mark.asyncio
async def test_async_database_engine_and_session_factory() -> None:
    settings = Settings(_env_file=None, **BASE_SETTINGS)
    engine = create_engine(settings)
    factory = create_session_factory(engine)

    assert engine.url.drivername == "postgresql+asyncpg"
    assert factory.kw["expire_on_commit"] is False

    await engine.dispose()
