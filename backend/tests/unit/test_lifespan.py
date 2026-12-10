"""Unit tests for lifespan-owned client creation and cleanup."""

import pytest
from fastapi import FastAPI

from app.core.config import Settings
from app.main import lifespan

BASE_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
    "REDIS_URL": "redis://localhost:6379/0",
    "QDRANT_URL": "http://localhost:6333",
}


class FakeEngine:
    """Engine test double recording disposal."""

    def __init__(self) -> None:
        self.disposed = False

    async def dispose(self) -> None:
        self.disposed = True


class FakeQdrantClient:
    """Qdrant test double recording closure."""

    def __init__(self) -> None:
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class FakeRedisClient:
    """Redis test double recording closure."""

    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_lifespan_creates_state_clients_and_closes_every_resource(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import main

    settings = Settings(_env_file=None, **BASE_SETTINGS)
    engine = FakeEngine()
    qdrant = FakeQdrantClient()
    redis = FakeRedisClient()
    session_factory = object()
    created: list[str] = []

    def get_settings() -> Settings:
        return settings

    def create_engine(config: Settings) -> FakeEngine:
        assert config is settings
        created.append("engine")
        return engine

    def create_qdrant_client(config: Settings) -> FakeQdrantClient:
        assert config is settings
        created.append("qdrant")
        return qdrant

    def create_redis_client(config: Settings) -> FakeRedisClient:
        assert config is settings
        created.append("redis")
        return redis

    def create_session_factory(config: FakeEngine) -> object:
        assert config is engine
        return session_factory

    monkeypatch.setattr(main, "get_settings", get_settings)
    monkeypatch.setattr(main, "create_engine", create_engine)
    monkeypatch.setattr(main, "create_qdrant_client", create_qdrant_client)
    monkeypatch.setattr(main, "create_redis_client", create_redis_client)
    monkeypatch.setattr(main, "create_session_factory", create_session_factory)
    app = FastAPI()

    async with lifespan(app):
        assert app.state.settings is settings
        assert app.state.engine is engine
        assert app.state.qdrant is qdrant
        assert app.state.redis is redis
        assert app.state.session_factory is not None
        assert created == ["engine", "qdrant", "redis"]
        assert not engine.disposed
        assert not qdrant.closed
        assert not redis.closed

    assert engine.disposed
    assert qdrant.closed
    assert redis.closed
