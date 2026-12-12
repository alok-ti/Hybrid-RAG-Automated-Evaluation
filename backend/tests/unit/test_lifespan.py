"""Unit tests for lifespan-owned clients, models, and service wiring."""

from __future__ import annotations

import pytest
from fastapi import FastAPI

from app.cache.semantic import SemanticAnswerCache
from app.core.config import Settings
from app.db.pg_registry import PgRepoRegistry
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


class FakeArqPool:
    """ARQ Redis-pool double recording shutdown."""

    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class FakeReranker:
    """Reranker lifecycle fake that does not load external model weights."""

    def __init__(self) -> None:
        self.enabled = True
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class FakeEmbedder:
    """Loaded embedding-model fake exposing a deterministic tokenizer."""

    def __init__(self) -> None:
        self.token_counter = self

    async def embed_query(self, _text: str, *, repo_id: str) -> list[float]:
        del repo_id
        return [1.0]

    def count(self, text: str) -> int:
        return len(text.split())


class FakeLLMClient:
    """Lifespan-owned LLM client double with observable cleanup."""

    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_lifespan_builds_query_services_and_closes_owned_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import main

    settings = Settings(_env_file=None, **BASE_SETTINGS)
    engine = FakeEngine()
    qdrant = FakeQdrantClient()
    redis = FakeRedisClient()
    arq_pool = FakeArqPool()
    embedder = FakeEmbedder()
    reranker = FakeReranker()
    llm_client = FakeLLMClient()
    session_factory = object()
    created: list[str] = []

    def get_settings() -> Settings:
        return settings

    def create_engine(config: Settings) -> FakeEngine:
        assert config is settings
        created.append("engine")
        return engine

    async def create_arq_pool(config: Settings) -> FakeArqPool:
        assert config is settings
        created.append("arq")
        return arq_pool

    def create_qdrant_client(config: Settings) -> FakeQdrantClient:
        assert config is settings
        created.append("qdrant")
        return qdrant

    def create_redis_client(config: Settings) -> FakeRedisClient:
        assert config is settings
        created.append("redis")
        return redis

    def create_request_session_factory(config: FakeEngine) -> object:
        assert config is engine
        return session_factory

    async def import_legacy_registry(_factory: object, _path: object) -> int:
        return 0

    class FakeEmbedderFactory:
        @staticmethod
        async def from_settings(config: Settings) -> FakeEmbedder:
            assert config is settings
            created.append("embedder")
            return embedder

    class FakeRerankerFactory:
        @staticmethod
        async def from_settings(config: Settings) -> FakeReranker:
            assert config is settings
            created.append("reranker")
            return reranker

    class FakeLLMFactory:
        @staticmethod
        def from_settings(config: Settings) -> FakeLLMClient:
            assert config is settings
            created.append("llm")
            return llm_client

    monkeypatch.setattr(main, "get_settings", get_settings)
    monkeypatch.setattr(main, "create_engine", create_engine)
    monkeypatch.setattr(main, "create_arq_pool", create_arq_pool)
    monkeypatch.setattr(main, "import_legacy_registry", import_legacy_registry)
    monkeypatch.setattr(main, "create_qdrant_client", create_qdrant_client)
    monkeypatch.setattr(main, "create_redis_client", create_redis_client)
    monkeypatch.setattr(main, "create_request_session_factory", create_request_session_factory)
    monkeypatch.setattr(main, "Embedder", FakeEmbedderFactory)
    monkeypatch.setattr(main, "Reranker", FakeRerankerFactory)
    monkeypatch.setattr(main, "OpenAICompatibleClient", FakeLLMFactory)
    app = FastAPI()

    async with lifespan(app):
        assert app.state.settings is settings
        assert app.state.engine is engine
        assert app.state.arq_pool is arq_pool
        assert app.state.qdrant is qdrant
        assert app.state.redis is redis
        assert app.state.rate_limiter.redis is redis
        assert app.state.session_factory is session_factory
        assert app.state.embedder is embedder
        assert app.state.reranker is reranker
        assert app.state.query_condensor is None
        assert app.state.llm_client is llm_client
        assert isinstance(app.state.repo_registry, PgRepoRegistry)
        assert app.state.repo_registry.session_factory is session_factory
        assert app.state.git_loader.settings is settings
        assert app.state.collection_name == "code_chunks_bge_small_en_v1_5_384"
        assert app.state.retrieval_pipeline is not None
        assert app.state.context_builder.max_tokens == settings.CONTEXT_MAX_TOKENS
        assert app.state.answer_prompt.prompt_version.startswith("answer_v1:")
        assert app.state.rag_service.llm is llm_client
        assert isinstance(app.state.answer_cache, SemanticAnswerCache)
        assert app.state.rag_service.answer_cache is app.state.answer_cache
        assert app.state.rag_service.query_logger is app.state.query_logger
        assert app.state.metrics.query_log_failures == 0
        assert app.state.rate_limiter.metrics is app.state.metrics
        assert created == ["engine", "arq", "qdrant", "redis", "embedder", "reranker", "llm"]
        assert not engine.disposed
        assert not arq_pool.closed
        assert not qdrant.closed
        assert not redis.closed
        assert not reranker.closed
        assert not llm_client.closed

    assert engine.disposed
    assert arq_pool.closed
    assert qdrant.closed
    assert redis.closed
    assert reranker.closed
    assert llm_client.closed
    for resource_name in ("engine", "qdrant", "redis", "rate_limiter", "embedder", "llm_client"):
        assert not hasattr(app.state, resource_name)
