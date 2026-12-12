"""FastAPI application factory and lifespan wiring.

Clients, local models, and retrieval/generation services are created once in
lifespan and stored on ``app.state``; owned resources are closed on shutdown.
No module-level network connections or model loads occur at import time.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import TYPE_CHECKING, cast

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from app.api.routes.evaluations import router as evaluations_router
from app.api.routes.health import router as health_router
from app.api.routes.metrics import router as metrics_router
from app.api.routes.query import router as query_router
from app.api.routes.repos import router as repos_router
from app.cache.semantic import SemanticAnswerCache
from app.clients.arq import create_arq_pool
from app.clients.llm import OpenAICompatibleClient
from app.clients.qdrant import create_qdrant_client
from app.clients.redis import create_redis_client
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import RequestIdMiddleware, configure_logging, get_logger
from app.core.rate_limit import RedisEvalClient, RedisRateLimiter
from app.core.request_limits import RequestLimitsMiddleware
from app.db.legacy_import import import_legacy_registry
from app.db.pg_registry import PgRepoRegistry
from app.db.query_logger import PgQueryLogger
from app.db.session import create_engine, create_request_session_factory
from app.generation.guardrails import GuardrailPolicy
from app.generation.prompts import load_answer_prompt
from app.generation.service import RAGService
from app.ingestion.embedder import Embedder
from app.ingestion.git_loader import GitLoader
from app.ingestion.indexer import collection_name_for_model
from app.observability.metrics import MetricRegistry
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.dense_search import DenseSearcher
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.pipeline import RetrievalPipeline
from app.retrieval.query_rewriter import OpenAIHistoryCondensor
from app.retrieval.reranker import Reranker

if TYPE_CHECKING:
    from qdrant_client import AsyncQdrantClient

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create shared clients and services at startup and close owned resources."""
    configured_settings = getattr(app.state, "configured_settings", None)
    settings = configured_settings if isinstance(configured_settings, Settings) else get_settings()
    configure_logging(settings.LOG_LEVEL)

    async with AsyncExitStack() as stack:
        engine = create_engine(settings)
        stack.push_async_callback(engine.dispose)
        session_factory = create_request_session_factory(engine)
        await import_legacy_registry(session_factory, settings.DATA_DIR / "repo_registry.json")

        arq_pool = await create_arq_pool(settings)
        stack.push_async_callback(arq_pool.aclose)
        qdrant_client: AsyncQdrantClient = create_qdrant_client(settings)
        stack.push_async_callback(qdrant_client.close)

        redis_client = create_redis_client(settings)
        stack.push_async_callback(redis_client.aclose)
        metrics = MetricRegistry()
        # redis-py types its shared Redis API with a sync/async union; this is an async client.
        rate_limiter = RedisRateLimiter(cast(RedisEvalClient, redis_client), metrics)

        embedder = await Embedder.from_settings(settings)
        reranker = await Reranker.from_settings(settings)
        stack.push_async_callback(reranker.aclose)

        condensor = (
            OpenAIHistoryCondensor.from_settings(settings) if settings.QUERY_REWRITE_LLM else None
        )
        if condensor is not None:
            stack.push_async_callback(condensor.aclose)

        llm_client = OpenAICompatibleClient.from_settings(settings)
        stack.push_async_callback(llm_client.aclose)

        repo_registry = PgRepoRegistry(session_factory)
        collection_name = collection_name_for_model(
            settings.EMBEDDING_MODEL,
            settings.EMBEDDING_DIM,
        )
        dense_searcher = DenseSearcher(
            qdrant_client,
            collection_name,
            default_limit=settings.RETRIEVE_K,
            exact_search=True,
        )
        hybrid_searcher = HybridSearcher(
            qdrant_client,
            collection_name,
            retrieve_k=settings.RETRIEVE_K,
            exact_search=True,
        )
        retriever = RetrievalPipeline(
            embedder=embedder,
            dense_searcher=dense_searcher,
            hybrid_searcher=hybrid_searcher,
            reranker=reranker,
            retrieve_k=settings.RETRIEVE_K,
            final_k=settings.FINAL_K,
            query_rewrite_enabled=settings.QUERY_REWRITE_LLM,
            condensor=condensor,
        )
        token_counter = embedder.token_counter
        context_builder = ContextBuilder(
            token_counter=token_counter.count,
            max_tokens=settings.CONTEXT_MAX_TOKENS,
        )
        answer_prompt = load_answer_prompt("answer_v1")
        guardrail = GuardrailPolicy.from_file(settings.GUARDRAIL_CALIBRATION_PATH)
        answer_cache = (
            SemanticAnswerCache(
                redis_client,
                embedding_dimension=settings.EMBEDDING_DIM,
                ttl_seconds=settings.SEMANTIC_CACHE_TTL_SECONDS,
                max_cosine_distance=settings.SEMANTIC_CACHE_MAX_COSINE_DISTANCE,
            )
            if settings.SEMANTIC_CACHE_ENABLED
            else None
        )
        query_logger = PgQueryLogger(session_factory)
        rag_service = RAGService(
            settings=settings,
            registry=repo_registry,
            retriever=retriever,
            context_builder=context_builder,
            prompt=answer_prompt,
            llm=llm_client,
            guardrail=guardrail,
            answer_cache=answer_cache,
            query_logger=query_logger,
            query_log_failure_metric=metrics,
            query_metrics=metrics,
        )

        app.state.settings = settings
        app.state.engine = engine
        app.state.session_factory = session_factory
        app.state.arq_pool = arq_pool
        app.state.qdrant = qdrant_client
        app.state.redis = redis_client
        app.state.rate_limiter = rate_limiter
        app.state.embedder = embedder
        app.state.reranker = reranker
        app.state.query_condensor = condensor
        app.state.llm_client = llm_client
        app.state.repo_registry = repo_registry
        app.state.git_loader = GitLoader(settings)
        app.state.collection_name = collection_name
        app.state.dense_searcher = dense_searcher
        app.state.hybrid_searcher = hybrid_searcher
        app.state.retrieval_pipeline = retriever
        app.state.context_builder = context_builder
        app.state.answer_prompt = answer_prompt
        app.state.guardrail = guardrail
        app.state.answer_cache = answer_cache
        app.state.query_logger = query_logger
        app.state.metrics = metrics
        app.state.rag_service = rag_service

        logger.info(
            "application_started",
            app_env=settings.APP_ENV,
            reranker_enabled=reranker.enabled,
            query_rewrite_enabled=condensor is not None,
            generation_enabled=True,
        )
        try:
            yield
        finally:
            logger.info("application_stopped")
            _clear_lifespan_state(app)


def _clear_lifespan_state(app: FastAPI) -> None:
    """Drop app-state references during shutdown so closed resources can be reclaimed."""
    for name in (
        "configured_settings",
        "settings",
        "engine",
        "session_factory",
        "arq_pool",
        "qdrant",
        "redis",
        "rate_limiter",
        "embedder",
        "reranker",
        "query_condensor",
        "llm_client",
        "repo_registry",
        "git_loader",
        "collection_name",
        "dense_searcher",
        "hybrid_searcher",
        "retrieval_pipeline",
        "context_builder",
        "answer_prompt",
        "guardrail",
        "answer_cache",
        "query_logger",
        "metrics",
        "rag_service",
    ):
        if hasattr(app.state, name):
            delattr(app.state, name)


def create_app(settings: Settings | None = None) -> ASGIApp:
    """Build the FastAPI application with configured CORS and C10 protections."""
    configured_settings = settings or get_settings()
    api = FastAPI(
        title="Codebase RAG Engine",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    api.state.configured_settings = configured_settings
    api.add_middleware(
        RequestLimitsMiddleware,
        max_body_bytes=configured_settings.MAX_REQUEST_BODY_BYTES,
        max_query_string_bytes=configured_settings.MAX_QUERY_STRING_BYTES,
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=configured_settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["content-type", "x-api-key", "x-request-id"],
        max_age=600,
    )
    register_exception_handlers(api)
    api.include_router(health_router)
    api.include_router(query_router)
    api.include_router(repos_router)
    api.include_router(evaluations_router)
    api.include_router(metrics_router)
    return RequestIdMiddleware(api)


class LazyASGIApplication:
    """Defer required environment loading until the ASGI server starts serving."""

    def __init__(self, factory: Callable[[], ASGIApp]) -> None:
        self.factory = factory
        self._application: ASGIApp | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self._application is None:
            self._application = self.factory()
        await self._application(scope, receive, send)


app: ASGIApp = LazyASGIApplication(lambda: create_app(get_settings()))
