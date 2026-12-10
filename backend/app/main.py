"""FastAPI application factory and lifespan wiring.

Clients (Postgres engine, Redis, Qdrant) are created once in the lifespan
and stored on ``app.state``; they are closed on shutdown. No module-level
global connections exist.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.types import ASGIApp

from app.api.routes.health import router as health_router
from app.clients.qdrant import create_qdrant_client
from app.clients.redis import create_redis_client
from app.core.config import get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import RequestIdMiddleware, configure_logging, get_logger
from app.db.session import create_engine, create_session_factory

if TYPE_CHECKING:
    from qdrant_client import AsyncQdrantClient

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create shared clients on startup and close them on shutdown."""
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)

    async with AsyncExitStack() as stack:
        engine = create_engine(settings)
        stack.push_async_callback(engine.dispose)

        qdrant_client: AsyncQdrantClient = create_qdrant_client(settings)
        stack.push_async_callback(qdrant_client.close)

        redis_client = create_redis_client(settings)
        stack.push_async_callback(redis_client.aclose)

        app.state.settings = settings
        app.state.engine = engine
        app.state.session_factory = create_session_factory(engine)
        app.state.qdrant = qdrant_client
        app.state.redis = redis_client

        logger.info("application_started", app_env=settings.APP_ENV)
        yield
        logger.info("application_stopped")


def create_app() -> ASGIApp:
    """Build the FastAPI application with CORS, C10 errors and request IDs."""
    api = FastAPI(title="Codebase RAG Engine", version="0.1.0", lifespan=lifespan)
    configured_origins = os.environ.get("CORS_ORIGINS", "http://localhost:3000")
    origins = [origin.strip() for origin in configured_origins.split(",") if origin.strip()]
    api.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_exception_handlers(api)
    api.include_router(health_router)
    return RequestIdMiddleware(api)


app = create_app()
