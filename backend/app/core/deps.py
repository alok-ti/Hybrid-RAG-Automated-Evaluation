"""FastAPI dependencies exposing lifespan-created clients.

Clients are created once in the application lifespan and stored on
``app.state``; these dependencies read them from there. No module-level
global connections exist anywhere in the codebase.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated, Protocol

from fastapi import Depends, Request
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


class QdrantHealthClient(Protocol):
    """The async Qdrant API surface required by the health route."""

    async def get_collections(self) -> object:
        """Return a collection listing when Qdrant is reachable."""
        raise NotImplementedError


def get_qdrant_client(request: Request) -> QdrantHealthClient:
    """Return the shared async Qdrant client from application state."""
    client: QdrantHealthClient = request.app.state.qdrant
    return client


def get_redis_client(request: Request) -> Redis:
    """Return the shared async Redis client from application state."""
    client: Redis = request.app.state.redis
    return client


def get_session_factory(request: Request) -> async_sessionmaker[AsyncSession]:
    """Return the shared async session factory from application state."""
    factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    return factory


async def get_db_session(
    factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory)],
) -> AsyncIterator[AsyncSession]:
    """Yield a request-scoped async database session."""
    async with factory() as session:
        yield session
