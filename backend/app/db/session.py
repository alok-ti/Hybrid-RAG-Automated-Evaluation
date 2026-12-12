"""Async SQLAlchemy engine plus request/worker session factories."""

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings


def create_engine(settings: Settings) -> AsyncEngine:
    """Create the async SQLAlchemy engine from settings."""
    return create_async_engine(settings.DATABASE_URL.get_secret_value(), pool_pre_ping=True)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session factory with explicit transaction ownership."""
    return async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


def create_request_session_factory(
    engine: AsyncEngine,
) -> async_sessionmaker[AsyncSession]:
    """Create the session factory shared by request-scoped dependencies."""
    return create_session_factory(engine)


def create_worker_session_factory(
    engine: AsyncEngine,
) -> async_sessionmaker[AsyncSession]:
    """Create the session factory used by ARQ tasks and recovery jobs."""
    return create_session_factory(engine)
