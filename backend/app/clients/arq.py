"""ARQ Redis-pool factory for API-side job enqueueing."""

from arq.connections import ArqRedis, RedisSettings, create_pool

from app.core.config import Settings


async def create_arq_pool(settings: Settings) -> ArqRedis:
    """Create a lifecycle-owned ARQ Redis pool on the configured DB-0 URL."""
    redis_settings = RedisSettings.from_dsn(settings.REDIS_URL.get_secret_value())
    return await create_pool(
        redis_settings,
        default_queue_name=settings.ARQ_QUEUE_NAME,
    )
