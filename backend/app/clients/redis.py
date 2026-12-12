"""Redis async client factory.

The URL must point at database 0: RediSearch indexes only work on db 0.
Concerns are separated by key prefix (``cache:``, ``arq:``, ``lock:``,
``rl:``), never by database number.
"""

from typing import cast

from redis.asyncio import Redis

from app.core.config import Settings


def create_redis_client(settings: Settings) -> Redis:
    """Create an async Redis client from settings (database 0 only)."""
    client = Redis.from_url(settings.REDIS_URL.get_secret_value(), decode_responses=True)
    return cast(Redis, client)
