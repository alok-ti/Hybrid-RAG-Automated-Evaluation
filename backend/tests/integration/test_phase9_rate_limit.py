"""Real Redis verification for Phase 9's atomic fixed-window limiter."""

from __future__ import annotations

import os
from uuid import uuid4

import pytest
from redis.asyncio import Redis

from app.core.config import get_settings
from app.core.errors import RateLimitExceededError
from app.core.rate_limit import RedisRateLimiter, _identity_digest

pytestmark = pytest.mark.skipif(
    os.environ.get("PHASE6_INTEGRATION") != "1",
    reason="run with PHASE6_INTEGRATION=1 and real Redis Stack",
)


@pytest.mark.asyncio
async def test_redis_rate_limit_keys_are_namespaced_expiring_and_dual_identity() -> None:
    settings = get_settings()
    redis: Redis = Redis.from_url(settings.REDIS_URL.get_secret_value(), decode_responses=True)
    identity = f"phase9-integration-{uuid4()}"
    peer_ip = "203.0.113.201"
    window_seconds = 60
    fixed_now = 1_800_000_017.0
    window_id = int(fixed_now // window_seconds)
    key_digest = _identity_digest("api-key", identity)
    ip_digest = _identity_digest("ip", peer_ip)
    keys = [
        f"rl:query:key:{key_digest}:{window_id}",
        f"rl:query:ip:{ip_digest}:{window_id}",
    ]
    limiter = RedisRateLimiter(redis, clock=lambda: fixed_now)
    try:
        await limiter.consume(
            action="query",
            api_key=identity,
            client_ip=peer_ip,
            limit=1,
            window_seconds=window_seconds,
        )
        with pytest.raises(RateLimitExceededError):
            await limiter.consume(
                action="query",
                api_key=identity,
                client_ip=peer_ip,
                limit=1,
                window_seconds=window_seconds,
            )
        assert await redis.mget(keys) == ["2", "2"]
        ttls = await redis.pttl(keys[0]), await redis.pttl(keys[1])
        assert all(0 < ttl <= window_seconds * 1000 + 1000 for ttl in ttls)
    finally:
        await redis.delete(*keys)
        await redis.aclose()
    assert identity not in " ".join(keys)
    assert peer_ip not in " ".join(keys)
