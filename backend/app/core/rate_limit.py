"""Redis-backed fixed-window limits keyed by API key and observed peer IP.

The backend deliberately does not trust ``X-Forwarded-For``. Behind a proxy,
``request.client.host`` is the proxy's peer address; API-key counters still
separate authenticated callers, while unauthenticated callers share that
proxy-IP bucket. Deployments that need end-user IP attribution must add an
explicitly trusted proxy chain rather than accepting a client-supplied header.
"""

from __future__ import annotations

import hashlib
import ipaddress
import math
import time
from collections.abc import Awaitable, Callable
from typing import Protocol, cast

from fastapi import Request

from app.core.config import Settings
from app.core.errors import RateLimitBackendUnavailableError, RateLimitExceededError
from app.core.logging import get_logger, get_request_id
from app.observability.metrics import MetricRegistry, RateLimitAction

logger = get_logger(__name__)
_ALLOWED_ACTIONS = frozenset({"query", "ingest", "evaluation"})
_INCREMENT_TWO_COUNTERS = """
local window_ms = tonumber(ARGV[1])
local first = redis.call('INCR', KEYS[1])
if first == 1 then redis.call('PEXPIRE', KEYS[1], window_ms) end
local second = redis.call('INCR', KEYS[2])
if second == 1 then redis.call('PEXPIRE', KEYS[2], window_ms) end
return {first, second}
"""


class RedisEvalClient(Protocol):
    """Minimal Redis API surface used by the atomic rate-limit script."""

    def eval(
        self,
        script: str,
        numkeys: int,
        *keys_and_args: str,
    ) -> Awaitable[object]:
        """Return the async Redis EVAL response."""
        ...


class RedisRateLimiter:
    """Apply one fixed-window quota to both API-key and observed-IP identities."""

    def __init__(
        self,
        redis: RedisEvalClient,
        metrics: MetricRegistry | None = None,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.redis = redis
        self.metrics = metrics
        self.clock = clock

    async def consume(
        self,
        *,
        action: str,
        api_key: str | None,
        client_ip: str | None,
        limit: int,
        window_seconds: int,
    ) -> None:
        """Atomically consume both quotas or raise a C10-compatible 429 error."""
        if action not in _ALLOWED_ACTIONS:
            raise ValueError("rate-limit action is not recognized")
        if limit < 1 or window_seconds < 1:
            raise ValueError("rate-limit limits must be positive")

        now = self.clock()
        window_id = math.floor(now / window_seconds)
        window_ends_at = (window_id + 1) * window_seconds
        retry_after = max(1, math.ceil(window_ends_at - now))
        ttl_ms = str(max(1, math.ceil((window_ends_at - now + 1.0) * 1000.0)))
        api_identity = api_key.strip() if api_key and api_key.strip() else "anonymous"
        peer_identity = _canonical_peer_ip(client_ip)
        api_digest = _identity_digest("api-key", api_identity)
        peer_digest = _identity_digest("ip", peer_identity)
        prefix = f"rl:{action}"
        api_counter = f"{prefix}:key:{api_digest}:{window_id}"
        peer_counter = f"{prefix}:ip:{peer_digest}:{window_id}"

        try:
            counts = await self.redis.eval(
                _INCREMENT_TWO_COUNTERS,
                2,
                api_counter,
                peer_counter,
                ttl_ms,
            )
            key_count, ip_count = _parse_counts(counts)
        except Exception as exc:
            if self.metrics is not None:
                self.metrics.record_rate_limit_decision(
                    action=cast(RateLimitAction, action),
                    result="backend_error",
                )
            logger.error(
                "rate_limit_backend_unavailable",
                request_id=get_request_id(),
                action=action,
                stage="rate_limit",
                error_type=type(exc).__name__,
            )
            raise RateLimitBackendUnavailableError() from exc

        if key_count > limit or ip_count > limit:
            if self.metrics is not None:
                self.metrics.record_rate_limit_decision(
                    action=cast(RateLimitAction, action),
                    result="limited",
                )
            raise RateLimitExceededError(retry_after=retry_after)
        if self.metrics is not None:
            self.metrics.record_rate_limit_decision(
                action=cast(RateLimitAction, action),
                result="allowed",
            )


def _canonical_peer_ip(value: str | None) -> str:
    """Normalize the socket peer address without consulting forwarding headers."""
    if value is None:
        return "unknown"
    try:
        return ipaddress.ip_address(value).compressed
    except ValueError:
        return "unknown"


def _identity_digest(kind: str, identity: str) -> str:
    """Hash credentials and addresses before placing identities in Redis keys."""
    return hashlib.sha256(f"codebase-rag:{kind}:{identity}".encode()).hexdigest()


def _parse_counts(result: object) -> tuple[int, int]:
    """Validate the Lua return shape across redis-py decoded/raw configurations."""
    if not isinstance(result, list | tuple) or len(result) != 2:
        raise TypeError("rate-limit script returned an invalid counter response")
    return _parse_count(result[0]), _parse_count(result[1])


def _parse_count(value: object) -> int:
    if isinstance(value, bool):
        raise TypeError("rate-limit script returned a boolean counter")
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="strict")
    if isinstance(value, str):
        value = int(value)
    if not isinstance(value, int) or value < 0:
        raise TypeError("rate-limit script returned a non-integer counter")
    return value


async def enforce_query_rate_limit(request: Request) -> None:
    """Limit POST /query by API-key and observed peer-IP identity."""
    await _enforce(request, "query", "RATE_LIMIT_QUERY_REQUESTS")


async def enforce_ingestion_rate_limit(request: Request) -> None:
    """Limit repository ingest and sync enqueue operations."""
    await _enforce(request, "ingest", "RATE_LIMIT_INGEST_REQUESTS")


async def enforce_evaluation_rate_limit(request: Request) -> None:
    """Limit evaluation-run enqueue operations (POST /evals in this API)."""
    await _enforce(request, "evaluation", "RATE_LIMIT_EVAL_REQUESTS")


async def _enforce(request: Request, action: str, limit_field: str) -> None:
    settings = cast(Settings, request.app.state.settings)
    limiter = cast(RedisRateLimiter, request.app.state.rate_limiter)
    client_ip = request.client.host if request.client is not None else None
    await limiter.consume(
        action=action,
        api_key=request.headers.get("x-api-key"),
        client_ip=client_ip,
        limit=cast(int, getattr(settings, limit_field)),
        window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
    )
