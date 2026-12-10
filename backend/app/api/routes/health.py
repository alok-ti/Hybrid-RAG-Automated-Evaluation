"""Health endpoints: liveness and per-dependency readiness.

``GET /health/live`` never checks dependencies. ``GET /health`` checks
Qdrant, Redis and Postgres in parallel, each with a 2 second timeout, and
returns 200 only when all three are ok (otherwise 503). The Redis check
also verifies the RediSearch module is loaded, so a plain Redis instance is
reported as not ok with a clear message.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.deps import (
    QdrantHealthClient,
    get_qdrant_client,
    get_redis_client,
    get_session_factory,
)
from app.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["health"])

CHECK_TIMEOUT_SECONDS = 2.0


class CheckResult(BaseModel):
    """Result of a single dependency check."""

    ok: bool
    latency_ms: float
    error: str | None = None


class HealthResponse(BaseModel):
    """Aggregated health report for all dependencies."""

    status: str
    checks: dict[str, CheckResult]


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


def _failure(start: float, message: str) -> CheckResult:
    return CheckResult(ok=False, latency_ms=_elapsed_ms(start), error=message)


def _redis_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").lower()
    return str(value).lower()


def _module_names(modules: Any) -> set[str]:
    """Extract module names from a Redis ``MODULE LIST`` reply."""
    names: set[str] = set()
    if not isinstance(modules, list | tuple):
        return names
    for entry in modules:
        if isinstance(entry, dict):
            module_name = entry.get("name")
            if module_name is not None:
                names.add(_redis_text(module_name))
        elif isinstance(entry, list | tuple):
            for index, item in enumerate(entry[:-1]):
                if _redis_text(item) == "name":
                    names.add(_redis_text(entry[index + 1]))
                    break
    return names


async def check_qdrant(client: QdrantHealthClient) -> CheckResult:
    """Check Qdrant by listing collections."""
    start = time.perf_counter()
    try:
        await client.get_collections()
    except Exception as exc:
        error_type = type(exc).__name__
        logger.warning("dependency_check_failed", dependency="qdrant", error_type=error_type)
        return _failure(start, f"qdrant unavailable ({error_type})")
    return CheckResult(ok=True, latency_ms=_elapsed_ms(start))


async def check_redis(client: Redis) -> CheckResult:
    """Check Redis connectivity and that the RediSearch module is loaded."""
    start = time.perf_counter()
    try:
        execute_command = cast(Callable[[str], Awaitable[Any]], client.execute_command)
        modules = await execute_command("MODULE LIST")
    except Exception as exc:
        error_type = type(exc).__name__
        logger.warning("dependency_check_failed", dependency="redis", error_type=error_type)
        return _failure(start, f"redis unavailable ({error_type})")
    if "search" not in _module_names(modules):
        message = (
            "RediSearch module not loaded: plain Redis detected "
            "(expected redis/redis-stack-server)"
        )
        logger.warning("dependency_check_failed", dependency="redis", error_type="module_missing")
        return _failure(start, message)
    return CheckResult(ok=True, latency_ms=_elapsed_ms(start))


async def check_postgres(factory: async_sessionmaker[AsyncSession]) -> CheckResult:
    """Check Postgres by running ``SELECT 1``."""
    start = time.perf_counter()
    try:
        async with factory() as session:
            await session.execute(text("SELECT 1"))
    except Exception as exc:
        error_type = type(exc).__name__
        logger.warning("dependency_check_failed", dependency="postgres", error_type=error_type)
        return _failure(start, f"postgres unavailable ({error_type})")
    return CheckResult(ok=True, latency_ms=_elapsed_ms(start))


async def _with_timeout(name: str, check: Awaitable[CheckResult]) -> CheckResult:
    """Run a dependency check with a hard timeout."""
    start = time.perf_counter()
    try:
        return await asyncio.wait_for(check, timeout=CHECK_TIMEOUT_SECONDS)
    except TimeoutError:
        logger.warning("dependency_check_timeout", dependency=name)
        return _failure(start, f"{name} check timed out after {CHECK_TIMEOUT_SECONDS}s")


@router.get("/health/live")
async def health_live() -> dict[str, str]:
    """Liveness probe: the process is up. No dependency checks."""
    return {"status": "ok"}


@router.get("/health", response_model=HealthResponse)
async def health(
    qdrant: Annotated[QdrantHealthClient, Depends(get_qdrant_client)],
    redis: Annotated[Redis, Depends(get_redis_client)],
    session_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory)],
) -> JSONResponse:
    """Readiness probe: 200 only when Qdrant, Redis and Postgres are all ok."""
    qdrant_result, redis_result, postgres_result = await asyncio.gather(
        _with_timeout("qdrant", check_qdrant(qdrant)),
        _with_timeout("redis", check_redis(redis)),
        _with_timeout("postgres", check_postgres(session_factory)),
    )
    checks = {
        "qdrant": qdrant_result,
        "redis": redis_result,
        "postgres": postgres_result,
    }
    all_ok = all(result.ok for result in checks.values())
    report = HealthResponse(status="ok" if all_ok else "degraded", checks=checks)
    return JSONResponse(status_code=200 if all_ok else 503, content=report.model_dump())
