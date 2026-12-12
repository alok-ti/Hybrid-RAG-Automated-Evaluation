"""Authenticated Prometheus text endpoint for process-local counters."""

from __future__ import annotations

from typing import cast

from arq.connections import ArqRedis
from fastapi import APIRouter, Depends, Request
from fastapi.responses import PlainTextResponse

from app.core.config import Settings
from app.core.logging import get_logger
from app.core.security import require_api_key
from app.observability.metrics import MetricRegistry

logger = get_logger(__name__)

router = APIRouter(tags=["metrics"], dependencies=[Depends(require_api_key)])


@router.get("/metrics", response_class=PlainTextResponse)
async def metrics(request: Request) -> PlainTextResponse:
    """Expose sanitized counters, including swallowed query-log persistence errors."""
    registry = cast(MetricRegistry, request.app.state.metrics)
    settings = cast(Settings, request.app.state.settings)
    arq_pool = cast(ArqRedis, request.app.state.arq_pool)
    try:
        queue_depth = await arq_pool.zcard(settings.ARQ_QUEUE_NAME)
        registry.set_arq_queue_depth(queue_depth)
    except Exception as exc:
        logger.error("metrics_queue_depth_scrape_failed", error_type=type(exc).__name__)
        registry.increment_queue_depth_scrape_failure()
    return PlainTextResponse(
        registry.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
