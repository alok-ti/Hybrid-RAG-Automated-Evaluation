"""Grounded-answer POST endpoint streamed as contract C9 server-sent events."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import cast

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.core.config import Settings
from app.core.errors import BadRequestError, ConflictError, NotFoundError
from app.core.logging import get_logger, get_request_id
from app.core.rate_limit import enforce_query_rate_limit
from app.core.security import require_api_key
from app.db.registry import RepoRecord, RepoRegistry
from app.generation.service import QueryEvent, RAGService
from app.schemas.query import QueryRequest

logger = get_logger(__name__)
router = APIRouter(tags=["query"], dependencies=[Depends(require_api_key)])
HEARTBEAT_SECONDS = 15.0
_HEARTBEAT = b": heartbeat\n\n"


@router.post(
    "/query",
    response_class=StreamingResponse,
    dependencies=[Depends(enforce_query_rate_limit)],
)
async def query(payload: QueryRequest, request: Request) -> StreamingResponse:
    """Validate repository state before beginning the C9 SSE response."""
    registry = cast(RepoRegistry, request.app.state.repo_registry)
    service = cast(RAGService, request.app.state.rag_service)
    settings = cast(Settings, request.app.state.settings)

    if payload.top_k is not None and payload.top_k > settings.RETRIEVE_K:
        raise BadRequestError("top_k must not exceed RETRIEVE_K")

    repository = await registry.get(payload.repo_id)
    if repository is None:
        raise NotFoundError("Repository is not registered")
    if repository.last_indexed_sha is None:
        raise ConflictError("Repository has not been indexed")

    return StreamingResponse(
        _sse_body(service, payload, repository),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def _sse_body(
    service: RAGService,
    payload: QueryRequest,
    repository: RepoRecord,
) -> AsyncIterator[bytes]:
    """Serialize domain events and heartbeat without cancelling a live ``anext``."""
    event_iterator = service.answer(payload, repo_record=repository)
    next_event: asyncio.Task[QueryEvent] | None = None
    try:
        next_event = asyncio.create_task(anext(event_iterator))
        while True:
            completed, _pending = await asyncio.wait(
                {next_event},
                timeout=HEARTBEAT_SECONDS,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not completed:
                yield _HEARTBEAT
                continue
            try:
                event = next_event.result()
            except StopAsyncIteration:
                next_event = None
                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception(
                    "query_event_generation_failed",
                    request_id=get_request_id(),
                    repo_id=payload.repo_id,
                    error_type=type(exc).__name__,
                )
                yield _encode_event(
                    "error",
                    {"code": "internal_error", "message": "Answer generation failed"},
                )
                next_event = None
                break

            try:
                encoded = _encode_event(event.name, event.data)
            except (TypeError, ValueError) as exc:
                logger.exception(
                    "query_event_serialization_failed",
                    request_id=get_request_id(),
                    repo_id=payload.repo_id,
                    sse_event=event.name,
                    error_type=type(exc).__name__,
                )
                yield _encode_event(
                    "error",
                    {"code": "internal_error", "message": "Answer generation failed"},
                )
                next_event = None
                break

            yield encoded
            next_event = asyncio.create_task(anext(event_iterator))
    finally:
        if next_event is not None and not next_event.done():
            next_event.cancel()
            try:
                await next_event
            except asyncio.CancelledError:
                current_task = asyncio.current_task()
                if current_task is not None and current_task.cancelling():
                    raise
            except StopAsyncIteration:
                pass
        await event_iterator.aclose()


def _encode_event(name: str, data: object) -> bytes:
    """Encode one event as compact UTF-8 SSE with JSON data and no NaN values."""
    serialized = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return f"event: {name}\ndata: {serialized}\n\n".encode()
