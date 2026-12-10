"""Structured JSON logging and request-id middleware.

Every log line emitted inside a request carries the ``request_id`` bound by
:class:`RequestIdMiddleware` via structlog contextvars. The middleware
accepts an incoming ``X-Request-ID`` header only when it matches a safe
pattern, otherwise it generates a UUID4. The id is always returned in the
``X-Request-ID`` response header.
"""

import logging
import re
import sys
from contextvars import ContextVar
from typing import TextIO, cast
from uuid import uuid4

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
REQUEST_ID_HEADER = "x-request-id"

_request_id: ContextVar[str] = ContextVar("request_id", default="-")


def configure_logging(level: str, *, stream: TextIO | None = None) -> None:
    """Configure structlog for JSON output on the selected stream."""
    logging.basicConfig(
        level=level,
        format="%(message)s",
        stream=stream if stream is not None else sys.stdout,
        force=True,
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a structlog bound logger for the given module name."""
    return cast(structlog.stdlib.BoundLogger, structlog.get_logger(name))


def get_request_id() -> str:
    """Return the request id bound to the current context (``-`` if none)."""
    return _request_id.get()


class RequestIdMiddleware:
    """Pure ASGI middleware that assigns and propagates a safe request id.

    Wrap this middleware around the FastAPI application, rather than adding it
    as an inner Starlette middleware. This keeps the context bound while the
    framework's outer exception handler logs and builds its response.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        raw = headers.get(REQUEST_ID_HEADER.encode("ascii"), b"").decode(
            "latin-1", errors="replace"
        )
        request_id = raw if REQUEST_ID_PATTERN.fullmatch(raw) else str(uuid4())
        scope["request_id"] = request_id
        token = _request_id.set(request_id)
        context_tokens = structlog.contextvars.bind_contextvars(request_id=request_id)

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                response_headers = message.setdefault("headers", [])
                response_headers[:] = [
                    (name, value)
                    for name, value in response_headers
                    if name.lower() != REQUEST_ID_HEADER.encode("ascii")
                ]
                response_headers.append(
                    (REQUEST_ID_HEADER.encode("ascii"), request_id.encode("ascii"))
                )
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            structlog.contextvars.reset_contextvars(**context_tokens)
            _request_id.reset(token)
