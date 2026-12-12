"""Pre-parse HTTP request byte limits with C10 error responses."""

from __future__ import annotations

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.logging import get_request_id


class RequestLimitsMiddleware:
    """Bound raw body and URL query bytes before framework parsing or validation."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_body_bytes: int,
        max_query_string_bytes: int,
    ) -> None:
        if max_body_bytes < 1 or max_query_string_bytes < 1:
            raise ValueError("request byte limits must be positive")
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.max_query_string_bytes = max_query_string_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        if len(scope.get("query_string", b"")) > self.max_query_string_bytes:
            await _reject(
                scope,
                receive,
                send,
                status_code=414,
                code="query_string_too_large",
                message="Request query string exceeds the configured limit",
            )
            return

        content_lengths = [
            value for name, value in scope.get("headers", []) if name.lower() == b"content-length"
        ]
        if len(content_lengths) > 1:
            await _reject(
                scope,
                receive,
                send,
                status_code=400,
                code="invalid_content_length",
                message="Request Content-Length is invalid",
            )
            return
        if content_lengths:
            try:
                declared_length = int(content_lengths[0].decode("ascii"))
            except (UnicodeDecodeError, ValueError):
                await _reject(
                    scope,
                    receive,
                    send,
                    status_code=400,
                    code="invalid_content_length",
                    message="Request Content-Length is invalid",
                )
                return
            if declared_length < 0:
                await _reject(
                    scope,
                    receive,
                    send,
                    status_code=400,
                    code="invalid_content_length",
                    message="Request Content-Length is invalid",
                )
                return
            if declared_length > self.max_body_bytes:
                await _reject(
                    scope,
                    receive,
                    send,
                    status_code=413,
                    code="request_too_large",
                    message="Request body exceeds the configured limit",
                )
                return

        body = bytearray()
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            body.extend(message.get("body", b""))
            if len(body) > self.max_body_bytes:
                await _reject(
                    scope,
                    receive,
                    send,
                    status_code=413,
                    code="request_too_large",
                    message="Request body exceeds the configured limit",
                )
                return
            more_body = bool(message.get("more_body", False))

        buffered_body = bytes(body)
        delivered = False

        async def replay_receive() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": buffered_body, "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}

        await self.app(scope, replay_receive, send)


async def _reject(
    scope: Scope,
    receive: Receive,
    send: Send,
    *,
    status_code: int,
    code: str,
    message: str,
) -> None:
    """Write a fixed C10 response without echoing request data."""
    request_id = get_request_id()
    response = JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
    )
    await response(scope, receive, send)
