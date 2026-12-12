"""Unit tests for consistent C10 API error responses."""

from typing import TypedDict

from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import Response
from starlette.types import ASGIApp

from app.core.errors import register_exception_handlers
from app.core.logging import RequestIdMiddleware


class ErrorDetail(TypedDict):
    """Expected error object returned under the C10 schema."""

    code: str
    message: str
    request_id: str


def create_error_client() -> TestClient:
    api = FastAPI()
    register_exception_handlers(api)

    @api.get("/items/{item_id}")
    async def get_item(item_id: int) -> dict[str, int]:
        return {"item_id": item_id}

    @api.get("/explode")
    async def explode() -> None:
        raise RuntimeError("private exception details must not reach the client")

    wrapped_app: ASGIApp = RequestIdMiddleware(api)
    return TestClient(wrapped_app, raise_server_exceptions=False)


def assert_c10_error(response: Response, expected_status: int) -> ErrorDetail:
    payload = response.json()
    assert response.status_code == expected_status
    assert set(payload) == {"error"}
    assert set(payload["error"]) == {"code", "message", "request_id"}
    assert response.headers["X-Request-ID"] == payload["error"]["request_id"]
    return payload["error"]


def test_unknown_route_returns_c10_schema_and_request_id() -> None:
    response = create_error_client().get("/not-a-route", headers={"X-Request-ID": "req-notfound-1"})

    error = assert_c10_error(response, 404)
    assert error["code"] == "not_found"
    assert error["request_id"] == "req-notfound-1"


def test_validation_error_returns_c10_schema_and_request_id() -> None:
    response = create_error_client().get(
        "/items/not-an-integer", headers={"X-Request-ID": "req-validation-1"}
    )

    error = assert_c10_error(response, 422)
    assert error["code"] == "validation_error"
    assert error["request_id"] == "req-validation-1"


def test_unhandled_error_is_generic_and_returns_request_id() -> None:
    response = create_error_client().get("/explode", headers={"X-Request-ID": "req-explode-1"})

    error = assert_c10_error(response, 500)
    assert error["code"] == "internal_error"
    assert error["message"] == "Internal server error"
    assert error["request_id"] == "req-explode-1"
    assert "private exception details" not in str(response.json())


def test_unsafe_incoming_request_id_is_replaced() -> None:
    response = create_error_client().get("/not-a-route", headers={"X-Request-ID": "bad id\n"})

    error = assert_c10_error(response, 404)
    assert error["request_id"] != "bad id\n"
    assert len(error["request_id"]) == 36
