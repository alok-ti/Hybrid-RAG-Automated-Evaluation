"""Unit tests for JSON request logging and request-id propagation."""

import json

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pytest import CaptureFixture
from starlette.types import ASGIApp

from app.core.logging import RequestIdMiddleware, configure_logging, get_logger


def test_request_log_line_contains_safe_request_id(capsys: CaptureFixture[str]) -> None:
    configure_logging("INFO")
    api = FastAPI()
    logger = get_logger("test.request")

    @api.get("/log")
    async def log_inside_request() -> dict[str, str]:
        logger.info("request_probe")
        return {"status": "ok"}

    app: ASGIApp = RequestIdMiddleware(api)
    response = TestClient(app).get("/log", headers={"X-Request-ID": "log-request-7"})
    captured = capsys.readouterr()
    records = [
        json.loads(line) for line in captured.out.splitlines() if line.lstrip().startswith("{")
    ]

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "log-request-7"
    assert any(
        record.get("event") == "request_probe" and record.get("request_id") == "log-request-7"
        for record in records
    )
