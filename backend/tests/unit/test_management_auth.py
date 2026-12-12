"""Authentication coverage for all protected API route groups."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.evaluations import router as evaluations_router
from app.api.routes.health import router as health_router
from app.api.routes.metrics import router as metrics_router
from app.api.routes.query import router as query_router
from app.api.routes.repos import router as repos_router
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import RequestIdMiddleware

BASE_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
    "REDIS_URL": "redis://localhost:6379/0",
    "QDRANT_URL": "http://localhost:6333",
}
REPO_ID = "2ca56b8a-ff38-5033-a6d8-03ecfe5c4576"


def test_api_key_guards_query_management_and_metrics_but_not_health_live() -> None:
    settings = Settings(_env_file=None, **BASE_SETTINGS, API_KEYS="phase6-test-key")
    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    api.include_router(health_router)
    api.include_router(evaluations_router)
    api.include_router(query_router)
    api.include_router(repos_router)
    api.include_router(metrics_router)
    api.dependency_overrides[get_settings] = lambda: settings
    register_exception_handlers(api)
    client = TestClient(RequestIdMiddleware(api))

    responses = [
        client.post("/evals", json={"repo_id": REPO_ID}),
        client.get(f"/evals/{REPO_ID}"),
        client.post(
            "/query",
            json={"repo_id": REPO_ID, "query": "Find the login handler"},
        ),
        client.post("/repos/ingest", json={"url": "https://github.com/example/project"}),
        client.post(f"/repos/{REPO_ID}/sync", json={"force_full": False}),
        client.get("/repos"),
        client.get(f"/repos/{REPO_ID}"),
        client.get(f"/repos/{REPO_ID}/chunks/19eeab39-4ebf-56e9-bfa0-4c50d8fd26be"),
        client.delete(f"/repos/{REPO_ID}"),
        client.get("/jobs/2ca56b8a-ff38-5033-a6d8-03ecfe5c4576"),
        client.get("/metrics"),
        client.post(
            "/feedback",
            json={"query_id": REPO_ID, "helpful": True},
        ),
    ]
    liveness = client.get("/health/live")

    assert all(response.status_code == 401 for response in responses)
    assert all(response.json()["error"]["code"] == "unauthorized" for response in responses)
    assert all(
        set(response.json()["error"]) == {"code", "message", "request_id"} for response in responses
    )
    assert liveness.status_code == 200
    assert liveness.json() == {"status": "ok"}
