"""Unit tests for dependency readiness checks with faked services."""

from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.health import router as health_router
from app.core.deps import get_qdrant_client, get_redis_client, get_session_factory
from app.core.errors import register_exception_handlers
from app.core.logging import RequestIdMiddleware


class FakeQdrant:
    """Fake Qdrant client that can be toggled to fail."""

    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    async def get_collections(self) -> object:
        if self.should_fail:
            raise ConnectionError("sensitive endpoint details are not exposed")
        return {"collections": []}


class FakeRedis:
    """Fake Redis client returning a chosen MODULE LIST response."""

    def __init__(self, modules: object) -> None:
        self.modules = modules

    async def execute_command(self, *args: str) -> object:
        assert args == ("MODULE LIST",)
        return self.modules


class FakeSession:
    """Async context-manager session for the Postgres health check."""

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, statement: Any) -> int:
        assert str(statement) == "SELECT 1"
        return 1


class FakeSessionFactory:
    """Callable producing fake async database sessions."""

    def __call__(self) -> FakeSession:
        return FakeSession()


def create_health_client(
    *, qdrant: FakeQdrant | None = None, redis: FakeRedis | None = None
) -> TestClient:
    app = FastAPI()
    app.include_router(health_router)
    register_exception_handlers(app)

    def provide_qdrant() -> FakeQdrant:
        return qdrant if qdrant is not None else FakeQdrant()

    def provide_redis() -> FakeRedis:
        if redis is not None:
            return redis
        return FakeRedis([[b"name", b"search", b"ver", b"20600"]])

    app.dependency_overrides[get_qdrant_client] = provide_qdrant
    app.dependency_overrides[get_redis_client] = provide_redis
    app.dependency_overrides[get_session_factory] = FakeSessionFactory
    return TestClient(RequestIdMiddleware(app))


def test_all_dependencies_ok_returns_200_and_three_checks() -> None:
    client = create_health_client()

    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert set(payload["checks"]) == {"qdrant", "redis", "postgres"}
    assert all(check["ok"] for check in payload["checks"].values())
    assert all(check["latency_ms"] >= 0 for check in payload["checks"].values())


def test_failing_qdrant_returns_503_and_names_dependency() -> None:
    client = create_health_client(qdrant=FakeQdrant(should_fail=True))

    response = client.get("/health")

    assert response.status_code == 503
    payload = response.json()
    assert payload["checks"]["qdrant"]["ok"] is False
    assert "qdrant" in payload["checks"]["qdrant"]["error"]
    assert "sensitive endpoint details" not in payload["checks"]["qdrant"]["error"]
    assert payload["checks"]["redis"]["ok"] is True
    assert payload["checks"]["postgres"]["ok"] is True


def test_redis_without_redisearch_returns_503_with_clear_error() -> None:
    client = create_health_client(redis=FakeRedis([]))

    response = client.get("/health")

    assert response.status_code == 503
    check = response.json()["checks"]["redis"]
    assert check["ok"] is False
    assert "RediSearch module not loaded" in check["error"]
    assert "plain Redis detected" in check["error"]


def test_redisearch_module_list_dict_response_is_recognized() -> None:
    client = create_health_client(redis=FakeRedis([{"name": "search", "ver": 20600}]))

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["checks"]["redis"]["ok"] is True


def test_liveness_does_not_require_dependency_overrides() -> None:
    app = FastAPI()
    app.include_router(health_router)
    client = TestClient(RequestIdMiddleware(app))

    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
