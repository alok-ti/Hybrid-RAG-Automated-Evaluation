"""Phase 9 security limits, CORS policy, and Redis rate-limit regression tests."""

from __future__ import annotations

import httpx
import pytest
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.routes.evaluations import router as evaluations_router
from app.api.routes.query import router as query_router
from app.api.routes.repos import router as repos_router
from app.core.config import Settings, get_settings
from app.core.errors import (
    RateLimitBackendUnavailableError,
    RateLimitExceededError,
    register_exception_handlers,
)
from app.core.logging import RequestIdMiddleware, configure_logging
from app.core.rate_limit import (
    RedisRateLimiter,
    enforce_evaluation_rate_limit,
    enforce_ingestion_rate_limit,
    enforce_query_rate_limit,
)
from app.core.security import require_api_key
from app.main import create_app
from app.observability.metrics import MetricRegistry

BASE_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
    "REDIS_URL": "redis://localhost:6379/0",
    "QDRANT_URL": "http://localhost:6333",
}


class FakeRedis:
    """Minimal atomic counter behavior for the rate-limiter Lua contract."""

    def __init__(self, *, fail: bool = False) -> None:
        self.counts: dict[str, int] = {}
        self.keys: list[str] = []
        self.ttls: list[str] = []
        self.fail = fail

    async def eval(self, script: str, numkeys: int, *keys_and_args: str) -> object:
        if self.fail:
            raise ConnectionError("private redis endpoint")
        assert "INCR" in script
        assert numkeys == 2
        assert len(keys_and_args) == 3
        first_key, second_key, ttl_ms = keys_and_args
        self.keys.extend([first_key, second_key])
        self.ttls.append(ttl_ms)
        self.counts[first_key] = self.counts.get(first_key, 0) + 1
        self.counts[second_key] = self.counts.get(second_key, 0) + 1
        return [self.counts[first_key], self.counts[second_key]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api_keys, client_ips",
    [
        (["same-key", "same-key", "same-key"], ["192.0.2.1", "192.0.2.2", "192.0.2.3"]),
        (["key-one", "key-two", "key-three"], ["198.51.100.4"] * 3),
    ],
)
async def test_rate_limit_applies_both_key_and_peer_ip_quotas_without_raw_identities(
    api_keys: list[str], client_ips: list[str]
) -> None:
    redis = FakeRedis()
    limiter = RedisRateLimiter(redis)
    decisions: list[str] = []
    for api_key, client_ip in zip(api_keys, client_ips, strict=True):
        try:
            await limiter.consume(
                action="query",
                api_key=api_key,
                client_ip=client_ip,
                limit=2,
                window_seconds=60,
            )
        except RateLimitExceededError:
            decisions.append("limited")
        else:
            decisions.append("allowed")

    assert decisions == ["allowed", "allowed", "limited"]
    assert all(key.startswith("rl:query:") for key in redis.keys)
    assert all(api_key not in " ".join(redis.keys) for api_key in api_keys)
    assert all(client_ip not in " ".join(redis.keys) for client_ip in client_ips)
    assert all(int(ttl) > 0 for ttl in redis.ttls)


@pytest.mark.asyncio
async def test_rate_limit_backend_failure_fails_closed_and_records_low_cardinality_metric() -> None:
    metrics = MetricRegistry()
    limiter = RedisRateLimiter(FakeRedis(fail=True), metrics)

    with pytest.raises(RateLimitBackendUnavailableError):
        await limiter.consume(
            action="evaluation",
            api_key="secret-key-for-test",
            client_ip="203.0.113.10",
            limit=2,
            window_seconds=60,
        )

    exposition = metrics.render_prometheus()
    assert (
        'api_rate_limit_decisions_total{action="evaluation",result="backend_error"} 1' in exposition
    )
    assert "secret-key-for-test" not in exposition
    assert "203.0.113.10" not in exposition


def test_rate_limit_error_uses_c10_body_and_retry_after_header() -> None:
    api = FastAPI()
    register_exception_handlers(api)

    @api.get("/limited")
    async def limited() -> None:
        raise RateLimitExceededError(retry_after=19)

    response = TestClient(RequestIdMiddleware(api)).get("/limited")

    assert response.status_code == 429
    assert response.headers["retry-after"] == "19"
    assert response.headers["x-request-id"]
    assert response.json()["error"] == {
        "code": "rate_limited",
        "message": "Request rate limit exceeded",
        "request_id": response.headers["x-request-id"],
    }


def test_rate_limit_dependency_uses_socket_peer_not_forwarded_headers() -> None:
    settings = Settings(_env_file=None, **BASE_SETTINGS)
    observed: list[str | None] = []

    class RecordingLimiter:
        async def consume(
            self,
            *,
            action: str,
            api_key: str | None,
            client_ip: str | None,
            limit: int,
            window_seconds: int,
        ) -> None:
            del action, api_key, limit, window_seconds
            observed.append(client_ip)

    api = FastAPI()
    api.state.settings = settings
    api.state.rate_limiter = RecordingLimiter()

    @api.get("/peer", dependencies=[Depends(enforce_query_rate_limit)])
    async def peer(request: Request) -> dict[str, str]:
        del request
        return {"status": "ok"}

    response = TestClient(api).get(
        "/peer",
        headers={"X-Forwarded-For": "203.0.113.99"},
    )

    assert response.status_code == 200
    assert observed == ["testclient"]


@pytest.mark.asyncio
async def test_configured_cors_is_explicit_and_body_and_query_limits_are_c10() -> None:
    settings = Settings(
        _env_file=None,
        **BASE_SETTINGS,
        CORS_ORIGINS="https://console.example",
        MAX_REQUEST_BODY_BYTES=1024,
        MAX_QUERY_STRING_BYTES=128,
    )
    app = create_app(settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://api.test") as client:
        preflight = await client.options(
            "/health/live",
            headers={
                "Origin": "https://console.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,x-api-key",
            },
        )
        denied_origin = await client.get(
            "/health/live",
            headers={"Origin": "https://attacker.example"},
        )
        oversized_body = await client.post(
            "/health/live",
            content=b"x" * 1025,
            headers={"Origin": "https://console.example"},
        )
        oversized_query = await client.get(
            "/health/live?probe=" + ("x" * 128),
            headers={"Origin": "https://console.example"},
        )

    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == "https://console.example"
    assert "x-api-key" in preflight.headers["access-control-allow-headers"].lower()
    assert "access-control-allow-origin" not in denied_origin.headers
    assert oversized_body.status_code == 413
    assert oversized_body.json()["error"]["code"] == "request_too_large"
    assert oversized_body.headers["x-request-id"]
    assert oversized_body.headers["access-control-allow-origin"] == "https://console.example"
    assert oversized_query.status_code == 414
    assert oversized_query.json()["error"]["code"] == "query_string_too_large"


def test_cors_rejects_wildcards_paths_and_non_http_origins() -> None:
    for origin in ("*", "https://console.example/app", "file://console.example"):
        with pytest.raises(ValidationError, match="CORS_ORIGINS"):
            Settings(_env_file=None, **BASE_SETTINGS, CORS_ORIGINS=origin)


def test_api_key_secrets_are_not_logged_or_returned(capsys: pytest.CaptureFixture[str]) -> None:
    configured_secret = "configured-api-key-secret-6c47"
    supplied_secret = "attacker-supplied-key-secret-2f91"
    settings = Settings(_env_file=None, **BASE_SETTINGS, API_KEYS=configured_secret)
    api = FastAPI()
    api.dependency_overrides[get_settings] = lambda: settings
    register_exception_handlers(api)

    @api.get("/protected", dependencies=[Depends(require_api_key)])
    async def protected() -> dict[str, str]:
        return {"status": "ok"}

    configure_logging("INFO")
    response = TestClient(RequestIdMiddleware(api)).get(
        "/protected",
        headers={"X-API-Key": supplied_secret},
    )
    output = capsys.readouterr().out + response.text

    assert response.status_code == 401
    assert "unauthorized" in output
    assert configured_secret not in output
    assert supplied_secret not in output


def test_rate_limit_dependencies_cover_all_sensitive_enqueue_and_query_routes() -> None:
    def has_dependency(router: APIRouter, path: str, dependency: object) -> bool:
        for route in router.routes:
            if isinstance(route, APIRoute) and route.path == path:
                return any(item.call is dependency for item in route.dependant.dependencies)
        return False

    assert has_dependency(query_router, "/query", enforce_query_rate_limit)
    assert has_dependency(repos_router, "/repos/ingest", enforce_ingestion_rate_limit)
    assert has_dependency(repos_router, "/repos/{repo_id}/sync", enforce_ingestion_rate_limit)
    assert has_dependency(evaluations_router, "/evals", enforce_evaluation_rate_limit)


def test_metric_registry_never_accepts_user_supplied_label_values() -> None:
    metrics = MetricRegistry()
    with pytest.raises(ValueError, match="stage"):
        metrics.record_query(
            outcome="completed",
            cache_result="hit",
            stage_durations_seconds={"repo-secret-id": 0.1},
        )
