"""Prometheus registry exposition and bounded ARQ queue-depth scrape tests."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.metrics import router as metrics_router
from app.core.config import Settings, get_settings
from app.observability.metrics import MetricRegistry

BASE_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
    "REDIS_URL": "redis://localhost:6379/0",
    "QDRANT_URL": "http://localhost:6333",
}


class FakeArqPool:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail

    async def zcard(self, name: str) -> int:
        assert name == "arq:queue"
        if self.fail:
            raise ConnectionError("private queue backend")
        return 3


def _metrics_client(pool: FakeArqPool, metrics: MetricRegistry) -> TestClient:
    settings = Settings(_env_file=None, **BASE_SETTINGS)
    api = FastAPI()
    api.include_router(metrics_router)
    api.dependency_overrides[get_settings] = lambda: settings
    api.state.settings = settings
    api.state.metrics = metrics
    api.state.arq_pool = pool
    return TestClient(api)


def test_prometheus_metrics_have_only_fixed_low_cardinality_labels() -> None:
    metrics = MetricRegistry()
    metrics.record_query(
        outcome="completed",
        cache_result="hit",
        stage_durations_seconds={"embed": 0.01, "search": 0.25, "total": 0.5},
    )
    metrics.record_rate_limit_decision(action="query", result="limited")
    metrics.increment_query_log_failure()
    metrics.set_arq_queue_depth(7)
    metrics.increment_queue_depth_scrape_failure()
    exposition = metrics.render_prometheus()

    assert 'rag_query_requests_total{outcome="completed"} 1' in exposition
    assert 'rag_cache_operations_total{result="hit"} 1' in exposition
    assert 'api_rate_limit_decisions_total{action="query",result="limited"} 1' in exposition
    assert "query_log_failures_total 1" in exposition
    assert "metrics_queue_depth_scrape_failures_total 1" in exposition
    assert "arq_queue_depth" not in exposition
    assert "repo_id" not in exposition
    assert "query=" not in exposition


def test_metrics_route_scrapes_queue_depth_and_survives_redis_errors() -> None:
    metrics = MetricRegistry()
    response = _metrics_client(FakeArqPool(), metrics).get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "arq_queue_depth 3" in response.text

    failed = _metrics_client(FakeArqPool(fail=True), metrics).get("/metrics")
    assert failed.status_code == 200
    assert "metrics_queue_depth_scrape_failures_total 1" in failed.text
    assert "private queue backend" not in failed.text
