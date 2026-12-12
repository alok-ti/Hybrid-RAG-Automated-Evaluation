"""Query-log write failures are swallowed only after a metric increment."""

from __future__ import annotations

import pytest

from app.observability.metrics import MetricRegistry
from tests.fakes import FakeLLM, FakeQueryLogger
from tests.unit.test_generation_service import _request, _service


class FailingQueryLogger(FakeQueryLogger):
    """Simulate a database outage at the injected query-log boundary."""

    async def record_completed(
        self,
        *,
        query_id: str,
        request_id: str,
        repo_id: str,
        query: str,
        mode: str,
        commit_sha: str,
        outcome: str,
        stage: str,
        emitted_characters: int,
        duration_ms: float,
        cache_hit: bool,
    ) -> None:
        del query_id, request_id, repo_id, query, mode, commit_sha, outcome
        del stage, emitted_characters, duration_ms, cache_hit
        raise RuntimeError("sensitive database connection detail")


@pytest.mark.asyncio
async def test_completed_query_survives_query_log_failure_and_increments_counter() -> None:
    metric = MetricRegistry()
    logger = FailingQueryLogger()
    llm = FakeLLM(["The function checks account status [1]."])
    service, _unused_logger, _retrieval = _service(
        llm,
        query_logger=logger,
        query_log_failure_metric=metric,
    )

    events = [event async for event in service.answer(_request())]

    assert events[-1].name == "done"
    assert events[-1].data["refused"] is False
    assert metric.query_log_failures == 1
