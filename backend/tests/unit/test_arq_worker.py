"""ARQ settings and worker progress rate-limit unit tests."""

from __future__ import annotations

from contextlib import AsyncExitStack
from uuid import UUID

import pytest

from app.core.enums import JobStage
from app.workers import arq_worker


class FakeTransaction:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


class FakeSession:
    def begin(self) -> FakeTransaction:
        return FakeTransaction()


class FakeSessionContext:
    async def __aenter__(self) -> FakeSession:
        return FakeSession()

    async def __aexit__(self, *_exc: object) -> None:
        return None


class FakeSessionFactory:
    def __call__(self) -> FakeSessionContext:
        return FakeSessionContext()


@pytest.mark.asyncio
async def test_progress_writer_coalesces_updates_and_never_writes_twice_per_second(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [10.0]
    writes: list[tuple[str, int, int]] = []

    async def update_progress(
        _session: object,
        _job_id: UUID,
        *,
        stage: str,
        completed: int,
        total: int,
        now: object,
    ) -> bool:
        del now
        writes.append((stage, completed, total))
        return True

    monkeypatch.setattr(arq_worker.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(arq_worker, "update_ingestion_progress", update_progress)
    writer = arq_worker.RateLimitedProgressWriter(
        FakeSessionFactory(),
        UUID("2ca56b8a-ff38-5033-a6d8-03ecfe5c4576"),
    )

    await writer.update(JobStage.CLONING, 0, 1)
    await writer.update(JobStage.DIFFING, 1, 2)
    await writer.heartbeat()
    clock[0] = 11.0
    await writer.heartbeat()

    assert writes == [("cloning", 0, 1), ("diffing", 1, 2)]


@pytest.mark.asyncio
async def test_worker_shutdown_closes_stack_and_drops_resource_references() -> None:
    stack = AsyncExitStack()
    await stack.__aenter__()
    closed: list[bool] = []
    stack.push_async_callback(lambda: _mark_closed(closed))
    ctx = {
        "resources": stack,
        "settings": object(),
        "engine": object(),
        "session_factory": object(),
        "repo_registry": object(),
        "qdrant": object(),
        "redis_client": object(),
        "embedder": object(),
        "answer_cache": object(),
    }

    await arq_worker.worker_shutdown(ctx)

    assert closed == [True]
    assert ctx == {}


async def _mark_closed(closed: list[bool]) -> None:
    closed.append(True)


def test_worker_settings_use_single_attempt_and_arq_prefixed_queue() -> None:
    settings = arq_worker.WorkerSettings
    ingestion = next(
        function for function in settings.functions if function.name == "run_ingestion"
    )
    evaluation = next(
        function for function in settings.functions if function.name == "run_evaluation"
    )

    assert settings.queue_name.startswith("arq:")
    assert settings.max_tries == 1
    assert settings.retry_jobs is False
    assert settings.max_jobs == 1
    assert ingestion.max_tries == evaluation.max_tries == 1
    assert evaluation.timeout_s <= settings.job_timeout
    assert ingestion.timeout_s <= settings.job_timeout
    assert settings.job_timeout == max(ingestion.timeout_s, evaluation.timeout_s)
