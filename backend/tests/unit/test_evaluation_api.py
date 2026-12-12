"""Unit tests for the durable, authenticated evaluation API."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import evaluations
from app.api.routes.evaluations import router as evaluations_router
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import RequestIdMiddleware
from app.db.models import Repo
from app.evaluation.dataset import load_golden_dataset

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DATASET_PATH = REPOSITORY_ROOT / "evals" / "golden_dataset.json"
REPO_ID = UUID("624472f2-43b0-50ba-9afc-4ca2e5fbbff6")
REPO_URL = "https://github.com/pallets/flask"
PINNED_SHA = "22d924701a6ae2e4cd01e9a15bbaf3946094af65"
API_KEY = "phase7-evaluation-test-key"
BASE_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
    "REDIS_URL": "redis://localhost:6379/0",
    "QDRANT_URL": "http://localhost:6333",
}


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


class AllowRateLimiter:
    async def consume(
        self,
        *,
        action: str,
        api_key: str | None,
        client_ip: str | None,
        limit: int,
        window_seconds: int,
    ) -> None:
        del action, api_key, client_ip, limit, window_seconds


class FakeArqPool:
    def __init__(
        self,
        *,
        result: object | None = object(),
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    async def enqueue_job(self, *args: object, **kwargs: object) -> object | None:
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error
        return self.result


def make_settings(tmp_path: Path, *, reranker_enabled: bool = True) -> Settings:
    return Settings(
        _env_file=None,
        **BASE_SETTINGS,
        API_KEYS=API_KEY,
        EVAL_DATASET_PATH=DATASET_PATH,
        REPOS_DIR=tmp_path / "repos",
        RERANKER_ENABLED=reranker_enabled,
    )


def make_client(
    settings: Settings,
    *,
    session_factory: FakeSessionFactory | None = None,
    arq_pool: FakeArqPool | None = None,
) -> TestClient:
    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    api.include_router(evaluations_router)
    api.dependency_overrides[get_settings] = lambda: settings
    api.state.settings = settings
    api.state.rate_limiter = AllowRateLimiter()
    api.state.session_factory = session_factory or FakeSessionFactory()
    api.state.arq_pool = arq_pool or FakeArqPool()
    api.state.answer_prompt = SimpleNamespace(prompt_version="answer_v1:test")
    register_exception_handlers(api)
    return TestClient(RequestIdMiddleware(api))


def pinned_repo(*, sha: str = PINNED_SHA, url: str = REPO_URL) -> Repo:
    return Repo(
        id=REPO_ID,
        canonical_url=url,
        owner="pallets",
        name="flask",
        last_indexed_sha=sha,
        embed_model="BAAI/bge-small-en-v1.5",
        chunker_version="ast-v1",
    )


def install_enqueue_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    repo: Repo | None = None,
) -> dict[str, object]:
    captured: dict[str, object] = {}

    async def get_repo(_session: object, repo_id: UUID) -> Repo | None:
        assert repo_id == REPO_ID
        return repo if repo is not None else pinned_repo()

    async def create_eval_run(
        _session: object,
        *,
        repo_id: UUID,
        dataset_name: str,
        dataset_sha256: str,
        config: dict[str, object],
        run_id: UUID,
    ) -> SimpleNamespace:
        captured.update(
            {
                "repo_id": repo_id,
                "dataset_name": dataset_name,
                "dataset_sha256": dataset_sha256,
                "config": config,
                "run_id": run_id,
            }
        )
        return SimpleNamespace(id=run_id, repo_id=repo_id)

    monkeypatch.setattr(evaluations, "get_repo", get_repo)
    monkeypatch.setattr(evaluations, "create_eval_run", create_eval_run)
    monkeypatch.setattr(evaluations, "validate_fixture_spans", lambda *_args: None)
    return captured


def test_enqueue_persists_fixed_test_split_then_queues_the_durable_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = install_enqueue_fakes(monkeypatch)
    queue = FakeArqPool()
    settings = make_settings(tmp_path)
    client = make_client(settings, arq_pool=queue)
    dataset, dataset_sha256 = load_golden_dataset(DATASET_PATH)

    with client:
        response = client.post(
            "/evals",
            headers={"X-API-Key": API_KEY},
            json={"repo_id": str(REPO_ID), "split": "test", "mode": "dense"},
        )

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert body["repo_id"] == str(REPO_ID)
    assert UUID(body["run_id"]) == captured["run_id"]
    assert captured["dataset_name"] == dataset.dataset_id
    assert captured["dataset_sha256"] == dataset_sha256
    config = captured["config"]
    assert isinstance(config, dict)
    expected_ids = [
        question.question_id for question in dataset.questions if question.split == "test"
    ]
    assert config["question_ids"] == expected_ids
    assert config["question_count"] == 20
    assert "manual_review_required" not in config
    assert queue.calls[0][0] == ("run_evaluation", str(captured["run_id"]))
    assert queue.calls[0][1]["_job_id"] == str(captured["run_id"])
    assert queue.calls[0][1]["_expires"] == settings.EVAL_RUN_TIMEOUT_SECONDS * 2


def test_enqueue_refuses_a_repository_that_is_not_at_the_pinned_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_enqueue_fakes(monkeypatch, repo=pinned_repo(sha="a" * 40))
    queue = FakeArqPool()
    client = make_client(make_settings(tmp_path), arq_pool=queue)

    with client:
        response = client.post(
            "/evals",
            headers={"X-API-Key": API_KEY},
            json={"repo_id": str(REPO_ID), "split": "dev", "mode": "dense"},
        )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"
    assert queue.calls == []


def test_enqueue_requires_reranker_when_hybrid_rerank_is_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_enqueue_fakes(monkeypatch)
    queue = FakeArqPool()
    client = make_client(make_settings(tmp_path, reranker_enabled=False), arq_pool=queue)

    with client:
        response = client.post(
            "/evals",
            headers={"X-API-Key": API_KEY},
            json={"repo_id": str(REPO_ID), "split": "dev", "mode": "hybrid_rerank"},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"
    assert queue.calls == []


def test_queue_failure_marks_the_committed_run_failed_and_returns_safe_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_enqueue_fakes(monkeypatch)
    failures: list[tuple[UUID, str, str]] = []

    async def mark_failed(
        _session: object,
        run_id: UUID,
        *,
        error_code: str,
        error_message: str,
    ) -> None:
        failures.append((run_id, error_code, error_message))

    monkeypatch.setattr(evaluations, "mark_eval_run_failed", mark_failed)
    queue = FakeArqPool(error=RuntimeError("private Redis connection detail"))
    client = make_client(make_settings(tmp_path), arq_pool=queue)

    with client:
        response = client.post(
            "/evals",
            headers={"X-API-Key": API_KEY},
            json={"repo_id": str(REPO_ID), "split": "dev", "mode": "dense"},
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "queue_unavailable"
    assert "private Redis connection detail" not in response.text
    assert len(failures) == 1
    assert failures[0][1:] == (
        "queue_unavailable",
        "The evaluation run could not be queued.",
    )


def test_poll_returns_persisted_results_in_the_original_question_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    run_id = uuid4()
    run = SimpleNamespace(
        id=run_id,
        repo_id=REPO_ID,
        status="running",
        dataset_name="phase7-flask-v1",
        dataset_sha256="d" * 64,
        config={"question_ids": ["q-second", "q-first"]},
        progress_completed=1,
        progress_total=20,
        summary=None,
        error_code=None,
        error_message=None,
        started_at=now,
        finished_at=None,
        created_at=now,
        updated_at=now,
    )
    results = [
        SimpleNamespace(
            question_id=question_id,
            answerable=True,
            metrics={"faithfulness": {"score": 0.8}},
            ranked_evidence=[],
            created_at=now,
            updated_at=now,
        )
        for question_id in ("q-first", "q-second")
    ]

    async def get_eval_run(_session: object, requested_id: UUID) -> SimpleNamespace:
        assert requested_id == run_id
        return run

    async def list_eval_results(_session: object, requested_id: UUID) -> list[SimpleNamespace]:
        assert requested_id == run_id
        return results

    monkeypatch.setattr(evaluations, "get_eval_run", get_eval_run)
    monkeypatch.setattr(evaluations, "list_eval_results", list_eval_results)
    client = make_client(make_settings(tmp_path))

    with client:
        response = client.get(f"/evals/{run_id}", headers={"X-API-Key": API_KEY})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "running"
    assert body["progress_completed"] == 1
    assert [result["question_id"] for result in body["results"]] == ["q-second", "q-first"]


def test_poll_returns_not_found_for_an_unknown_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def get_eval_run(_session: object, _run_id: UUID) -> None:
        return None

    monkeypatch.setattr(evaluations, "get_eval_run", get_eval_run)
    client = make_client(make_settings(tmp_path))

    with client:
        response = client.get(f"/evals/{uuid4()}", headers={"X-API-Key": API_KEY})

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_list_evaluation_history_is_filtered_bounded_and_excludes_question_payloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    run_ids = [uuid4(), uuid4()]
    runs = [
        SimpleNamespace(
            id=run_id,
            repo_id=REPO_ID,
            status="succeeded",
            dataset_name="phase7-flask-v1",
            dataset_sha256="d" * 64,
            config={"split": "dev", "mode": "dense", "question_count": 30},
            progress_completed=30,
            progress_total=30,
            summary={"ragas": {"faithfulness": {"mean": None}}},
            error_code=None,
            error_message=None,
            started_at=now,
            finished_at=now,
            created_at=now,
            updated_at=now,
        )
        for run_id in run_ids
    ]
    captured: dict[str, object] = {}

    async def list_runs(
        _session: object,
        *,
        repo_id: UUID | None,
        limit: int,
    ) -> list[SimpleNamespace]:
        captured.update({"repo_id": repo_id, "limit": limit})
        return runs

    monkeypatch.setattr(evaluations, "list_eval_runs", list_runs)
    client = make_client(make_settings(tmp_path))

    with client:
        response = client.get(
            f"/evals?repo_id={REPO_ID}&limit=12",
            headers={"X-API-Key": API_KEY},
        )

    assert response.status_code == 200
    assert captured == {"repo_id": REPO_ID, "limit": 12}
    body = response.json()
    assert [run["run_id"] for run in body["runs"]] == [str(run_id) for run_id in run_ids]
    assert all(run["results"] is None for run in body["runs"])
    assert body["runs"][0]["summary"]["ragas"]["faithfulness"]["mean"] is None


def test_list_evaluation_history_rejects_unbounded_limits(
    tmp_path: Path,
) -> None:
    client = make_client(make_settings(tmp_path))

    with client:
        response = client.get("/evals?limit=101", headers={"X-API-Key": API_KEY})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
