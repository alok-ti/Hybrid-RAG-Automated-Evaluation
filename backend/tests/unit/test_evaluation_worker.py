"""Unit tests for evaluation-worker state transitions and per-question persistence."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest

from app.core.config import Settings
from app.db.models import Repo
from app.db.registry import RepoRecord
from app.evaluation import worker as evaluation_worker
from app.evaluation.dataset import GoldenDataset, load_golden_dataset
from app.evaluation.worker import EvaluationRuntime

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DATASET_PATH = REPOSITORY_ROOT / "evals" / "golden_dataset.json"
REPO_ID = UUID("624472f2-43b0-50ba-9afc-4ca2e5fbbff6")
REPO_URL = "https://github.com/pallets/flask"
PINNED_SHA = "22d924701a6ae2e4cd01e9a15bbaf3946094af65"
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


class FakeRepoRegistry:
    async def get(self, repo_id: str) -> RepoRecord:
        assert repo_id == str(REPO_ID)
        return RepoRecord(
            repo_id=repo_id,
            canonical_url=REPO_URL,
            owner="pallets",
            name="flask",
            last_indexed_sha=PINNED_SHA,
            embed_model="BAAI/bge-small-en-v1.5",
            chunker_version="ast-v1",
        )


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        **BASE_SETTINGS,
        EVAL_DATASET_PATH=DATASET_PATH,
        REPOS_DIR=tmp_path / "repos",
    )


def make_run(dataset: GoldenDataset, dataset_sha256: str, *, split: str = "dev") -> SimpleNamespace:
    questions = [question for question in dataset.questions if question.split == split]
    return SimpleNamespace(
        id=uuid4(),
        repo_id=REPO_ID,
        status="queued",
        dataset_name=dataset.dataset_id,
        dataset_sha256=dataset_sha256,
        config={
            "dataset_id": dataset.dataset_id,
            "dataset_sha256": dataset_sha256,
            "commit_sha": PINNED_SHA,
            "split": split,
            "mode": "dense",
            "question_count": len(questions),
            "question_ids": [question.question_id for question in questions],
            "final_k": 8,
        },
        progress_completed=0,
        progress_total=0,
        summary=None,
        error_code=None,
        error_message=None,
    )


def install_worker_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    run: SimpleNamespace,
    repo: Repo | None = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {"results": [], "progress": [], "failed": []}
    pinned_repo = repo or Repo(
        id=REPO_ID,
        canonical_url=REPO_URL,
        owner="pallets",
        name="flask",
        last_indexed_sha=PINNED_SHA,
        embed_model="BAAI/bge-small-en-v1.5",
        chunker_version="ast-v1",
    )

    async def get_eval_run(_session: object, _run_id: UUID) -> SimpleNamespace:
        return run

    async def get_repo(_session: object, _repo_id: UUID) -> Repo:
        return pinned_repo

    async def mark_running(
        _session: object,
        _run_id: UUID,
        *,
        total: int,
    ) -> SimpleNamespace:
        run.status = "running"
        run.progress_completed = 0
        run.progress_total = total
        return run

    async def create_result(_session: object, **values: object) -> SimpleNamespace:
        state["results"].append(values)
        return SimpleNamespace(**values)

    async def update_progress(
        _session: object,
        _run_id: UUID,
        *,
        completed: int,
        total: int,
        now: object,
    ) -> bool:
        del now
        state["progress"].append((completed, total))
        run.progress_completed = completed
        run.progress_total = total
        return True

    async def mark_succeeded(
        _session: object,
        _run_id: UUID,
        *,
        summary: dict[str, Any],
    ) -> SimpleNamespace:
        run.status = "succeeded"
        run.summary = summary
        return run

    async def mark_failed(
        _session: object,
        _run_id: UUID,
        *,
        error_code: str,
        error_message: str,
        now: object | None = None,
    ) -> SimpleNamespace:
        del now
        run.status = "failed"
        run.error_code = error_code
        run.error_message = error_message
        state["failed"].append((error_code, error_message))
        return run

    def get_context_value(ctx: dict[str, Any], key: str, _expected: type[Any]) -> Any:
        return ctx[key]

    monkeypatch.setattr(evaluation_worker, "_context_value", get_context_value)
    monkeypatch.setattr(evaluation_worker, "get_eval_run", get_eval_run)
    monkeypatch.setattr(evaluation_worker, "get_repo", get_repo)
    monkeypatch.setattr(evaluation_worker, "mark_eval_run_running", mark_running)
    monkeypatch.setattr(evaluation_worker, "create_eval_result", create_result)
    monkeypatch.setattr(evaluation_worker, "update_eval_run_progress", update_progress)
    monkeypatch.setattr(evaluation_worker, "mark_eval_run_succeeded", mark_succeeded)
    monkeypatch.setattr(evaluation_worker, "mark_eval_run_failed", mark_failed)
    monkeypatch.setattr(evaluation_worker, "validate_fixture_spans", lambda *_args: None)
    return state


@pytest.mark.asyncio
async def test_worker_persists_each_question_and_finishes_with_manual_review_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, dataset_sha256 = load_golden_dataset(DATASET_PATH)
    run = make_run(dataset, dataset_sha256)
    state = install_worker_fakes(monkeypatch, run=run)
    settings = make_settings(tmp_path)
    context: dict[str, Any] = {
        "settings": settings,
        "session_factory": FakeSessionFactory(),
        "repo_registry": FakeRepoRegistry(),
    }
    evaluation_runtime = EvaluationRuntime(rag_service=object(), judge=object())
    runtime_calls = 0

    async def get_runtime(_ctx: dict[str, Any]) -> EvaluationRuntime:
        nonlocal runtime_calls
        runtime_calls += 1
        return evaluation_runtime

    question_calls: list[str] = []

    async def evaluate_question_stub(**kwargs: Any) -> dict[str, Any]:
        question = kwargs["question"]
        question_calls.append(question.question_id)
        metrics = {
            "faithfulness": {"score": 0.8, "reason": None}
            if question.answerable
            else {"score": None, "reason": "generation_refused"},
            "context_recall": {"score": 0.6, "reason": None}
            if question.answerable
            else {"score": None, "reason": "not_applicable_unanswerable"},
            "refused": False,
            "generation_error": None,
        }
        await kwargs["writer"].save_result(
            question_id=question.question_id,
            answerable=question.answerable,
            metrics=metrics,
            ranked_evidence=[],
        )
        return metrics

    monkeypatch.setattr(evaluation_worker, "_evaluation_runtime", get_runtime)
    monkeypatch.setattr(evaluation_worker, "evaluate_question", evaluate_question_stub)
    monkeypatch.setattr(evaluation_worker, "validate_fixture_spans", lambda *_args: None)

    result = await evaluation_worker.run_evaluation(context, str(run.id))

    dev_questions = [question for question in dataset.questions if question.split == "dev"]
    assert result["status"] == "succeeded"
    assert run.status == "succeeded"
    assert run.progress_completed == run.progress_total == 30
    assert question_calls == [question.question_id for question in dev_questions]
    assert len(state["results"]) == 30
    assert state["progress"] == [(index, 30) for index in range(1, 31)]
    assert state["failed"] == []
    assert runtime_calls == 1
    summary = run.summary
    assert isinstance(summary, dict)
    assert summary["question_count"] == 30
    assert summary["manual_review_required"] is True
    assert summary["reviewed_question_count"] == 0
    assert summary["unreviewed_question_count"] == 30
    faithfulness = summary["ragas"]["faithfulness"]
    assert faithfulness["mean"] == pytest.approx(0.8)
    assert faithfulness["scored_count"] == 24
    assert faithfulness["excluded_count"] == 6
    context_recall = summary["ragas"]["context_recall"]
    assert context_recall["mean"] == pytest.approx(0.6)
    assert context_recall["scored_count"] == 24
    assert context_recall["excluded_count"] == 6


@pytest.mark.asyncio
async def test_worker_sanitizes_failures_and_does_not_start_a_mismatched_dataset_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, dataset_sha256 = load_golden_dataset(DATASET_PATH)
    run = make_run(dataset, dataset_sha256)
    run.dataset_sha256 = "0" * 64
    state = install_worker_fakes(monkeypatch, run=run)
    monkeypatch.setattr(evaluation_worker, "mark_eval_run_running", pytest.fail)
    context: dict[str, Any] = {
        "settings": make_settings(tmp_path),
        "session_factory": FakeSessionFactory(),
        "repo_registry": FakeRepoRegistry(),
    }

    result = await evaluation_worker.run_evaluation(context, str(run.id))

    assert result["status"] == "failed"
    assert run.status == "failed"
    assert run.error_code == "evaluation_failed"
    assert run.error_message == "Evaluation failed. Check server logs for the recorded run ID."
    assert state["results"] == []
    assert state["failed"] == [
        (
            "evaluation_failed",
            "Evaluation failed. Check server logs for the recorded run ID.",
        )
    ]


@pytest.mark.asyncio
async def test_worker_ignores_runs_that_are_not_queued(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, dataset_sha256 = load_golden_dataset(DATASET_PATH)
    run = make_run(dataset, dataset_sha256)
    run.status = "succeeded"
    state = install_worker_fakes(monkeypatch, run=run)
    context: dict[str, Any] = {
        "settings": make_settings(tmp_path),
        "session_factory": FakeSessionFactory(),
        "repo_registry": FakeRepoRegistry(),
    }

    result = await evaluation_worker.run_evaluation(context, str(run.id))

    assert result == {"status": "ignored"}
    assert state["results"] == []
    assert state["failed"] == []


@pytest.mark.asyncio
async def test_recovery_marks_stale_active_runs_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stale = [SimpleNamespace(id=uuid4(), status="running") for _ in range(2)]
    cutoff_values: list[object] = []
    failures: list[tuple[UUID, str, str]] = []

    async def list_stale(_session: object, *, updated_before: object):
        cutoff_values.append(updated_before)
        return stale

    async def mark_failed(
        _session: object,
        run_id: UUID,
        *,
        error_code: str,
        error_message: str,
        now: object | None = None,
    ) -> SimpleNamespace:
        del now
        failures.append((run_id, error_code, error_message))
        run = next(item for item in stale if item.id == run_id)
        run.status = "failed"
        return run

    monkeypatch.setattr(evaluation_worker, "_context_value", lambda ctx, key, _type: ctx[key])
    monkeypatch.setattr(evaluation_worker, "list_stale_active_eval_runs", list_stale)
    monkeypatch.setattr(evaluation_worker, "mark_eval_run_failed", mark_failed)
    context: dict[str, Any] = {
        "settings": make_settings(tmp_path),
        "session_factory": FakeSessionFactory(),
    }

    recovered = await evaluation_worker.recover_stuck_evaluations(context)

    assert recovered == 2
    assert len(cutoff_values) == 1
    assert failures == [
        (
            run.id,
            "worker_stuck",
            "The evaluation worker stopped reporting progress.",
        )
        for run in stale
    ]
    assert all(run.status == "failed" for run in stale)
