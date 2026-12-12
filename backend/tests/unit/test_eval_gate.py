"""Offline saved-report validation tests for the evaluation quality gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from app.evaluation.dataset import canonical_dataset_sha256, load_golden_dataset

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_DATASET_PATH = _REPOSITORY_ROOT / "evals" / "golden_dataset.json"
_SCRIPT_PATH = _REPOSITORY_ROOT / "scripts" / "eval_gate.py"
_SPEC = importlib.util.spec_from_file_location("phase9_eval_gate", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_EVAL_GATE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_EVAL_GATE)


def _valid_report() -> tuple[dict[str, object], object, str]:
    dataset, _file_sha256 = load_golden_dataset(_DATASET_PATH)
    questions = [question for question in dataset.questions if question.split == "dev"]
    answerable_metrics = {
        "recall@1": 0.0,
        "recall@3": 0.0,
        "recall@5": 0.0,
        "recall@10": 0.0,
        "mrr": 0.0,
        "ndcg@10": 0.0,
    }
    report: dict[str, object] = {
        "schema_version": 2,
        "dataset": {
            "dataset_id": dataset.dataset_id,
            "version": dataset.dataset_id,
            "schema_version": dataset.schema_version,
            "sha256": canonical_dataset_sha256(dataset),
            "fixture_repo_id": dataset.fixture_repo_id,
            "fixture_commit": dataset.repo.commit_sha,
        },
        "code": {"sha256": "a" * 64, "git_commit": "b" * 40},
        "hardware": {
            "platform": "Linux",
            "platform_release": "test",
            "machine": "x86_64",
            "processor": None,
            "logical_cpu_count": 1,
        },
        "config": {
            "modes": ["dense"],
            "splits": ["dev"],
            "exact_search": True,
            "cache_enabled": False,
            "retrieve_k": 10,
            "final_k": 10,
            "collection_name": "code_chunks_fixture_384",
            "embedding_model": "fixture-model",
            "embedding_dimension": 384,
            "metric_cutoffs": [1, 3, 5, 10],
            "query_rewrite_enabled": False,
        },
        "results": [
            {
                "split": "dev",
                "mode": "dense",
                "question_count": len(questions),
                "answerable_question_count": sum(question.answerable for question in questions),
                "excluded_unanswerable_question_count": sum(
                    not question.answerable for question in questions
                ),
                "metrics": answerable_metrics,
                "latency_ms": {
                    stage: {"p50": 1.0, "p95": 2.0}
                    for stage in (
                        "analysis",
                        "rewrite",
                        "query_embedding",
                        "retrieval",
                        "rerank",
                        "total",
                    )
                },
                "questions": [
                    {
                        "question_id": question.question_id,
                        "answerable": question.answerable,
                        "metrics": answerable_metrics if question.answerable else None,
                    }
                    for question in questions
                ],
            }
        ],
    }
    return report, dataset, canonical_dataset_sha256(dataset)


def _save_report(tmp_path: Path, report: dict[str, object]) -> Path:
    path = tmp_path / "saved-report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_eval_gate_accepts_complete_saved_report(tmp_path: Path) -> None:
    report, dataset, dataset_sha256 = _valid_report()

    _EVAL_GATE._validate_saved_report(_save_report(tmp_path, report), dataset, dataset_sha256)


def test_eval_gate_rejects_unhashable_split_values(tmp_path: Path) -> None:
    report, dataset, dataset_sha256 = _valid_report()
    report["config"]["splits"] = [{"dev": True}]  # type: ignore[index]

    with pytest.raises(ValueError, match="unsupported or incomplete config"):
        _EVAL_GATE._validate_saved_report(_save_report(tmp_path, report), dataset, dataset_sha256)


def test_eval_gate_rejects_answerability_that_disagrees_with_dataset(tmp_path: Path) -> None:
    report, dataset, dataset_sha256 = _valid_report()
    first_result = report["results"][0]  # type: ignore[index]
    first_question = first_result["questions"][0]  # type: ignore[index]
    first_question["answerable"] = not first_question["answerable"]

    with pytest.raises(ValueError, match="answerability does not match"):
        _EVAL_GATE._validate_saved_report(_save_report(tmp_path, report), dataset, dataset_sha256)
