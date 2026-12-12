"""Dev-only threshold optimization and held-out decision metric tests."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from app.core.enums import RetrievalMode
from app.core.errors import CalibrationError
from app.evaluation.calibration import calibrate_report, parse_benchmark_json
from app.evaluation.dataset import GoldenDataset, load_golden_dataset

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def _benchmark(dataset: GoldenDataset, dataset_sha256: str) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for split in ("dev", "test"):
        questions = [question for question in dataset.questions if question.split == split]
        for mode in RetrievalMode:
            question_rows: list[dict[str, object]] = []
            for index, question in enumerate(questions):
                score = 0.70 + index * 0.01 if split == "dev" else 0.95
                if not question.answerable:
                    score = 0.99
                retrieved = [
                    {
                        "probability_score": score if mode is RetrievalMode.HYBRID_RERANK else None,
                        "retrieval_score": 0.001,
                    }
                ]
                question_rows.append(
                    {
                        "question_id": question.question_id,
                        "answerable": question.answerable,
                        "top_dense_score": score,
                        "retrieved": retrieved,
                    }
                )
            rows.append({"split": split, "mode": mode.value, "questions": question_rows})
    return {
        "schema_version": 1,
        "dataset": {"dataset_id": dataset.dataset_id, "sha256": dataset_sha256},
        "code": {"git_commit": "e" * 40, "sha256": "f" * 64},
        "results": rows,
    }


def _calibrate(benchmark: dict[str, object], dataset: GoldenDataset, sha: str) -> dict[str, object]:
    return calibrate_report(
        benchmark,
        dataset,
        false_refusal_cap=0.05,
        dataset_sha256=sha,
        benchmark_sha256="a" * 64,
        git_commit="b" * 40,
        calibrated_at_utc="2026-12-10T00:00:00+00:00",
    )


def test_thresholds_are_fit_on_dev_and_test_metrics_are_separate() -> None:
    dataset, dataset_sha = load_golden_dataset(_REPOSITORY_ROOT / "evals/golden_dataset.json")
    report = _benchmark(dataset, dataset_sha)

    calibration = _calibrate(report, dataset, dataset_sha)

    modes = calibration["modes"]
    test_evaluation = calibration["test_evaluation"]
    assert isinstance(modes, dict) and isinstance(test_evaluation, dict)
    for mode in RetrievalMode:
        mode_result = modes[mode.value]
        test_result = test_evaluation[mode.value]
        assert isinstance(mode_result, dict) and isinstance(test_result, dict)
        assert mode_result["threshold"] == pytest.approx(0.70)
        assert mode_result["dev"]["sample_count"] == 30
        assert mode_result["dev"]["false_refusal_rate"] == 0.0
        assert test_result["metrics"]["sample_count"] == 20
        assert test_result["metrics"]["answerable_count"] == 16
        assert test_result["metrics"]["unanswerable_count"] == 4
        assert test_result["metrics"]["confusion"]["false_allow"] == 4
        assert (
            mode_result["score_kind"]
            == {
                RetrievalMode.DENSE: "dense_cosine_similarity",
                RetrievalMode.HYBRID: "top_dense_cosine_similarity",
                RetrievalMode.HYBRID_RERANK: "reranker_probability",
            }[mode]
        )

    provenance = calibration["provenance"]
    assert provenance["calibration_split"] == "dev"
    assert provenance["evaluation_split"] == "test"
    assert provenance["false_refusal_cap"] == 0.05
    assert provenance["dev_question_count"] == 30
    assert provenance["test_question_count"] == 20


def test_test_scores_cannot_change_the_dev_selected_threshold() -> None:
    dataset, dataset_sha = load_golden_dataset(_REPOSITORY_ROOT / "evals/golden_dataset.json")
    original = _benchmark(dataset, dataset_sha)
    changed_test = deepcopy(original)
    rows = changed_test["results"]
    assert isinstance(rows, list)
    for row in rows:
        if row["split"] == "test":
            for question in row["questions"]:
                question["top_dense_score"] = 0.0
                question["retrieved"][0]["probability_score"] = 0.0

    original_calibration = _calibrate(original, dataset, dataset_sha)
    changed_calibration = _calibrate(changed_test, dataset, dataset_sha)

    original_modes = original_calibration["modes"]
    changed_modes = changed_calibration["modes"]
    assert isinstance(original_modes, dict) and isinstance(changed_modes, dict)
    assert {mode: original_modes[mode]["threshold"] for mode in original_modes} == {
        mode: changed_modes[mode]["threshold"] for mode in changed_modes
    }


def test_hybrid_calibration_never_falls_back_to_rrf_score() -> None:
    dataset, dataset_sha = load_golden_dataset(_REPOSITORY_ROOT / "evals/golden_dataset.json")
    report = _benchmark(dataset, dataset_sha)
    rows = report["results"]
    assert isinstance(rows, list)
    hybrid_dev = next(row for row in rows if row["split"] == "dev" and row["mode"] == "hybrid")
    answerable_questions = [
        question for question in hybrid_dev["questions"] if question["answerable"]
    ]
    for question in answerable_questions[:2]:
        question.pop("top_dense_score")
        question["retrieved"][0]["retrieval_score"] = 0.999

    with pytest.raises(CalibrationError, match="satisfies false-refusal cap"):
        _calibrate(report, dataset, dataset_sha)


def test_calibration_rejects_incomplete_benchmark_coverage() -> None:
    dataset, dataset_sha = load_golden_dataset(_REPOSITORY_ROOT / "evals/golden_dataset.json")
    report = _benchmark(dataset, dataset_sha)
    rows = report["results"]
    assert isinstance(rows, list)
    rows[0]["questions"].pop()

    with pytest.raises(CalibrationError, match="coverage is incomplete"):
        _calibrate(report, dataset, dataset_sha)


def test_benchmark_json_parser_rejects_duplicate_keys_and_nonstandard_numbers() -> None:
    for raw_json in (b'{"dataset": {}, "dataset": {}}', b'{"score": NaN}'):
        with pytest.raises(CalibrationError, match="strict UTF-8 JSON"):
            parse_benchmark_json(raw_json)
