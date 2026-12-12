#!/usr/bin/env python3
"""Gate evaluation dataset integrity and optionally validate a saved A/B report.

This offline gate deliberately does not invent score thresholds. When no stored
benchmark report is available it validates the pinned dataset and source spans,
then reports that no measured retrieval score was checked.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import product
from pathlib import Path
from typing import cast

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPOSITORY_ROOT / "backend"))

from app.core.enums import RetrievalMode  # noqa: E402
from app.evaluation.dataset import (  # noqa: E402
    DatasetValidationError,
    GoldenDataset,
    canonical_dataset_sha256,
    load_golden_dataset,
    validate_fixture_spans,
)

_DEFAULT_DATASET = _REPOSITORY_ROOT / "evals" / "golden_dataset.json"
_REQUIRED_METRICS = {"recall@1", "recall@3", "recall@5", "recall@10", "mrr", "ndcg@10"}
_REQUIRED_LATENCY_STAGES = (
    "analysis",
    "rewrite",
    "query_embedding",
    "retrieval",
    "rerank",
    "total",
)


def _is_hex_digest(value: object, length: int) -> bool:
    """Return whether a value is a lowercase hexadecimal digest of the required size."""
    return (
        isinstance(value, str)
        and len(value) == length
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_saved_report(path: Path, dataset: GoldenDataset, dataset_sha256: str) -> None:
    """Require complete schema-2 rows, current dataset provenance, and finite values."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("saved benchmark report could not be read") from exc
    if not isinstance(report, dict) or report.get("schema_version") != 2:
        raise ValueError("saved benchmark report must use schema_version 2")
    report_dataset = report.get("dataset")
    code = report.get("code")
    hardware = report.get("hardware")
    config = report.get("config")
    results = report.get("results")
    if not all(isinstance(value, dict) for value in (report_dataset, code, hardware, config)):
        raise ValueError("saved benchmark report is missing provenance objects")
    if not isinstance(results, list):
        raise ValueError("saved benchmark report has no results list")
    report_dataset = cast(dict[str, object], report_dataset)
    code = cast(dict[str, object], code)
    hardware = cast(dict[str, object], hardware)
    config = cast(dict[str, object], config)
    if (
        report_dataset.get("dataset_id") != dataset.dataset_id
        or report_dataset.get("version") != dataset.dataset_id
        or report_dataset.get("schema_version") != dataset.schema_version
        or report_dataset.get("sha256") != dataset_sha256
        or report_dataset.get("fixture_repo_id") != dataset.fixture_repo_id
        or report_dataset.get("fixture_commit") != dataset.repo.commit_sha
    ):
        raise ValueError("saved benchmark report does not match the current pinned dataset")
    if not _is_hex_digest(code.get("sha256"), 64) or not _is_hex_digest(code.get("git_commit"), 40):
        raise ValueError("saved benchmark report has invalid code provenance")
    processor = hardware.get("processor")
    logical_cpu_count = hardware.get("logical_cpu_count")
    if (
        not isinstance(hardware.get("platform"), str)
        or not isinstance(hardware.get("platform_release"), str)
        or not isinstance(hardware.get("machine"), str)
        or (processor is not None and not isinstance(processor, str))
        or (
            logical_cpu_count is not None
            and (type(logical_cpu_count) is not int or logical_cpu_count < 1)
        )
    ):
        raise ValueError("saved benchmark report has incomplete hardware provenance")
    modes = config.get("modes")
    splits = config.get("splits")
    retrieve_k = config.get("retrieve_k")
    embedding_dimension = config.get("embedding_dimension")
    if (
        not isinstance(modes, list)
        or not modes
        or any(
            not isinstance(mode, str) or mode not in {item.value for item in RetrievalMode}
            for mode in modes
        )
        or len(modes) != len(set(modes))
        or not isinstance(splits, list)
        or not splits
        or any(not isinstance(split, str) or split not in {"dev", "test"} for split in splits)
        or len(splits) != len(set(splits))
        or config.get("exact_search") is not True
        or config.get("cache_enabled") is not False
        or config.get("query_rewrite_enabled") is not False
        or config.get("metric_cutoffs") != [1, 3, 5, 10]
        or config.get("final_k") != 10
        or type(retrieve_k) is not int
        or retrieve_k < 10
        or not isinstance(config.get("collection_name"), str)
        or not config.get("collection_name")
        or not isinstance(config.get("embedding_model"), str)
        or not config.get("embedding_model")
        or type(embedding_dimension) is not int
        or embedding_dimension < 1
    ):
        raise ValueError("saved benchmark report has unsupported or incomplete config")
    expected = set(product(cast(list[str], splits), cast(list[str], modes)))
    observed: set[tuple[str, str]] = set()
    questions_by_split = {
        split: {
            question.question_id: question
            for question in dataset.questions
            if question.split == split
        }
        for split in cast(list[str], splits)
    }
    for result in results:
        if not isinstance(result, dict):
            raise ValueError("saved benchmark report contains a malformed result row")
        split, mode = result.get("split"), result.get("mode")
        if not isinstance(split, str) or not isinstance(mode, str) or (split, mode) not in expected:
            raise ValueError("saved benchmark report contains an unexpected result cell")
        if (split, mode) in observed:
            raise ValueError("saved benchmark report contains a duplicate result cell")
        observed.add((split, mode))
        expected_questions = questions_by_split[split]
        questions = result.get("questions")
        if not isinstance(questions, list) or len(questions) != len(expected_questions):
            raise ValueError("saved benchmark report is missing questions for a result cell")
        question_ids: list[str] = []
        answerable_count = 0
        for question_result in questions:
            if not isinstance(question_result, dict):
                raise ValueError("saved benchmark report contains a malformed question row")
            question_id = question_result.get("question_id")
            if (
                not isinstance(question_id, str)
                or question_id not in expected_questions
                or question_id in question_ids
            ):
                raise ValueError("saved benchmark report contains an unexpected question ID")
            question_ids.append(question_id)
            gold_question = expected_questions[question_id]
            if question_result.get("answerable") is not gold_question.answerable:
                raise ValueError("saved benchmark answerability does not match the dataset")
            question_metrics = question_result.get("metrics")
            metric_values: tuple[object, ...] = ()
            if gold_question.answerable:
                answerable_count += 1
                if (
                    not isinstance(question_metrics, dict)
                    or set(question_metrics) != _REQUIRED_METRICS
                ):
                    raise ValueError("saved benchmark answerable question is missing metrics")
                metric_values = tuple(question_metrics.values())
            elif question_metrics is not None:
                raise ValueError("unanswerable benchmark questions must not have metrics")
            for value in metric_values:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int | float)
                    or not math.isfinite(value)
                    or not 0.0 <= value <= 1.0
                ):
                    raise ValueError("saved benchmark contains an invalid question metric")
        if set(question_ids) != set(expected_questions):
            raise ValueError("saved benchmark report is missing questions for a result cell")
        if (
            type(result.get("question_count")) is not int
            or result.get("question_count") != len(expected_questions)
            or type(result.get("answerable_question_count")) is not int
            or result.get("answerable_question_count") != answerable_count
            or type(result.get("excluded_unanswerable_question_count")) is not int
            or result.get("excluded_unanswerable_question_count")
            != len(expected_questions) - answerable_count
        ):
            raise ValueError("saved benchmark result question counts are inconsistent")
        metrics = result.get("metrics")
        latency = result.get("latency_ms")
        if (
            not isinstance(metrics, dict)
            or set(metrics) != _REQUIRED_METRICS
            or not isinstance(latency, dict)
            or set(latency) != set(_REQUIRED_LATENCY_STAGES)
        ):
            raise ValueError("saved benchmark row is missing aggregate metrics or latency")
        for value in metrics.values():
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError("saved benchmark contains an invalid aggregate metric")
        for stage in _REQUIRED_LATENCY_STAGES:
            stage_summary = latency.get(stage)
            if not isinstance(stage_summary, dict) or set(stage_summary) != {"p50", "p95"}:
                raise ValueError("saved benchmark is missing a latency percentile")
            p50, p95 = stage_summary.get("p50"), stage_summary.get("p95")
            if any(
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
                or value < 0.0
                for value in (p50, p95)
            ):
                raise ValueError("saved benchmark contains an invalid latency")
            if cast(float, p95) < cast(float, p50):
                raise ValueError("saved benchmark has inverted latency percentiles")
    if observed != expected:
        raise ValueError("saved benchmark report is incomplete for its configured modes/splits")


def main(argv: list[str] | None = None) -> int:
    """Validate dataset files and optionally a stored measured benchmark report."""
    parser = argparse.ArgumentParser(prog="scripts/eval_gate.py")
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATASET)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument(
        "--report",
        type=Path,
        help="optional stored schema-2 report; no live model/service calls are made",
    )
    args = parser.parse_args(argv)
    try:
        dataset, _file_sha256 = load_golden_dataset(args.dataset)
        validate_fixture_spans(dataset, args.repository)
        dataset_sha256 = canonical_dataset_sha256(dataset)
        if args.report is not None:
            _validate_saved_report(args.report, dataset, dataset_sha256)
    except (DatasetValidationError, OSError, ValueError) as exc:
        sys.stderr.write(f"Evaluation gate failed: {type(exc).__name__}: {exc}\n")
        return 1

    unreviewed_count = sum(not question.reviewed for question in dataset.questions)
    report: dict[str, object] = {
        "status": "passed",
        "gate": "stored-report-and-dataset" if args.report else "dataset-integrity-only",
        "dataset_id": dataset.dataset_id,
        "dataset_sha256": dataset_sha256,
        "fixture_commit": dataset.repo.commit_sha,
        "question_count": len(dataset.questions),
        "unreviewed_count": unreviewed_count,
        "measured_quality_checked": args.report is not None,
        "human_review_complete": unreviewed_count == 0,
    }
    sys.stdout.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
    if unreviewed_count:
        sys.stderr.write(
            f"NOTE: {unreviewed_count} dataset items remain unreviewed; "
            "this gate makes no human-verified quality claim.\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
