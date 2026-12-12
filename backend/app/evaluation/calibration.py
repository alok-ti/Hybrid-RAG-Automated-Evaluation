"""Dev-only confidence-threshold selection and held-out decision reporting."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from app.core.enums import RetrievalMode
from app.core.errors import CalibrationError
from app.evaluation.dataset import GoldenDataset

Split = Literal["dev", "test"]
_SCORE_KIND = {
    RetrievalMode.DENSE: "dense_cosine_similarity",
    RetrievalMode.HYBRID: "top_dense_cosine_similarity",
    RetrievalMode.HYBRID_RERANK: "reranker_probability",
}
_SCORE_BOUNDS = {
    RetrievalMode.DENSE: (-1.0, 1.0),
    RetrievalMode.HYBRID: (-1.0, 1.0),
    RetrievalMode.HYBRID_RERANK: (0.0, 1.0),
}


@dataclass(frozen=True, slots=True)
class CalibrationSample:
    """One held-out answerability label and its mode-correct confidence score."""

    question_id: str
    split: Split
    answerable: bool
    score: float | None


def calibrate_report(
    benchmark: Mapping[str, object],
    dataset: GoldenDataset,
    *,
    false_refusal_cap: float,
    dataset_sha256: str,
    benchmark_sha256: str,
    git_commit: str,
    calibrated_at_utc: str,
) -> dict[str, object]:
    """Select thresholds from dev samples only and evaluate them on test afterward."""
    if (
        isinstance(false_refusal_cap, bool)
        or not isinstance(false_refusal_cap, int | float)
        or not math.isfinite(float(false_refusal_cap))
        or not 0.0 <= float(false_refusal_cap) <= 1.0
    ):
        raise CalibrationError("false-refusal cap must be finite and between zero and one")
    if (
        len(dataset_sha256) != 64
        or any(char not in "0123456789abcdef" for char in dataset_sha256)
        or len(benchmark_sha256) != 64
        or any(char not in "0123456789abcdef" for char in benchmark_sha256)
    ):
        raise CalibrationError("calibration provenance requires lowercase SHA-256 digests")
    report_dataset = benchmark.get("dataset")
    if not isinstance(report_dataset, Mapping):
        raise CalibrationError("benchmark report is missing dataset provenance")
    if report_dataset.get("dataset_id") != dataset.dataset_id:
        raise CalibrationError("benchmark dataset ID does not match the loaded dataset")
    if report_dataset.get("sha256") != dataset_sha256:
        raise CalibrationError("benchmark dataset SHA-256 does not match the loaded dataset")
    if len(git_commit) != 40 or any(char not in "0123456789abcdef" for char in git_commit):
        raise CalibrationError("calibration provenance requires a full lowercase Git SHA")

    samples_by_mode = _samples_by_mode(benchmark, dataset)

    modes_payload: dict[str, object] = {}
    test_payload: dict[str, object] = {}
    for mode in RetrievalMode:
        dev_samples = samples_by_mode[mode]["dev"]
        test_samples = samples_by_mode[mode]["test"]
        threshold = _select_threshold(dev_samples, mode, float(false_refusal_cap))
        modes_payload[mode.value] = {
            "threshold": threshold,
            "score_kind": _SCORE_KIND[mode],
            "dev": _decision_metrics(dev_samples, threshold),
        }
        test_payload[mode.value] = {
            "threshold": threshold,
            "score_kind": _SCORE_KIND[mode],
            "metrics": _decision_metrics(test_samples, threshold),
        }

    benchmark_dataset = benchmark.get("dataset")
    benchmark_code = benchmark.get("code")
    return {
        "schema_version": 1,
        "provenance": {
            "calibrated_at_utc": calibrated_at_utc,
            "calibration_split": "dev",
            "evaluation_split": "test",
            "objective": "maximize_answerability_f1_subject_to_false_refusal_cap",
            "false_refusal_cap": float(false_refusal_cap),
            "dataset_id": dataset.dataset_id,
            "dataset_sha256": dataset_sha256,
            "benchmark_sha256": benchmark_sha256,
            "git_commit": git_commit,
            "benchmark_git_commit": (
                benchmark_code.get("git_commit") if isinstance(benchmark_code, Mapping) else None
            ),
            "benchmark_code_sha256": (
                benchmark_code.get("sha256") if isinstance(benchmark_code, Mapping) else None
            ),
            "benchmark_dataset_sha256": (
                benchmark_dataset.get("sha256") if isinstance(benchmark_dataset, Mapping) else None
            ),
            "dev_question_count": len(dataset.splits["dev"]),
            "test_question_count": len(dataset.splits["test"]),
        },
        "modes": modes_payload,
        "test_evaluation": test_payload,
    }


def _samples_by_mode(
    benchmark: Mapping[str, object],
    dataset: GoldenDataset,
) -> dict[RetrievalMode, dict[Split, list[CalibrationSample]]]:
    """Validate complete benchmark coverage and return samples keyed by mode/split."""
    raw_results = benchmark.get("results")
    if not isinstance(raw_results, list):
        raise CalibrationError("benchmark report is missing its results array")
    expected = {(question.split, question.question_id): question for question in dataset.questions}
    found: dict[tuple[Split, RetrievalMode], dict[str, CalibrationSample]] = defaultdict(dict)
    for row in raw_results:
        if not isinstance(row, Mapping):
            raise CalibrationError("benchmark result row is malformed")
        split_value = row.get("split")
        raw_mode = row.get("mode")
        if not isinstance(raw_mode, str):
            raise CalibrationError("benchmark result contains an unsupported retrieval mode")
        try:
            mode = RetrievalMode(raw_mode)
        except ValueError as exc:
            raise CalibrationError(
                "benchmark result contains an unsupported retrieval mode"
            ) from exc
        if split_value not in {"dev", "test"}:
            raise CalibrationError("benchmark result contains an unsupported split")
        split = cast(Split, split_value)
        raw_questions = row.get("questions")
        if not isinstance(raw_questions, list):
            raise CalibrationError("benchmark result row is missing question samples")
        for raw_question in raw_questions:
            if not isinstance(raw_question, Mapping):
                raise CalibrationError("benchmark question sample is malformed")
            question_id = raw_question.get("question_id")
            if not isinstance(question_id, str):
                raise CalibrationError("benchmark question ID is malformed")
            key = (split, question_id)
            expected_question = expected.get(key)
            if expected_question is None:
                raise CalibrationError("benchmark contains a question outside the pinned dataset")
            if raw_question.get("answerable") is not expected_question.answerable:
                raise CalibrationError("benchmark answerability label disagrees with the dataset")
            sample = CalibrationSample(
                question_id=question_id,
                split=split,
                answerable=expected_question.answerable,
                score=_score_from_question(raw_question, mode),
            )
            if question_id in found[(split, mode)]:
                raise CalibrationError("benchmark repeats a question within a mode/split")
            found[(split, mode)][question_id] = sample

    output: dict[RetrievalMode, dict[Split, list[CalibrationSample]]] = {}
    for mode in RetrievalMode:
        output[mode] = {"dev": [], "test": []}
        for split in ("dev", "test"):
            expected_ids = set(dataset.splits[split])
            mode_samples = found.get((split, mode), {})
            if set(mode_samples) != expected_ids:
                raise CalibrationError(f"benchmark coverage is incomplete for {split}/{mode.value}")
            output[mode][split] = [mode_samples[qid] for qid in dataset.splits[split]]
    return output


def _score_from_question(question: Mapping[str, object], mode: RetrievalMode) -> float | None:
    """Read only the score prescribed for the requested retrieval mode."""
    raw_score: object
    if mode is RetrievalMode.HYBRID_RERANK:
        retrieved = question.get("retrieved")
        if not isinstance(retrieved, list) or not retrieved:
            return None
        top = retrieved[0]
        if not isinstance(top, Mapping):
            raise CalibrationError("benchmark top reranker result is malformed")
        raw_score = top.get("probability_score")
    else:
        raw_score = question.get("top_dense_score")
    if raw_score is None:
        return None
    if isinstance(raw_score, bool) or not isinstance(raw_score, int | float):
        raise CalibrationError(f"benchmark {mode.value} confidence score is not numeric")
    score = float(raw_score)
    minimum, maximum = _SCORE_BOUNDS[mode]
    if not math.isfinite(score) or not minimum <= score <= maximum:
        raise CalibrationError(f"benchmark {mode.value} confidence score is out of range")
    return score


def _select_threshold(
    samples: Sequence[CalibrationSample],
    mode: RetrievalMode,
    false_refusal_cap: float,
) -> float:
    """Maximize answerability F1 on dev subject to the configured false-refusal cap."""
    positives = sum(sample.answerable for sample in samples)
    if positives == 0:
        raise CalibrationError(f"dev split has no answerable samples for {mode.value}")
    available_scores = [sample.score for sample in samples if sample.score is not None]
    if not available_scores:
        raise CalibrationError(f"dev split has no usable confidence scores for {mode.value}")
    lower, upper = _SCORE_BOUNDS[mode]
    thresholds = sorted({lower, upper, *available_scores})
    candidates: list[tuple[float, float, float]] = []
    for threshold in thresholds:
        metrics = _decision_metrics(samples, threshold)
        false_refusal = metrics["false_refusal_rate"]
        if isinstance(false_refusal, int | float) and false_refusal <= false_refusal_cap + 1e-12:
            candidates.append(
                (
                    float(cast(float, metrics["f1"])),
                    float(cast(float, metrics["precision"])),
                    threshold,
                )
            )
    if not candidates:
        raise CalibrationError(
            f"no {mode.value} threshold satisfies false-refusal cap {false_refusal_cap:g}"
        )
    # Prefer higher precision and then a higher threshold for conservative ties.
    return max(candidates)[2]


def _decision_metrics(
    samples: Sequence[CalibrationSample],
    threshold: float,
) -> dict[str, object]:
    """Calculate answerability confusion counts and refusal/answer rates."""
    tp = fp = tn = fn = 0
    for sample in samples:
        allowed = sample.score is not None and sample.score >= threshold
        if sample.answerable and allowed:
            tp += 1
        elif sample.answerable:
            fn += 1
        elif allowed:
            fp += 1
        else:
            tn += 1
    positive_count = tp + fn
    negative_count = fp + tn
    predicted_positive = tp + fp
    precision = tp / predicted_positive if predicted_positive else 0.0
    recall = tp / positive_count if positive_count else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "sample_count": len(samples),
        "answerable_count": positive_count,
        "unanswerable_count": negative_count,
        "confusion": {"true_allow": tp, "false_allow": fp, "true_refusal": tn, "false_refusal": fn},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_refusal_rate": fn / positive_count if positive_count else None,
        "false_answer_rate": fp / negative_count if negative_count else None,
    }


def sha256_file(path_bytes: bytes) -> str:
    """Return the lower-case SHA-256 digest of an input artifact."""
    return hashlib.sha256(path_bytes).hexdigest()


def _reject_duplicate_object_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous JSON objects rather than keeping the last duplicate key."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_nonstandard_json_constant(value: str) -> None:
    """Reject NaN and infinity tokens that are not valid JSON numbers."""
    raise ValueError(f"non-standard JSON constant {value!r} is not allowed")


def parse_benchmark_json(raw_bytes: bytes) -> dict[str, object]:
    """Parse strict UTF-8 JSON and require a duplicate-free object root."""
    try:
        parsed = json.loads(
            raw_bytes.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_object_keys,
            parse_constant=_reject_nonstandard_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise CalibrationError("benchmark input is not valid strict UTF-8 JSON") from exc
    if not isinstance(parsed, dict):
        raise CalibrationError("benchmark JSON root must be an object")
    return parsed
