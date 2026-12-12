"""Strict, commit-pinned Phase 7 golden dataset and Git-span validation."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.ingestion.url_validator import parse_github_url

LOGGER = logging.getLogger(__name__)

_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
_QUESTION_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_DATASET_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_MAX_DATASET_BYTES = 2 * 1024 * 1024
_GIT_TIMEOUT_SECONDS = 30
_CATEGORY_COUNTS: dict[str, int] = {
    "location": 12,
    "explanation": 12,
    "cross_file": 10,
    "config": 6,
    "unanswerable": 10,
}
_CATEGORY_SPLIT_COUNTS: dict[tuple[str, str], int] = {
    ("location", "dev"): 7,
    ("location", "test"): 5,
    ("explanation", "dev"): 7,
    ("explanation", "test"): 5,
    ("cross_file", "dev"): 6,
    ("cross_file", "test"): 4,
    ("config", "dev"): 4,
    ("config", "test"): 2,
    ("unanswerable", "dev"): 6,
    ("unanswerable", "test"): 4,
}

DatasetCategory = Literal["location", "explanation", "cross_file", "config", "unanswerable"]
DatasetSplit = Literal["dev", "test"]


class DatasetValidationError(ValueError):
    """Raised when a golden dataset is invalid or disagrees with its Git fixture."""


class StrictModel(BaseModel):
    """Base model that rejects unknown fields and implicit type coercion."""

    model_config = ConfigDict(extra="forbid", strict=True)


class DatasetRepository(StrictModel):
    """Canonical GitHub identity and immutable revision under test."""

    url: str = Field(min_length=1, max_length=512)
    repo_id: str = Field(min_length=36, max_length=36)
    commit_sha: str
    release_tag: str = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def validate_repository_identity(self) -> DatasetRepository:
        """Require the URL, canonical UUIDv5 identity, and full Git SHA to agree."""
        try:
            repository = parse_github_url(self.url)
        except ValueError as exc:
            raise ValueError("repo.url must be a valid canonical GitHub HTTPS URL") from exc
        if repository.canonical_url != self.url:
            raise ValueError("repo.url must use the canonical GitHub URL")
        if repository.repo_id != self.repo_id:
            raise ValueError("repo.repo_id must be the canonical URL-derived UUIDv5")
        if not _COMMIT_PATTERN.fullmatch(self.commit_sha):
            raise ValueError("repo.commit_sha must be a full 40-character lowercase SHA-1")
        if not self.release_tag.strip():
            raise ValueError("repo.release_tag must not be blank")
        return self


class GoldSpan(StrictModel):
    """A 1-based, inclusive source-line range in the pinned fixture repository."""

    path: str = Field(min_length=1, max_length=4096)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_path_and_range(self) -> GoldSpan:
        """Reject unsafe or non-normalized repository paths and reversed ranges."""
        path = PurePosixPath(self.path)
        if (
            any(ord(character) < 32 or ord(character) == 127 for character in self.path)
            or any(character in "\\:*?[]" for character in self.path)
            or path.is_absolute()
            or not path.parts
            or path.as_posix() != self.path
            or any(part in {"", ".", ".."} for part in path.parts)
        ):
            raise ValueError("path must be a normalized repository-relative POSIX path")
        if self.end_line < self.start_line:
            raise ValueError("end_line must be greater than or equal to start_line")
        return self


class GoldenQuestion(StrictModel):
    """One question, its split/category, reference answer, evidence, and review state."""

    question_id: str = Field(min_length=1, max_length=128)
    split: DatasetSplit
    category: DatasetCategory
    question: str = Field(min_length=1, max_length=4000)
    answerable: bool
    reference_answer: str | None = Field(default=None, max_length=4000)
    gold_spans: list[GoldSpan]
    tags: list[str] = Field(default_factory=list, max_length=8)
    reviewed: bool

    @model_validator(mode="after")
    def validate_question(self) -> GoldenQuestion:
        """Require stable IDs, coherent answerability, evidence, tags, and review state."""
        if not _QUESTION_ID_PATTERN.fullmatch(self.question_id):
            raise ValueError("question_id must contain lowercase letters, digits, and hyphens")
        if not self.question.strip():
            raise ValueError("question must not be blank")
        if self.category == "unanswerable":
            if self.answerable or self.gold_spans or self.reference_answer is not None:
                raise ValueError(
                    "unanswerable questions must have no reference answer or gold spans"
                )
        elif not self.answerable or not self.gold_spans:
            raise ValueError("answerable category questions require answerable gold evidence")
        if self.answerable and (self.reference_answer is None or not self.reference_answer.strip()):
            raise ValueError("answerable questions must have a non-blank reference_answer")
        if len(self.tags) != len(set(self.tags)):
            raise ValueError("question tags must be unique")
        if any(not tag.strip() or len(tag) > 64 for tag in self.tags):
            raise ValueError("question tags must be non-blank strings of at most 64 characters")
        if any(tag != "prompt_injection_probe" for tag in self.tags):
            raise ValueError("unsupported dataset question tag")
        return self


class GoldenDataset(StrictModel):
    """Schema for the stratified 50-question Phase 7 v1 dataset."""

    schema_version: Literal[1]
    dataset_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    repo: DatasetRepository
    splits: dict[DatasetSplit, list[str]]
    questions: list[GoldenQuestion] = Field(min_length=1, max_length=50)

    @property
    def fixture_repo_id(self) -> str:
        """Compatibility accessor used by the existing benchmark/retrieval contracts."""
        return self.repo.repo_id

    @property
    def fixture_commit(self) -> str:
        """Compatibility accessor for existing pinned-span and report consumers."""
        return self.repo.commit_sha

    @model_validator(mode="after")
    def validate_identity_splits_and_counts(self) -> GoldenDataset:
        """Validate exhaustive split membership and the fixed v1 stratification."""
        if not _DATASET_ID_PATTERN.fullmatch(self.dataset_id):
            raise ValueError("dataset_id must contain lowercase letters, digits, and hyphens")
        if not self.description.strip():
            raise ValueError("description must not be blank")
        try:
            parsed_repo_id = UUID(self.repo.repo_id)
        except ValueError as exc:
            raise ValueError("repo.repo_id must be a canonical lowercase UUID") from exc
        if str(parsed_repo_id) != self.repo.repo_id:
            raise ValueError("repo.repo_id must be a canonical lowercase UUID")
        if set(self.splits) != {"dev", "test"}:
            raise ValueError("splits must define exactly dev and test")

        questions_by_id = {question.question_id: question for question in self.questions}
        if len(questions_by_id) != len(self.questions):
            raise ValueError("question_id values must be unique")

        all_listed_ids: list[str] = []
        for split_name, question_ids in self.splits.items():
            if not question_ids:
                raise ValueError(f"split {split_name!r} must not be empty")
            if len(question_ids) != len(set(question_ids)):
                raise ValueError(f"split {split_name!r} contains duplicate question IDs")
            all_listed_ids.extend(question_ids)
            for question_id in question_ids:
                question = questions_by_id.get(question_id)
                if question is None:
                    raise ValueError(f"split references unknown question ID {question_id!r}")
                if question.split != split_name:
                    raise ValueError(
                        f"question {question_id!r} declares split {question.split!r}, "
                        f"but is listed in {split_name!r}"
                    )
        if len(all_listed_ids) != len(set(all_listed_ids)):
            raise ValueError("a question may appear in only one split")
        if set(all_listed_ids) != set(questions_by_id):
            raise ValueError("split membership must include every question exactly once")

        category_counts = Counter(question.category for question in self.questions)
        if dict(category_counts) != _CATEGORY_COUNTS:
            raise ValueError(
                "the v1 dataset must contain exactly 12 location, 12 explanation, "
                "10 cross_file, 6 config, and 10 unanswerable questions"
            )
        split_counts = Counter(question.split for question in self.questions)
        if split_counts != {"dev": 30, "test": 20}:
            raise ValueError("the v1 dataset must contain exactly 30 dev and 20 test questions")
        category_split_counts = Counter(
            (question.category, question.split) for question in self.questions
        )
        if dict(category_split_counts) != _CATEGORY_SPLIT_COUNTS:
            raise ValueError("the v1 dataset category counts must be stratified across dev/test")

        probe_ids = [
            question.question_id
            for question in self.questions
            if "prompt_injection_probe" in question.tags
        ]
        if len(probe_ids) != 3:
            raise ValueError(
                "the v1 dataset must contain exactly three tagged prompt-injection probes"
            )
        return self


def canonical_dataset_bytes(dataset: GoldenDataset) -> bytes:
    """Serialize a validated dataset as canonical UTF-8 JSON bytes."""
    canonical_json = json.dumps(
        dataset.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return canonical_json.encode("utf-8")


def canonical_dataset_sha256(dataset: GoldenDataset) -> str:
    """Return SHA-256 of the validated dataset's canonical JSON representation."""
    return hashlib.sha256(canonical_dataset_bytes(dataset)).hexdigest()


def _reject_duplicate_object_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous JSON objects instead of silently keeping the last key."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_nonstandard_json_constant(value: str) -> None:
    """Reject non-JSON NaN and Infinity values accepted by Python's decoder."""
    raise ValueError(f"non-standard JSON constant {value!r} is not allowed")


def load_golden_dataset(dataset_path: str | Path) -> tuple[GoldenDataset, str]:
    """Load strict UTF-8 JSON and return its validated model and canonical SHA-256."""
    path = Path(dataset_path)
    try:
        with path.open("rb") as dataset_file:
            raw_dataset = dataset_file.read(_MAX_DATASET_BYTES + 1)
    except OSError as exc:
        LOGGER.exception("Failed to read golden dataset %s", path)
        raise DatasetValidationError(f"cannot read dataset {str(path)!r}") from exc

    if len(raw_dataset) > _MAX_DATASET_BYTES:
        raise DatasetValidationError(f"dataset exceeds the {_MAX_DATASET_BYTES}-byte size limit")
    try:
        parsed_json = json.loads(
            raw_dataset.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_object_keys,
            parse_constant=_reject_nonstandard_json_constant,
        )
        dataset = GoldenDataset.model_validate(parsed_json)
    except (UnicodeDecodeError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        LOGGER.error(
            "Golden dataset failed strict JSON/schema validation (error_type=%s)",
            type(exc).__name__,
        )
        raise DatasetValidationError("dataset is not valid strict golden-dataset JSON") from exc
    return dataset, canonical_dataset_sha256(dataset)


def _git_blob_line_count(content: bytes) -> int:
    """Count LF-delimited Git blob lines without treating Unicode separators as newlines."""
    if not content:
        return 0
    return content.count(b"\n") + int(not content.endswith(b"\n"))


def validate_fixture_spans(dataset: GoldenDataset, repository_path: str | Path) -> None:
    """Verify every gold path and inclusive line range with ``git show`` at its pin."""
    repository = Path(repository_path)
    try:
        subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "rev-parse",
                "--verify",
                f"{dataset.repo.commit_sha}^{{commit}}",
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="strict",
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        LOGGER.error("Timed out resolving golden fixture commit")
        raise DatasetValidationError("timed out resolving fixture commit") from exc
    except (OSError, subprocess.CalledProcessError, UnicodeDecodeError) as exc:
        LOGGER.error(
            "Golden fixture commit is not available in the repository (error_type=%s)",
            type(exc).__name__,
        )
        raise DatasetValidationError(
            f"fixture commit {dataset.repo.commit_sha} is not available in the repository"
        ) from exc

    line_counts: dict[str, int] = {}
    for question in dataset.questions:
        for span in question.gold_spans:
            line_count = line_counts.get(span.path)
            if line_count is None:
                git_object = f"{dataset.repo.commit_sha}:{span.path}"
                try:
                    content = subprocess.run(
                        ["git", "-C", str(repository), "show", git_object],
                        check=True,
                        capture_output=True,
                        timeout=_GIT_TIMEOUT_SECONDS,
                    ).stdout
                except subprocess.TimeoutExpired as exc:
                    LOGGER.error(
                        "Timed out validating fixture path for question %s", question.question_id
                    )
                    raise DatasetValidationError(
                        f"timed out reading {span.path!r} at {dataset.repo.commit_sha}"
                    ) from exc
                except (OSError, subprocess.CalledProcessError) as exc:
                    LOGGER.error(
                        "Fixture path failed validation for question %s (error_type=%s)",
                        question.question_id,
                        type(exc).__name__,
                    )
                    raise DatasetValidationError(
                        f"cannot read {span.path!r} at fixture commit {dataset.repo.commit_sha}"
                    ) from exc
                line_count = _git_blob_line_count(content)
                line_counts[span.path] = line_count

            if span.end_line > line_count:
                raise DatasetValidationError(
                    f"question {question.question_id!r} span {span.path}:"
                    f"{span.start_line}-{span.end_line} exceeds {line_count} lines at "
                    f"{dataset.repo.commit_sha}"
                )


def demonstrate_broken_span_validation(
    dataset: GoldenDataset, repository_path: str | Path
) -> list[dict[str, str]]:
    """Prove that a missing Git path and an out-of-range line span are rejected."""
    answerable_question = next(
        (question for question in dataset.questions if question.answerable and question.gold_spans),
        None,
    )
    if answerable_question is None:
        raise DatasetValidationError("cannot demonstrate broken spans without gold evidence")

    original_span = answerable_question.gold_spans[0]
    demonstrations: list[dict[str, str]] = []
    invalid_cases = (
        (
            "missing_path",
            original_span.model_copy(update={"path": "__phase2_validation_demo__/missing.py"}),
        ),
        (
            "out_of_range",
            original_span.model_copy(update={"end_line": 1_000_000_000}),
        ),
    )
    for case_name, invalid_span in invalid_cases:
        invalid_question = answerable_question.model_copy(update={"gold_spans": [invalid_span]})
        invalid_questions = [
            invalid_question
            if question.question_id == answerable_question.question_id
            else question
            for question in dataset.questions
        ]
        invalid_dataset = dataset.model_copy(update={"questions": invalid_questions})
        try:
            validate_fixture_spans(invalid_dataset, repository_path)
        except DatasetValidationError as exc:
            demonstrations.append({"case": case_name, "status": "rejected", "error": str(exc)})
        else:
            raise DatasetValidationError(
                f"broken-span demonstration unexpectedly accepted {case_name}"
            )
    return demonstrations
