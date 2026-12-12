"""Unit tests for strict golden-dataset loading and commit-pinned span checks."""

from __future__ import annotations

import subprocess
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.evaluation.dataset import (
    DatasetValidationError,
    GoldenDataset,
    GoldSpan,
    canonical_dataset_sha256,
    demonstrate_broken_span_validation,
    load_golden_dataset,
    validate_fixture_spans,
)
from app.ingestion.url_validator import parse_github_url

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DATASET_PATH = REPOSITORY_ROOT / "evals" / "golden_dataset.json"


def _init_repository(repository: Path) -> str:
    """Create a local Git fixture and return its immutable commit SHA."""
    repository.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "--quiet", str(repository)], check=True)
    subprocess.run(
        ["git", "-C", str(repository), "config", "user.name", "Dataset Test"], check=True
    )
    subprocess.run(
        ["git", "-C", str(repository), "config", "user.email", "dataset-test@example.invalid"],
        check=True,
    )
    subprocess.run(["git", "-C", str(repository), "add", "--all"], check=True)
    subprocess.run(
        ["git", "-C", str(repository), "commit", "--quiet", "-m", "dataset fixture"],
        check=True,
    )
    return subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="ascii",
    ).stdout.strip()


def _fixture_with_all_dataset_paths(tmp_path: Path, dataset: GoldenDataset) -> tuple[Path, str]:
    """Create sparse tracked files covering every declared inclusive gold range."""
    repository = tmp_path / "flask-fixture"
    line_counts: dict[str, int] = {}
    for question in dataset.questions:
        for span in question.gold_spans:
            line_counts[span.path] = max(line_counts.get(span.path, 0), span.end_line)
    for path, line_count in line_counts.items():
        source_path = repository / path
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_text("\n".join(f"line {line}" for line in range(1, line_count + 1)))
    return repository, _init_repository(repository)


def _with_fixture_commit(dataset: GoldenDataset, commit: str) -> GoldenDataset:
    """Return a test-only model copy carrying a local synthetic fixture revision."""
    repo = dataset.repo.model_copy(update={"commit_sha": commit})
    return dataset.model_copy(update={"repo": repo})


def _single_question_fixture_dataset(
    dataset: GoldenDataset,
    question_id: str,
    span: GoldSpan,
    commit: str,
) -> GoldenDataset:
    """Narrow a test-only copy to one question and one temporary Git span."""
    question = next(
        question for question in dataset.questions if question.question_id == question_id
    )
    selected_question = question.model_copy(update={"gold_spans": [span]})
    return dataset.model_copy(
        update={
            "repo": dataset.repo.model_copy(update={"commit_sha": commit}),
            "questions": [selected_question],
        }
    )


def test_golden_dataset_is_strict_pinned_and_has_expected_stratification() -> None:
    dataset, dataset_sha256 = load_golden_dataset(DATASET_PATH)

    split_counts = Counter(question.split for question in dataset.questions)
    category_counts = Counter(question.category for question in dataset.questions)
    assert len(dataset.questions) == 50
    assert split_counts == {"dev": 30, "test": 20}
    assert category_counts == {
        "location": 12,
        "explanation": 12,
        "cross_file": 10,
        "config": 6,
        "unanswerable": 10,
    }
    assert dataset.repo.url == "https://github.com/pallets/flask"
    assert dataset.repo.release_tag == "3.1.3"
    assert dataset.repo.commit_sha == "22d924701a6ae2e4cd01e9a15bbaf3946094af65"
    assert dataset.fixture_repo_id == parse_github_url(dataset.repo.url).repo_id
    assert sum(not question.answerable for question in dataset.questions) == 10
    assert (
        sum(not question.answerable for question in dataset.questions if question.split == "dev")
        == 6
    )
    assert (
        sum(not question.answerable for question in dataset.questions if question.split == "test")
        == 4
    )
    assert sum("prompt_injection_probe" in question.tags for question in dataset.questions) == 3
    assert all(question.reviewed is False for question in dataset.questions)
    assert len(dataset_sha256) == 64
    assert dataset_sha256 == canonical_dataset_sha256(dataset)


def test_canonical_hash_ignores_object_key_order() -> None:
    dataset, original_hash = load_golden_dataset(DATASET_PATH)
    raw_model = dataset.model_dump(mode="json")
    reordered_model = dict(reversed(list(raw_model.items())))
    reordered_dataset = type(dataset).model_validate(reordered_model)

    assert canonical_dataset_sha256(reordered_dataset) == original_hash


def test_dataset_schema_rejects_unknown_fields_and_incomplete_split_membership() -> None:
    dataset, _ = load_golden_dataset(DATASET_PATH)
    with_extra_field = dataset.model_dump(mode="python")
    with_extra_field["unexpected"] = "not allowed"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        GoldenDataset.model_validate(with_extra_field)

    with_missing_question = dataset.model_dump(mode="python")
    removed_id = with_missing_question["splits"]["dev"].pop()
    with_missing_question["questions"] = [
        question
        for question in with_missing_question["questions"]
        if question["question_id"] != removed_id
    ]
    with pytest.raises(ValidationError, match="v1 dataset must contain exactly"):
        GoldenDataset.model_validate(with_missing_question)


def test_dataset_schema_enforces_fixed_category_counts_and_rejects_multiple_tags() -> None:
    dataset, _ = load_golden_dataset(DATASET_PATH)
    wrong_category_counts = dataset.model_dump(mode="python")
    wrong_category_counts["questions"][0]["category"] = "config"
    with pytest.raises(ValidationError, match="v1 dataset must contain exactly"):
        GoldenDataset.model_validate(wrong_category_counts)

    with_two_probes = dataset.model_dump(mode="python")
    with_two_probes["questions"][1]["tags"] = ["prompt_injection_probe"]
    with pytest.raises(ValidationError, match="exactly three tagged prompt-injection probes"):
        GoldenDataset.model_validate(with_two_probes)


def test_gold_span_rejects_coercion_traversal_and_reversed_ranges() -> None:
    with pytest.raises(ValidationError):
        GoldSpan.model_validate({"path": "src/a.py", "start_line": "1", "end_line": 2})
    with pytest.raises(ValidationError, match="repository-relative"):
        GoldSpan.model_validate({"path": "../outside.py", "start_line": 1, "end_line": 2})
    with pytest.raises(ValidationError, match="repository-relative"):
        GoldSpan.model_validate({"path": ".", "start_line": 1, "end_line": 1})
    with pytest.raises(ValidationError, match="greater than or equal"):
        GoldSpan.model_validate({"path": "src/a.py", "start_line": 5, "end_line": 4})


def test_loader_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    duplicate_json = tmp_path / "duplicate.json"
    duplicate_json.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="strict golden-dataset JSON"):
        load_golden_dataset(duplicate_json)


def test_git_show_rejects_missing_paths_and_out_of_range_spans(tmp_path: Path) -> None:
    dataset, _ = load_golden_dataset(DATASET_PATH)
    repository = tmp_path / "span-fixture"
    source = repository / "src" / "fixture.py"
    source.parent.mkdir(parents=True)
    source.write_text("one\ntwo\n", encoding="utf-8")
    commit = _init_repository(repository)

    missing_path_dataset = _single_question_fixture_dataset(
        dataset,
        "loc-full-dispatch",
        GoldSpan(path="__missing_validation_fixture__/never.py", start_line=1, end_line=1),
        commit,
    )
    with pytest.raises(DatasetValidationError, match="cannot read"):
        validate_fixture_spans(missing_path_dataset, repository)

    invalid_range_dataset = _single_question_fixture_dataset(
        dataset,
        "loc-full-dispatch",
        GoldSpan(path="src/fixture.py", start_line=1, end_line=3),
        commit,
    )
    with pytest.raises(DatasetValidationError, match="exceeds 2 lines"):
        validate_fixture_spans(invalid_range_dataset, repository)


def test_git_span_validation_counts_only_lf_delimited_blob_lines(tmp_path: Path) -> None:
    repository = tmp_path / "unicode-fixture"
    repository.mkdir()
    subprocess.run(["git", "init", "--quiet", str(repository)], check=True)
    subprocess.run(
        ["git", "-C", str(repository), "config", "user.name", "Dataset Test"], check=True
    )
    subprocess.run(
        ["git", "-C", str(repository), "config", "user.email", "dataset-test@example.invalid"],
        check=True,
    )
    (repository / "unicode.txt").write_bytes("first\u2028second\nlast".encode())
    commit = _init_repository(repository)

    dataset, _ = load_golden_dataset(DATASET_PATH)
    valid_fixture_dataset = _single_question_fixture_dataset(
        dataset,
        "loc-full-dispatch",
        GoldSpan(path="unicode.txt", start_line=1, end_line=2),
        commit,
    )
    validate_fixture_spans(valid_fixture_dataset, repository)

    invalid_fixture_dataset = _single_question_fixture_dataset(
        dataset,
        "loc-full-dispatch",
        GoldSpan(path="unicode.txt", start_line=1, end_line=3),
        commit,
    )
    with pytest.raises(DatasetValidationError, match="exceeds 2 lines"):
        validate_fixture_spans(invalid_fixture_dataset, repository)


def test_deliberately_broken_validation_demo_reports_both_rejections(tmp_path: Path) -> None:
    dataset, _ = load_golden_dataset(DATASET_PATH)
    repository, commit = _fixture_with_all_dataset_paths(tmp_path, dataset)
    fixture_dataset = _with_fixture_commit(dataset, commit)

    demonstrations = demonstrate_broken_span_validation(fixture_dataset, repository)

    assert [item["case"] for item in demonstrations] == ["missing_path", "out_of_range"]
    assert all(item["status"] == "rejected" for item in demonstrations)
    assert "cannot read" in demonstrations[0]["error"]
    assert "exceeds" in demonstrations[1]["error"]


def test_small_fictional_repository_url_still_uses_canonical_identity() -> None:
    """Keep the fixture-url parser assertion independent of the external Flask checkout."""
    dataset, _ = load_golden_dataset(DATASET_PATH)
    identity = parse_github_url("https://github.com/pallets/flask")
    assert dataset.repo.repo_id == identity.repo_id
