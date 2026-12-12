"""CLI contract tests for validation commands and atomic JSON reports."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from app.evaluation import cli

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DATASET_PATH = REPOSITORY_ROOT / "evals" / "golden_dataset.json"


def _write_synthetic_git_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Create a local Git checkout whose blobs cover every pinned dataset span."""
    raw: dict[str, Any] = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    repo = tmp_path / "fixture-repo"
    line_counts: dict[str, int] = {}
    for question in raw["questions"]:
        for span in question["gold_spans"]:
            line_counts[span["path"]] = max(line_counts.get(span["path"], 0), span["end_line"])
    for path, line_count in line_counts.items():
        source = repo / path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("\n".join(f"line {line}" for line in range(1, line_count + 1)))

    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "CLI Test"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "cli-test@example.invalid"],
        check=True,
    )
    subprocess.run(["git", "-C", str(repo), "add", "--all"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "--quiet", "-m", "synthetic Flask spans"],
        check=True,
    )
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="ascii",
    ).stdout.strip()
    raw["repo"]["commit_sha"] = commit
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dataset_path, repo


def test_validate_command_emits_dataset_hash_and_split_counts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_path, repository = _write_synthetic_git_dataset(tmp_path)
    exit_code = cli.main(
        ["validate", "--dataset", str(dataset_path), "--repo-root", str(repository)]
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert payload["status"] == "valid"
    assert payload["split_counts"] == {"dev": 30, "test": 20}
    assert len(payload["dataset_sha256"]) == 64


def test_broken_validation_command_reports_expected_rejections(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_path, repository = _write_synthetic_git_dataset(tmp_path)
    exit_code = cli.main(
        [
            "demo-broken-validation",
            "--dataset",
            str(dataset_path),
            "--repo-root",
            str(repository),
        ]
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert payload["status"] == "demonstrated"
    assert [item["status"] for item in payload["demonstrations"]] == ["rejected", "rejected"]


def test_parser_defaults_to_dev_exact_search_and_supports_approximate_mode() -> None:
    parser = cli._build_parser()

    defaults = parser.parse_args(["run"])
    approximate = parser.parse_args(["run", "--split", "test", "--no-exact-search"])

    assert defaults.split == "dev"
    assert defaults.exact_search is True
    assert approximate.split == "test"
    assert approximate.exact_search is False


def test_benchmark_report_is_written_atomically_as_canonical_json(tmp_path: Path) -> None:
    output = tmp_path / "reports" / "result.json"
    report: dict[str, object] = {"schema_version": 1, "status": "complete"}

    cli._write_report_atomically(output, report)

    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert not list(output.parent.glob("*.tmp"))
